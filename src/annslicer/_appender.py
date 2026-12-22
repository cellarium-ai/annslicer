"""
Filling a dataset by appending rows in order, with gzip chunks compressed on a thread pool.

Used by the row-copy engine (:mod:`annslicer._rowcopy`) behind ``filter``,
``slice --obs-column`` and ``merge``.
"""

from __future__ import annotations

import math
import zlib
from concurrent.futures import Executor
from typing import Any

import h5py
import numpy as np

from annslicer._store import _store_create_array

_CHUNK_BYTES = 2**20  # target uncompressed bytes per output chunk
_GZIP_LEVEL = 4  # h5py's default gzip level


class _Appender:
    """
    Fill a dataset (h5py or zarr), whose first axis is its length, by appending rows in order.

    With a compression *pool*, which :meth:`create` gives only to gzip h5py datasets, whole
    chunks are compressed with zlib on the pool and written with ``write_direct_chunk``; the
    rows of an unfinished last chunk are carried to the next append.  Without one, rows are
    written by slice assignment, and h5py or zarr applies the dataset's own compression.
    """

    def __init__(self, ds: Any, pool: Executor | None = None) -> None:
        self.ds = ds
        self.pool = pool
        # Cached: h5py property lookups take h5py's global lock, which another thread may hold.
        self.n_rows = int(ds.shape[0])
        self.tail: tuple[int, ...] = tuple(int(n) for n in ds.shape[1:])
        self.dtype = np.dtype(ds.dtype)
        self.row_bytes = math.prod(self.tail) * self.dtype.itemsize
        self.chunk_rows = int(ds.chunks[0]) if pool is not None else 0
        self.pos = 0  # rows written to the dataset so far
        self.carry: np.ndarray | None = None  # rows of an unfinished chunk (pool only)

    @classmethod
    def create(
        cls,
        parent: Any,
        name: str,
        shape: tuple[int, ...],
        dtype: Any,
        compression: str | None,
        pool: Executor | None,
    ) -> _Appender:
        """
        Create ``parent[name]`` in an h5py or zarr group, chunked along its first axis into
        chunks of about ``_CHUNK_BYTES``, and return an appender for it.

        *compression* is an HDF5 filter and applies to h5py only (zarr uses its default
        codec).  *pool* is used only for gzip.
        """
        row_bytes = math.prod(shape[1:]) * np.dtype(dtype).itemsize
        chunk_rows = max(1, min(shape[0], _CHUNK_BYTES // max(row_bytes, 1)))
        if not isinstance(parent, h5py.Group):  # zarr
            chunks = tuple(max(1, n) for n in (chunk_rows, *shape[1:]))
            return cls(_store_create_array(parent, name, shape=shape, chunks=chunks, dtype=dtype))
        if 0 in shape:  # HDF5 rejects zero-sized chunks: write an empty, unfiltered dataset
            return cls(parent.create_dataset(name, shape=shape, dtype=dtype))
        ds = parent.create_dataset(
            name,
            shape=shape,
            dtype=dtype,
            chunks=(chunk_rows, *shape[1:]),
            compression=compression,
            compression_opts=_GZIP_LEVEL if compression == "gzip" else None,
        )
        return cls(ds, pool if compression == "gzip" else None)

    def append(self, arr: np.ndarray) -> None:
        if len(arr) == 0:
            return
        if self.pool is None:
            self.ds[self.pos : self.pos + len(arr)] = arr
            self.pos += len(arr)
            return
        arr = np.ascontiguousarray(arr, dtype=self.dtype)
        if self.carry is not None:
            need = self.chunk_rows - len(self.carry)
            carry = np.concatenate([self.carry, arr[:need]])
            arr = arr[need:]
            if len(carry) < self.chunk_rows:
                self.carry = carry
                return
            self._write_chunks(carry)
            self.carry = None
        n_full = len(arr) // self.chunk_rows * self.chunk_rows
        if n_full:
            self._write_chunks(arr[:n_full])
        if n_full < len(arr):
            self.carry = arr[n_full:].copy()

    def append_zeros(self, n_rows: int, max_bytes: int) -> None:
        """Append *n_rows* rows of zeros, at most *max_bytes* at a time."""
        step = max(1, max_bytes // max(self.row_bytes, 1))
        for lo in range(0, n_rows, step):
            self.append(np.zeros((min(step, n_rows - lo), *self.tail), dtype=self.dtype))

    def _write_chunks(self, buf: np.ndarray, n_rows: int | None = None) -> None:
        """Write *buf*, a whole number of C-contiguous chunks, at row ``self.pos``."""
        assert self.pool is not None
        chunk_rows = self.chunk_rows
        starts = range(0, len(buf), chunk_rows)
        payloads = self.pool.map(
            lambda s: zlib.compress(buf[s : s + chunk_rows].data, _GZIP_LEVEL), starts
        )
        tail = (0,) * (buf.ndim - 1)
        for s, payload in zip(starts, payloads, strict=True):
            self.ds.id.write_direct_chunk((self.pos + s, *tail), payload)
        self.pos += len(buf) if n_rows is None else n_rows

    def close(self) -> None:
        """Write any carried rows and check that the dataset is full."""
        if self.carry is not None:
            # HDF5 stores an edge chunk at full size; the rows past the end are never read.
            padded = np.zeros((self.chunk_rows, *self.carry.shape[1:]), dtype=self.dtype)
            padded[: len(self.carry)] = self.carry
            self._write_chunks(padded, n_rows=len(self.carry))
            self.carry = None
        if self.pos != self.n_rows:
            raise RuntimeError(f"Wrote {self.pos} rows to {self.ds.name}, expected {self.n_rows}.")
