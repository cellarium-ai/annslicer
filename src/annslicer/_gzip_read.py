"""
Parallel reads of gzip-compressed HDF5 datasets.

h5py decompresses the chunks of a slice one after another, on the calling thread, while holding
h5py's global lock.  For an eligible dataset, :func:`range_reader` instead looks up where each
chunk is stored in the file (once), then reads the compressed bytes with ``os.pread`` and
inflates them with zlib on a thread pool.  Neither call holds the GIL for long, and neither
touches h5py, so the chunks are decompressed in parallel and other threads can use h5py
meanwhile.

Only plain cases are handled; anything else falls back to an ordinary h5py slice:

- an h5py dataset in a file opened with the default driver and no user block;
- chunked along its first axis only (each chunk spans whole rows), with gzip as the only filter
  and every chunk stored and compressed (no unwritten chunks, no chunk that skipped the filter);
- a native-endian integer or floating-point dtype.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
import zlib
from collections.abc import Callable, Iterator
from concurrent.futures import Executor
from typing import Any

import h5py
import numpy as np

logger = logging.getLogger(__name__)

RangeReader = Callable[[int, int], np.ndarray]  # (lo, hi) -> rows [lo, hi) along axis 0


@contextlib.contextmanager
def range_reader(ds: Any, pool: Executor | None) -> Iterator[RangeReader]:
    """
    Yield a function returning rows ``[lo, hi)`` of *ds* as a numpy array.

    With a thread *pool* and an eligible gzip dataset (see the module docstring), chunks are
    read and decompressed in parallel; otherwise the function is a plain slice of *ds*.
    """
    chunks = _GzipChunks.open(ds) if pool is not None else None
    if chunks is None:
        yield lambda lo, hi: np.asarray(ds[lo:hi])
        return
    assert pool is not None
    logger.info("Reading %s: decompressing gzip chunks on the thread pool.", ds.name)
    try:
        yield lambda lo, hi: chunks.read(lo, hi, pool)
    finally:
        chunks.close()


class _GzipChunks:
    """The file locations of a gzip dataset's chunks, and an open file descriptor to read them."""

    def __init__(self, ds: h5py.Dataset, offsets: np.ndarray, sizes: np.ndarray, fd: int) -> None:
        self.shape: tuple[int, ...] = ds.shape
        self.dtype: np.dtype = ds.dtype
        self.chunk_shape: tuple[int, ...] = ds.chunks
        self.chunk_nbytes = math.prod(ds.chunks) * ds.dtype.itemsize
        self.offsets, self.sizes, self.fd = offsets, sizes, fd

    @classmethod
    def open(cls, ds: Any) -> _GzipChunks | None:
        """Index the chunks of *ds*, or return None if *ds* is not eligible."""
        if not _eligible(ds):
            return None
        rows_per_chunk = ds.chunks[0]
        n_chunks = -(-ds.shape[0] // rows_per_chunk)
        offsets = np.full(n_chunks, -1, dtype=np.int64)
        sizes = np.zeros(n_chunks, dtype=np.int64)
        unfiltered = False

        def record(info: Any) -> None:
            nonlocal unfiltered
            i = info.chunk_offset[0] // rows_per_chunk
            offsets[i], sizes[i] = info.byte_offset, info.size
            unfiltered |= info.filter_mask != 0

        try:
            ds.id.chunk_iter(record)
        except (AttributeError, NotImplementedError, RuntimeError):  # HDF5 < 1.12.3 or 1.10.10
            for k in range(ds.id.get_num_chunks()):
                record(ds.id.get_chunk_info(k))
        if unfiltered or (offsets < 0).any():
            logger.debug("%s: unwritten or unfiltered chunks; reading through h5py.", ds.name)
            return None
        return cls(ds, offsets, sizes, os.open(ds.file.filename, os.O_RDONLY))

    def close(self) -> None:
        os.close(self.fd)

    def read(self, lo: int, hi: int, pool: Executor) -> np.ndarray:
        """Rows ``[lo, hi)``, decompressing the chunks that hold them on *pool*."""
        out = np.empty((hi - lo, *self.shape[1:]), dtype=self.dtype)
        if hi <= lo:
            return out
        rows_per_chunk = self.chunk_shape[0]

        def fill(i: int) -> None:
            start = i * rows_per_chunk
            chunk = self._chunk(i)
            a, b = max(lo, start), min(hi, start + rows_per_chunk)
            out[a - lo : b - lo] = chunk[a - start : b - start]

        # list() waits for every chunk and re-raises the first error, if any.
        list(pool.map(fill, range(lo // rows_per_chunk, (hi - 1) // rows_per_chunk + 1)))
        return out

    def _chunk(self, i: int) -> np.ndarray:
        """Chunk *i*, decompressed.  HDF5 stores edge chunks at full size."""
        size, offset = int(self.sizes[i]), int(self.offsets[i])
        raw = os.pread(self.fd, size, offset)
        while len(raw) < size:  # pread may return fewer bytes than asked; rare for files
            more = os.pread(self.fd, size - len(raw), offset + len(raw))
            if not more:
                raise OSError(f"Unexpected end of file reading chunk {i} at byte {offset}.")
            raw += more
        # Sizing the output buffer up front lets zlib inflate in one call: Python otherwise
        # grows the buffer in steps, retaking the GIL each time, which stalls other threads.
        buf = zlib.decompress(raw, zlib.MAX_WBITS, self.chunk_nbytes)
        if len(buf) != self.chunk_nbytes:
            raise ValueError(
                f"Chunk {i} inflated to {len(buf)} bytes, expected {self.chunk_nbytes}."
            )
        return np.frombuffer(buf, dtype=self.dtype).reshape(self.chunk_shape)


def _eligible(ds: Any) -> bool:
    """True if *ds* is an h5py dataset that :class:`_GzipChunks` can read (module docstring)."""
    if not isinstance(ds, h5py.Dataset) or ds.chunks is None or ds.ndim == 0:
        return False
    if ds.dtype.kind not in "iuf" or not ds.dtype.isnative:
        return False
    if tuple(ds.chunks[1:]) != tuple(ds.shape[1:]):  # chunked along other axes too
        return False
    f = ds.file
    if f.driver != "sec2" or f.userblock_size != 0:
        return False
    plist = ds.id.get_create_plist()
    return plist.get_nfilters() == 1 and plist.get_filter(0)[0] == h5py.h5z.FILTER_DEFLATE
