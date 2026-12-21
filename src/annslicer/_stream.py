"""
Streaming row-subset writer: copy chosen rows of an opened store into a new .h5ad file in
bounded memory.

The small parts (obs, var, obsm, uns) are written by anndata.  Each matrix (``X`` and every
layer) is then copied block by block into pre-sized output datasets.  A block is a list of
contiguous input row ranges ("spans") holding about ``block_bytes`` of uncompressed input; it
is read, reduced to the kept rows and appended to the output.  Memory therefore depends on the
block size, not on the size of the file or of the selection.

With more than one thread, the work is shared by one thread pool:

- gzip input is read by decompressing its chunks in parallel (see :mod:`annslicer._gzip_read`);
- gzip output chunks are compressed with zlib on the pool (zlib releases the GIL) and written
  with ``write_direct_chunk``; the result is an ordinary gzip-filtered HDF5 dataset;
- the next block is read on a background thread while the current one is compressed.
"""

from __future__ import annotations

import contextlib
import logging
import math
import os
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from typing import Any

import h5py
import numpy as np

from annslicer._appender import _Appender
from annslicer._common import LazyData, _ensure_parent_dir, _take_rows, _write_h5ad_shard
from annslicer._gzip_read import range_reader
from annslicer._parallel import _Progress
from annslicer._resources import _resolve_threads

logger = logging.getLogger(__name__)

_STREAM_BLOCK_BYTES = 256 * 10**6  # uncompressed input bytes per block
_GAP_BYTES = 10**6  # read through unwanted rows between two runs when they hold less than this

Span = tuple[int, int]  # input rows [lo, hi)
Block = list[Span]


def write_rows_streaming(
    data: LazyData,
    indices: np.ndarray,
    out_filename: str,
    compression: str | None = None,
    n_jobs: int | None = None,
    block_bytes: int = _STREAM_BLOCK_BYTES,
) -> None:
    """
    Write the rows *indices* of *data* to a new .h5ad file, in ascending row order.

    Parameters
    ----------
    data:
        An opened store (see :func:`annslicer._common._open_lazy`).  Sparse matrices must be CSR.
    indices:
        Row indices to keep, in any order and without duplicates.
    out_filename:
        Destination .h5ad path.  The file is written as ``<out_filename>.partial`` and renamed
        when complete, so an interrupted run never leaves a file that looks finished.
    compression:
        HDF5 compression filter (e.g. ``"gzip"``, ``"lzf"``); ``None`` writes uncompressed.
    n_jobs:
        Threads that decompress gzip input and compress gzip output (default: one per
        available CPU).  ``1`` runs single-threaded.  Other filters always run on one thread.
    block_bytes:
        Uncompressed input bytes to read per block; peak memory is a small multiple of this.
    """
    rows = np.sort(np.asarray(indices, dtype=np.int64))
    if rows.size and (rows[0] < 0 or rows[-1] >= data.n_obs):
        raise IndexError(f"Row indices must lie in [0, {data.n_obs}).")
    if np.any(rows[1:] == rows[:-1]):
        raise ValueError("Row indices must not contain duplicates.")
    n_jobs = _resolve_threads(n_jobs)
    _require_csr(data)

    _ensure_parent_dir(out_filename)
    tmp = f"{out_filename}.partial"
    try:
        obsm = {k: _take_rows(v, rows) for k, v in data.obsm.items()}
        _write_h5ad_shard(
            None, {}, data.obs.iloc[rows], data.var, obsm, data.uns, tmp, compression
        )

        if n_jobs > 1:
            logger.info("Using %d threads.", n_jobs)
        is_kept = np.zeros(data.n_obs, dtype=bool)
        is_kept[rows] = True
        with contextlib.ExitStack() as stack:
            out = stack.enter_context(h5py.File(tmp, "r+"))
            pool = stack.enter_context(ThreadPoolExecutor(n_jobs)) if n_jobs > 1 else None
            reader = stack.enter_context(ThreadPoolExecutor(1)) if n_jobs > 1 else None
            for key, mat in data.matrices().items():
                copy = _copy_sparse if hasattr(mat, "group") else _copy_dense
                copy(out, key, mat, rows, is_kept, compression, pool, reader, block_bytes)
        os.replace(tmp, out_filename)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.remove(tmp)
        raise


def _require_csr(data: LazyData) -> None:
    """Raise before anything is written if a sparse matrix is not CSR."""
    bad = [
        f"{key} ({mat.format})"
        for key, mat in data.matrices().items()
        if hasattr(mat, "group") and mat.format != "csr"
    ]
    if bad:
        raise ValueError(
            f"Selecting cells requires sparse matrices stored as CSR (or dense), but "
            f"{', '.join(bad)} is not CSR. Selecting rows of a CSC matrix means loading the "
            f"whole matrix into memory. Convert it to CSR first (e.g. load with anndata, call "
            f"`adata.X = adata.X.tocsr()` and write it again). No output file was written."
        )


# ---------------------------------------------------------------------------
# Block planning
# ---------------------------------------------------------------------------


def _plan_blocks(rows: np.ndarray, cum_bytes: np.ndarray, block_bytes: int) -> list[Block]:
    """
    Group the sorted, unique input rows *rows* into blocks of spans to read.

    ``cum_bytes[r]`` is the number of input bytes before row ``r``.  Runs of consecutive rows
    become spans; two runs are read as one span when the unwanted rows between them hold no
    more than ``_GAP_BYTES``, which costs little more than reading them separately.  A block
    holds at most *block_bytes*, except that a single row larger than that is a block by itself.
    """
    if rows.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(rows) != 1) + 1
    starts = rows[np.r_[0, breaks]]
    stops = rows[np.r_[breaks - 1, rows.size - 1]] + 1
    if starts.size > 1:
        far = cum_bytes[starts[1:]] - cum_bytes[stops[:-1]] > _GAP_BYTES
        starts, stops = starts[np.r_[True, far]], stops[np.r_[far, True]]

    blocks: list[Block] = []
    block: Block = []
    cost = 0
    for lo, hi in zip(starts.tolist(), stops.tolist(), strict=True):
        while lo < hi:
            # The furthest row boundary that keeps this block within budget.
            cut = int(np.searchsorted(cum_bytes, cum_bytes[lo] + block_bytes - cost, "right")) - 1
            if cut <= lo:  # not even one more row fits
                if block:
                    blocks.append(block)
                    block, cost = [], 0
                    continue
                cut = lo + 1
            cut = min(cut, hi)
            block.append((lo, cut))
            cost += int(cum_bytes[cut] - cum_bytes[lo])
            lo = cut
            if lo < hi or cost >= block_bytes:  # the budget, not the span, ended this piece
                blocks.append(block)
                block, cost = [], 0
    if block:
        blocks.append(block)
    return blocks


def _blocks(
    blocks: Sequence[Block], read: Callable[[Block], Any], reader: Executor | None
) -> Iterator[Any]:
    """Yield ``read(block)`` for each block, reading the next block on *reader* meanwhile."""
    if reader is None:
        yield from map(read, blocks)
        return
    if not blocks:
        return
    pending = reader.submit(read, blocks[0])
    for block in blocks[1:]:
        result = pending.result()
        pending = reader.submit(read, block)
        yield result
    yield pending.result()


def _concat(pieces: list[np.ndarray]) -> np.ndarray:
    return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)


# ---------------------------------------------------------------------------
# Copying one matrix
# ---------------------------------------------------------------------------


def _copy_sparse(
    out: h5py.File,
    key: str,
    mat: Any,
    rows: np.ndarray,
    is_kept: np.ndarray,
    compression: str | None,
    pool: Executor | None,
    reader: Executor | None,
    block_bytes: int,
) -> None:
    """
    Copy rows *rows* of the CSR matrix *mat* (a ``sparse_dataset``) to ``out[key]``.

    *pool* (if any) decompresses gzip input; it also compresses the output when that is gzip.
    *reader* (if any) reads the next block while the current one is written.
    """
    src = mat.group
    n_cols = int(mat.shape[1])
    indptr = np.asarray(src["indptr"][:], dtype=np.int64)
    row_nnz = np.diff(indptr)
    out_indptr = np.zeros(rows.size + 1, dtype=np.int64)
    np.cumsum(row_nnz[rows], out=out_indptr[1:])
    nnz = int(out_indptr[-1])
    src_data, src_indices = src["data"], src["indices"]
    # Column numbers are below n_cols, so int32 suffices for any realistic number of genes.
    idx_dtype = np.dtype(np.int32 if n_cols <= np.iinfo(np.int32).max else np.int64)

    grp = out.create_group(key)
    grp.attrs["encoding-type"] = "csr_matrix"
    grp.attrs["encoding-version"] = "0.1.0"
    grp.attrs["shape"] = (int(rows.size), n_cols)
    grp.create_dataset("indptr", data=out_indptr, compression=compression)
    data_out = _Appender.create(grp, "data", (nnz,), src_data.dtype, compression, pool)
    indices_out = _Appender.create(grp, "indices", (nnz,), idx_dtype, compression, pool)

    def read(block: Block) -> tuple[np.ndarray, np.ndarray]:
        values, columns = [], []
        for lo, hi in block:
            p0, p1 = int(indptr[lo]), int(indptr[hi])
            d, ix = read_data(p0, p1), read_indices(p0, p1)
            keep = is_kept[lo:hi]
            if not keep.all():
                entries = np.repeat(keep, row_nnz[lo:hi])
                d, ix = d[entries], ix[entries]
            values.append(d)
            columns.append(ix.astype(idx_dtype, copy=False))
        return _concat(values), _concat(columns)

    item_bytes = src_data.dtype.itemsize + src_indices.dtype.itemsize
    blocks = _plan_blocks(rows, indptr * item_bytes, block_bytes)
    logger.info("Writing %s: %d rows, %d nonzeros, %d blocks.", key, rows.size, nnz, len(blocks))
    progress = _Progress(f"Writing {key}", len(blocks), "blocks")
    with (
        range_reader(src_data, pool) as read_data,
        range_reader(src_indices, pool) as read_indices,
    ):
        for d, ix in _blocks(blocks, read, reader):
            data_out.append(d)
            indices_out.append(ix)
            progress.update()
    data_out.close()
    indices_out.close()
    progress.finish()


def _copy_dense(
    out: h5py.File,
    key: str,
    src: Any,
    rows: np.ndarray,
    is_kept: np.ndarray,
    compression: str | None,
    pool: Executor | None,
    reader: Executor | None,
    block_bytes: int,
) -> None:
    """Copy rows *rows* of the dense h5py / zarr array *src* to ``out[key]`` (see _copy_sparse)."""
    shape = (int(rows.size), *(int(n) for n in src.shape[1:]))
    dest = _Appender.create(out, key, shape, src.dtype, compression, pool)
    dest.ds.attrs["encoding-type"] = "array"
    dest.ds.attrs["encoding-version"] = "0.2.0"

    def read(block: Block) -> np.ndarray:
        pieces = []
        for lo, hi in block:
            a = read_rows(lo, hi)
            keep = is_kept[lo:hi]
            pieces.append(a if keep.all() else a[keep])
        return _concat(pieces)

    row_bytes = math.prod(shape[1:]) * src.dtype.itemsize
    cum_bytes = np.arange(src.shape[0] + 1, dtype=np.int64) * row_bytes
    blocks = _plan_blocks(rows, cum_bytes, block_bytes)
    logger.info("Writing %s: %d rows (dense), %d blocks.", key, rows.size, len(blocks))
    progress = _Progress(f"Writing {key}", len(blocks), "blocks")
    with range_reader(src, pool) as read_rows:
        for arr in _blocks(blocks, read, reader):
            dest.append(arr)
            progress.update()
    dest.close()
    progress.finish()
