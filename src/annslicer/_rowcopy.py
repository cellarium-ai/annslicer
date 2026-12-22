"""
The row-copy engine: copy rows of a matrix into an output dataset in bounded memory.

``filter`` and ``slice --obs-column`` copy a subset of the rows of one store
(:func:`write_rows_streaming`); ``merge`` copies every row of each shard in turn, translating
gene columns on the way.  Both go through :func:`copy_sparse_rows` (CSR) and
:func:`copy_dense_rows` (dense arrays, including ``obsm``).

A copy proceeds block by block.  A block is a list of contiguous input row ranges ("spans")
holding about ``block_bytes`` of uncompressed data; it is read, reduced to the kept rows,
optionally transformed (e.g. columns remapped), and appended to the output.  Memory therefore
depends on the block size, not on the size of the input or of the selection.

With more than one thread (see :func:`workers`), the work is shared by one thread pool:

- gzip input is read by decompressing its chunks in parallel (see :mod:`annslicer._gzip_read`);
- gzip output chunks are compressed with zlib on the pool (zlib releases the GIL) and written
  with ``write_direct_chunk``; the result is an ordinary gzip-filtered HDF5 dataset;
- the next block is read (and transformed) on a background thread while the current one is
  written.
"""

from __future__ import annotations

import contextlib
import logging
import os
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Executor, ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np

from annslicer._appender import _Appender
from annslicer._common import LazyData, _ensure_parent_dir, _take_rows, _write_h5ad_shard
from annslicer._gzip_read import range_reader
from annslicer._parallel import _Progress
from annslicer._resources import _resolve_threads

logger = logging.getLogger(__name__)

_BLOCK_BYTES = 256 * 10**6  # uncompressed input bytes per block
_GAP_BYTES = 10**6  # read through unwanted rows between two runs when they hold less than this

Span = tuple[int, int]  # input rows [lo, hi)
Block = list[Span]
# (data, indices, row_nnz) of a block of CSR rows -> the same, transformed
SparseTransform = Callable[
    [np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
]
DenseTransform = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Threads
# ---------------------------------------------------------------------------


@dataclass
class Workers:
    """The threads a copy uses, and its block size."""

    pool: Executor | None = None  # decompresses gzip input, compresses gzip output
    reader: Executor | None = None  # reads the next block while the current one is written
    block_bytes: int = _BLOCK_BYTES


@contextlib.contextmanager
def workers(n_jobs: int | None, block_bytes: int | None = None) -> Iterator[Workers]:
    """
    Threads for *n_jobs* (default: one per available CPU; ``1`` for none), and blocks of
    *block_bytes* (default ``_BLOCK_BYTES``).  Raises ValueError for an *n_jobs* below 1,
    before anything else happens.
    """
    n_jobs = _resolve_threads(n_jobs)
    block_bytes = _BLOCK_BYTES if block_bytes is None else block_bytes
    if n_jobs == 1:
        yield Workers(block_bytes=block_bytes)
        return
    logger.info("Using %d threads.", n_jobs)
    with ThreadPoolExecutor(n_jobs) as pool, ThreadPoolExecutor(1) as reader:
        yield Workers(pool, reader, block_bytes)


# ---------------------------------------------------------------------------
# Row subsets of one store (filter, slice --obs-column)
# ---------------------------------------------------------------------------


def write_rows_streaming(
    data: LazyData,
    indices: np.ndarray,
    out_filename: str,
    compression: str | None = None,
    n_jobs: int | None = None,
    block_bytes: int = _BLOCK_BYTES,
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
    matrices = data.matrices()
    require_csr(
        ((key, m.group.attrs.get("encoding-type")) for key, m in matrices.items() if _is_csr(m)),
        "Selecting cells",
    )

    _ensure_parent_dir(out_filename)
    tmp = f"{out_filename}.partial"
    with workers(n_jobs, block_bytes) as w:
        try:
            obsm = {k: _take_rows(v, rows) for k, v in data.obsm.items()}
            _write_h5ad_shard(
                None, {}, data.obs.iloc[rows], data.var, obsm, data.uns, tmp, compression
            )
            with h5py.File(tmp, "r+") as out:
                for key, mat in matrices.items():
                    dest: CsrOut | _Appender
                    if _is_csr(mat):
                        src = CsrSource.open(mat.group)
                        dest = CsrOut.create(
                            out,
                            key,
                            (rows.size, src.n_cols),
                            src.nnz(rows),
                            src.dtype,
                            compression,
                            w.pool,
                        )
                        copy_sparse_rows(src, dest, w, rows, label=key)
                    else:
                        shape = (int(rows.size), *(int(n) for n in mat.shape[1:]))
                        dest = create_dense(out, key, shape, mat.dtype, compression, w.pool)
                        copy_dense_rows(mat, dest, w, rows, label=key)
                    dest.close()
            os.replace(tmp, out_filename)
        except BaseException:
            with contextlib.suppress(FileNotFoundError):
                os.remove(tmp)
            raise


def _is_csr(mat: Any) -> bool:
    """True for a lazy sparse matrix (``sparse_dataset``), False for a dense array."""
    return hasattr(mat, "group")


def require_csr(found: Iterable[tuple[str, str | None]], action: str) -> None:
    """
    Raise, before anything is written, if a sparse matrix is not CSR.

    *found* holds ``(where, encoding-type)`` for each sparse matrix to be copied, *where*
    naming the matrix (and its file, if there are several).  An encoding of None (a legacy
    file without the attribute) is let through.  *action* starts the message.
    """
    bad = [f"{where} ({enc})" for where, enc in found if enc is not None and enc != "csr_matrix"]
    if bad:
        shown = ", ".join(bad[:5])
        more = f", … (+{len(bad) - 5} more)" if len(bad) > 5 else ""
        raise ValueError(
            f"{action} requires sparse matrices stored as CSR (csr_matrix) or dense, but "
            f"{len(bad)} matrix(es) are not CSR: {shown}{more}. Copying rows of a CSC matrix "
            f"means loading the whole matrix into memory. Convert to CSR first (e.g. load with "
            f"anndata, call `adata.X = adata.X.tocsr()` and write it again). No output file "
            f"was written."
        )


# ---------------------------------------------------------------------------
# Sources and destinations
# ---------------------------------------------------------------------------


@dataclass
class CsrSource:
    """A CSR group (h5py or zarr) to copy rows from, with its ``indptr`` in memory."""

    group: Any
    indptr: np.ndarray  # int64

    @classmethod
    def open(cls, group: Any) -> CsrSource:
        # int64 whatever the stored dtype: offsets past 2**31 must not wrap.
        return cls(group, np.asarray(group["indptr"][:], dtype=np.int64))

    @property
    def n_rows(self) -> int:
        return len(self.indptr) - 1

    @property
    def n_cols(self) -> int:
        return int(self.group.attrs["shape"][1])

    @property
    def dtype(self) -> np.dtype:
        return np.dtype(self.group["data"].dtype)

    def nnz(self, rows: np.ndarray) -> int:
        """Stored entries in the rows *rows*."""
        return int(np.diff(self.indptr)[rows].sum())


class CsrOut:
    """A CSR group being filled row block by row block: ``data``, ``indices`` and ``indptr``."""

    def __init__(self, data: _Appender, indices: _Appender, indptr: _Appender) -> None:
        self.data, self.indices, self.indptr = data, indices, indptr
        self.nnz = 0  # entries written so far
        self.indptr.append(np.zeros(1, dtype=np.int64))

    @classmethod
    def create(
        cls,
        parent: Any,
        name: str,
        shape: tuple[int, int],
        nnz: int,
        dtype: Any,
        compression: str | None,
        pool: Executor | None,
    ) -> CsrOut:
        """Create the CSR group ``parent[name]`` (h5py or zarr) for *nnz* entries of *dtype*."""
        if name in parent:  # e.g. a placeholder written by anndata
            del parent[name]
        grp = parent.create_group(name)
        grp.attrs["encoding-type"] = "csr_matrix"
        grp.attrs["encoding-version"] = "0.1.0"
        grp.attrs["shape"] = [int(n) for n in shape]
        # Column numbers are below n_cols, so int32 suffices for any realistic number of genes.
        idx_dtype = np.int32 if shape[1] <= np.iinfo(np.int32).max else np.int64
        return cls(
            _Appender.create(grp, "data", (nnz,), dtype, compression, pool),
            _Appender.create(grp, "indices", (nnz,), idx_dtype, compression, pool),
            _Appender.create(grp, "indptr", (shape[0] + 1,), np.int64, compression, pool),
        )

    def append(self, data: np.ndarray, indices: np.ndarray, row_nnz: np.ndarray) -> None:
        """Append rows holding ``row_nnz[i]`` entries each, given by *data* and *indices*."""
        self.data.append(data)
        self.indices.append(indices)
        self.indptr.append(_row_ends(row_nnz, self.nnz))
        self.nnz += len(data)

    def append_zeros(self, n_rows: int, max_bytes: int) -> None:
        """Append *n_rows* rows without entries (*max_bytes* is unused: indptr is small)."""
        self.indptr.append(np.full(n_rows, self.nnz, dtype=np.int64))

    def close(self) -> None:
        """Write carried rows, and check that every array received exactly its length."""
        self.data.close()
        self.indices.close()
        self.indptr.close()


def _row_ends(row_nnz: np.ndarray, start: int) -> np.ndarray:
    """The ``indptr`` entries ending rows of ``row_nnz`` entries each, the first starting at
    *start*.  Computed in int64, so offsets past 2**31 never wrap."""
    return np.cumsum(row_nnz, dtype=np.int64) + start


def create_dense(
    parent: Any,
    name: str,
    shape: tuple[int, ...],
    dtype: Any,
    compression: str | None,
    pool: Executor | None,
) -> _Appender:
    """Create the dense array ``parent[name]`` (h5py or zarr), anndata-encoded."""
    if name in parent:  # e.g. a placeholder written by anndata
        del parent[name]
    dest = _Appender.create(parent, name, shape, dtype, compression, pool)
    dest.ds.attrs["encoding-type"] = "array"
    dest.ds.attrs["encoding-version"] = "0.2.0"
    return dest


# ---------------------------------------------------------------------------
# Copying rows
# ---------------------------------------------------------------------------


def copy_sparse_rows(
    src: CsrSource,
    dest: CsrOut,
    w: Workers,
    rows: np.ndarray | None = None,
    transform: SparseTransform | None = None,
    label: str | None = None,
) -> None:
    """
    Append the rows *rows* (sorted, unique; None for all) of *src* to *dest*.

    *transform*, if given, maps each block's ``(data, indices, row_nnz)`` before it is
    written; it may drop entries but not rows.  With a *label*, progress is logged.
    """
    indptr = src.indptr
    row_nnz = np.diff(indptr)
    rows, is_kept = _selection(rows, src.n_rows)
    src_data, src_indices = src.group["data"], src.group["indices"]
    idx_dtype = dest.indices.dtype

    def read(block: Block) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        values, columns, counts = [], [], []
        for lo, hi in block:
            p0, p1 = int(indptr[lo]), int(indptr[hi])
            d, ix, nnz = read_data(p0, p1), read_indices(p0, p1), row_nnz[lo:hi]
            if is_kept is not None:
                keep = is_kept[lo:hi]
                if not keep.all():
                    entries = np.repeat(keep, nnz)
                    d, ix, nnz = d[entries], ix[entries], nnz[keep]
            values.append(d)
            columns.append(ix)
            counts.append(nnz)
        d, ix, nnz = _concat(values), _concat(columns), _concat(counts)
        if transform is not None:
            d, ix, nnz = transform(d, ix, nnz)
        return d, ix.astype(idx_dtype, copy=False), nnz

    item_bytes = src_data.dtype.itemsize + src_indices.dtype.itemsize
    blocks = _plan_blocks(rows, indptr * item_bytes, w.block_bytes)
    if label:
        logger.info(
            "Writing %s: %d rows, %d nonzeros, %d blocks.",
            label,
            rows.size,
            int(row_nnz[rows].sum()),
            len(blocks),
        )
    with (
        range_reader(src_data, w.pool) as read_data,
        range_reader(src_indices, w.pool) as read_indices,
    ):
        _run(blocks, read, lambda b: dest.append(*b), w, label)


def copy_dense_rows(
    src: Any,
    dest: _Appender,
    w: Workers,
    rows: np.ndarray | None = None,
    transform: DenseTransform | None = None,
    label: str | None = None,
) -> None:
    """Append the rows *rows* of the dense h5py / zarr array *src* to *dest* (see
    :func:`copy_sparse_rows`); *transform* maps each block of rows."""
    rows, is_kept = _selection(rows, int(src.shape[0]))

    def read(block: Block) -> np.ndarray:
        pieces = []
        for lo, hi in block:
            a = read_rows(lo, hi)
            if is_kept is not None:
                keep = is_kept[lo:hi]
                if not keep.all():
                    a = a[keep]
            pieces.append(a)
        a = _concat(pieces)
        return a if transform is None else transform(a)

    # A transform may widen the rows (columns added by a merge), so budget for the wider side.
    src_row_bytes = int(np.prod(src.shape[1:], dtype=np.int64)) * src.dtype.itemsize
    row_bytes = max(src_row_bytes, dest.row_bytes)
    cum_bytes = np.arange(src.shape[0] + 1, dtype=np.int64) * row_bytes
    blocks = _plan_blocks(rows, cum_bytes, w.block_bytes)
    if label:
        logger.info("Writing %s: %d rows (dense), %d blocks.", label, rows.size, len(blocks))
    with range_reader(src, w.pool) as read_rows:
        _run(blocks, read, dest.append, w, label)


def _selection(rows: np.ndarray | None, n_rows: int) -> tuple[np.ndarray, np.ndarray | None]:
    """The rows to copy, and a mask of them over all *n_rows* (None when every row is kept)."""
    if rows is None or rows.size == n_rows:
        return np.arange(n_rows, dtype=np.int64), None
    is_kept = np.zeros(n_rows, dtype=bool)
    is_kept[rows] = True
    return rows, is_kept


def _run(
    blocks: Sequence[Block],
    read: Callable[[Block], Any],
    write: Callable[[Any], None],
    w: Workers,
    label: str | None,
) -> None:
    """``write(read(block))`` for each block in order, logging progress if *label* is set."""
    progress = _Progress(f"Writing {label}", len(blocks), "blocks") if label else None
    for item in _blocks(blocks, read, w.reader):
        write(item)
        if progress:
            progress.update()
    if progress:
        progress.finish()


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
