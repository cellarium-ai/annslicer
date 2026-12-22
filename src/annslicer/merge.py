"""
Core logic for annslicer: out-of-core merging of sharded .h5ad / .zarr files.

Every element merged along the cell axis (X, layers, obsm) is copied shard by shard through
the row-copy engine (:mod:`annslicer._rowcopy`), one block of rows at a time, so memory is
bounded by the block size, not by the size of a shard.
"""

from __future__ import annotations

import argparse
import logging
import os
from dataclasses import dataclass
from typing import Any, NamedTuple

import anndata as ad
import numpy as np
import pandas as pd

from annslicer._common import _DROPPED_MESSAGE, _dropped_groups, read_elem
from annslicer._gzip_read import range_reader
from annslicer._obs import merge_obs
from annslicer._rowcopy import (
    CsrOut,
    CsrSource,
    DenseTransform,
    SparseTransform,
    Workers,
    copy_dense_rows,
    copy_sparse_rows,
    create_dense,
    require_csr,
    workers,
)
from annslicer._store import _is_sparse_group, _require_zarr, open_store

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _is_increasing(a: np.ndarray) -> bool:
    """True when *a* is strictly increasing (the selection order h5py requires)."""
    return bool(a.size < 2 or np.all(np.diff(a) > 0))


def _sort_indices_within_rows(
    indices: np.ndarray, data: np.ndarray, row_nnz: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Restore the canonical CSR invariant of ascending column indices per row.

    Remapping columns onto a merged var index permutes the column numbering, so
    entries that were ascending in the shard's own numbering may not be
    ascending in the merged numbering.  Sorting by ``(row, column)`` puts them
    back in canonical order without moving entries across row boundaries.

    Parameters
    ----------
    indices, data:
        Flat CSR arrays for one shard, already remapped.
    row_nnz:
        Number of stored entries per row (``np.diff`` of the local indptr).
    """
    if len(indices) == 0:
        return indices, data
    row_ids = np.repeat(np.arange(len(row_nnz), dtype=np.int64), row_nnz)
    order = np.lexsort((indices, row_ids))
    return indices[order], data[order]


def _check_output_not_an_input(input_files: list[str], output_file: str) -> None:
    """Raise if *output_file* is also one of the inputs.

    The merge overwrites the output file with a fresh skeleton before it streams
    any shard data, so an output that doubles as an input would destroy that
    input.  Paths are compared after resolving symlinks and relative segments.
    """
    out = os.path.realpath(output_file)
    for f in input_files:
        if os.path.realpath(f) == out:
            raise ValueError(
                f"The output file '{output_file}' is also one of the input files "
                f"('{f}'). Merging would overwrite that input. This often happens when "
                f"a glob such as '*.h5ad' matches the output of an earlier run; choose "
                f"an output path that no input matches, or remove the stale output."
            )


def _compute_merged_var(
    var_frames: list[pd.DataFrame], join: str, shard_names: list[str] | None = None
) -> tuple[pd.DataFrame, list[np.ndarray], bool]:
    """Compute the merged var DataFrame and per-shard column remaps.

    Parameters
    ----------
    var_frames:
        var DataFrames, one per shard, in shard order.
    join:
        ``"inner"`` or ``"outer"``.
    shard_names:
        Optional shard paths, used only to make error messages actionable.

    Returns
    -------
    merged_var : pd.DataFrame
        The merged var DataFrame (index is the merged gene set).
    col_remaps : list of np.ndarray
        ``col_remaps[i][j]`` is the column index in *merged_var* for gene *j*
        of shard *i*.  For an inner join this may be ``-1`` for genes outside
        the intersection; for an outer join every value is ``≥ 0``.
    is_identity : bool
        ``True`` when all shards share the identical var (fast path — no
        remapping required).

    Raises
    ------
    ValueError
        If a shard needing a remap has duplicate ``var_names``, or if the join
        produces an empty var.
    """
    from functools import reduce

    indices = [df.index for df in var_frames]

    # Fast path: every shard has the same var in the same order.
    if all(idx.equals(indices[0]) for idx in indices[1:]):
        identity = np.arange(len(indices[0]), dtype=np.int32)
        return var_frames[0], [identity] * len(var_frames), True

    # Past this point every shard's columns are remapped onto the merged index,
    # which needs an unambiguous old-column -> new-column mapping.  Duplicate
    # gene names make that mapping ill-defined and yield a repeated column
    # selection, which h5py rejects outright.  Fail early, naming the shard.
    # (The identity fast path above is a plain concatenation that needs no
    # mapping, so duplicates stay legal there and merges that work today keep
    # working.)
    for i, idx in enumerate(indices):
        if idx.has_duplicates:
            dups = idx[idx.duplicated()].unique().tolist()
            shown = ", ".join(repr(d) for d in dups[:5])
            more = f", … (+{len(dups) - 5} more)" if len(dups) > 5 else ""
            where = f"'{shard_names[i]}'" if shard_names is not None else f"at position {i}"
            raise ValueError(
                f"Shard {where} has duplicate var_names: {shown}{more}. "
                f"Merging shards whose gene sets differ requires unique gene names "
                f"in every shard, because each shard's columns must be remapped onto "
                f"the merged var index. Call `adata.var_names_make_unique()` on the "
                f"offending shard(s) and re-run."
            )

    if join == "inner":
        merged_index = reduce(lambda a, b: a.intersection(b), indices)
    else:  # outer
        merged_index = reduce(lambda a, b: a.union(b), indices)

    if len(merged_index) == 0:
        raise ValueError(
            f"The {join!r} join of var indices resulted in an empty var. "
            "Check that your shards share at least one gene in common."
        )

    # Build merged var DataFrame: reindex the first shard's columns.
    merged_var = var_frames[0].reindex(merged_index)

    # get_indexer returns -1 for genes not present in merged_index (inner join
    # only — outer join is a union so every gene is always found).
    col_remaps = [merged_index.get_indexer(df.index).astype(np.int32) for df in var_frames]
    return merged_var, col_remaps, False


# ---------------------------------------------------------------------------
# What to merge
# ---------------------------------------------------------------------------


class _Found(NamedTuple):
    """One shard's copy of an element, described from its metadata (no data read)."""

    sparse: bool
    encoding: str | None  # encoding-type of a sparse group
    dtype: np.dtype
    shape: tuple[int, ...]  # dense arrays only
    nnz: int  # sparse groups only


@dataclass
class _Element:
    """An element merged along the cell axis: X, a layer or an obsm array."""

    path: str
    sparse: bool
    dtype: np.dtype  # common to every shard
    tail: tuple[int, ...]  # dense only: the output shape after the cell axis
    by_gene: bool  # columns are genes, translated onto the merged var (X and layers)
    present: list[bool]  # per shard; a shard without it contributes empty rows
    nnz: int = 0  # sparse only: entries in the output


def _row_paths(store: Any) -> list[str]:
    """Paths of the elements of *store* indexed by cell: X, layers and obsm."""
    paths = ["X"] if "X" in store else []
    for group in ("layers", "obsm"):
        if group in store:
            paths += [f"{group}/{key}" for key in store[group].keys()]
    # Newer anndata stores an absent element (e.g. X=None) as a scalar "null" array.
    return [p for p in paths if store[p].attrs.get("encoding-type") != "null"]


def _describe(store: Any, path: str) -> _Found | None:
    """Describe ``store[path]``; None if it is neither a sparse matrix nor an array."""
    elem = store[path]
    if _is_sparse_group(store, path):
        indptr = elem["indptr"]
        nnz = int(indptr[-1]) - int(indptr[0])
        return _Found(True, elem.attrs.get("encoding-type"), np.dtype(elem["data"].dtype), (), nnz)
    if hasattr(elem, "keys") or len(elem.shape) == 0:  # a DataFrame, awkward array, scalar...
        return None
    return _Found(False, None, np.dtype(elem.dtype), tuple(int(n) for n in elem.shape), 0)


def _plan_elements(
    input_files: list[str], found: list[dict[str, _Found]], num_genes: int
) -> list[_Element]:
    """
    Decide what is merged and check that the shards agree, before anything is written.

    X is merged if any shard has it (shards without it contribute empty rows); a layer only if
    every shard has it; an obsm array if any shard has it (zeros for the others).  Values keep
    their dtype, promoted to a common one when shards differ.  ``nnz`` is left for the caller.
    """
    layer_sets = [{p for p in fd if p.startswith("layers/")} for fd in found]
    layers = set.intersection(*layer_sets) if layer_sets else set()
    obsm = set().union(*({p for p in fd if p.startswith("obsm/")} for fd in found))
    paths = (["X"] if any("X" in fd for fd in found) else []) + sorted(layers) + sorted(obsm)

    require_csr(
        (
            (f"'{f}' {path}", fd[path].encoding)
            for path in paths
            for f, fd in zip(input_files, found, strict=True)
            if path in fd and fd[path].sparse
        ),
        "merge",
    )

    elements = []
    for path in paths:
        have = [(f, fd[path]) for f, fd in zip(input_files, found, strict=True) if path in fd]
        sparse = have[0][1].sparse
        mixed = next((f for f, d in have if d.sparse != sparse), None)
        if mixed is not None:
            raise ValueError(
                f"{path} is sparse in some shards and dense in others (e.g. '{mixed}'); "
                f"merge needs the same format in every shard."
            )
        by_gene = not path.startswith("obsm/")
        if sparse:
            tail: tuple[int, ...] = ()
        elif by_gene:
            tail = (num_genes,)
        else:
            tails = {d.shape[1:] for _, d in have}
            if len(tails) > 1:
                raise ValueError(
                    f"{path} has a different shape after the cell axis in different shards "
                    f"({', '.join(str(t) for t in sorted(tails))}); merge needs the same in "
                    f"every shard."
                )
            tail = tails.pop()
        elements.append(
            _Element(
                path,
                sparse,
                np.result_type(*(d.dtype for _, d in have)),
                tail,
                by_gene,
                [path in fd for fd in found],
            )
        )
    return elements


# ---------------------------------------------------------------------------
# Translating a shard's genes onto the merged var, one block of rows at a time
# ---------------------------------------------------------------------------


def _remap_sparse(remap: np.ndarray) -> SparseTransform:
    """
    Translate a block's column numbers through *remap*, dropping entries in columns mapped to
    -1 (genes outside an inner join), and re-sort rows whose columns the mapping reorders.
    """
    drops = bool((remap < 0).any())
    # The merged var index is sorted while each shard's var is in its own arbitrary order, so
    # `remap` is usually non-monotonic.  That permutes the column numbering and breaks the CSR
    # sorted-indices invariant, which anndata and scipy consumers assume.
    reorders = not _is_increasing(remap[remap >= 0])

    def transform(
        data: np.ndarray, indices: np.ndarray, row_nnz: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        indices = remap[indices]
        if drops:
            keep = indices >= 0
            if not keep.all():
                rows = np.repeat(np.arange(len(row_nnz)), row_nnz)
                row_nnz = np.bincount(rows[keep], minlength=len(row_nnz))
                data, indices = data[keep], indices[keep]
        if reorders:
            indices, data = _sort_indices_within_rows(indices, data, row_nnz)
        return data, indices, row_nnz

    return transform


def _remap_dense(remap: np.ndarray, num_genes: int) -> DenseTransform:
    """Place a block's columns in the merged gene order: genes the shard lacks (outer join)
    are zero, and genes outside an inner join (mapped to -1) are dropped."""
    valid = remap >= 0
    dest = remap[valid]

    def transform(block: np.ndarray) -> np.ndarray:
        full = np.zeros((len(block), num_genes), dtype=block.dtype)
        full[:, dest] = block[:, valid]
        return full

    return transform


def _count_kept_entries(group: Any, keep_col: np.ndarray, w: Workers) -> int:
    """Entries of the CSR *group* in the columns *keep_col* marks, reading ``indices`` a block
    at a time."""
    indptr, indices = group["indptr"], group["indices"]
    lo, hi = int(indptr[0]), int(indptr[-1])
    step = max(1, w.block_bytes // indices.dtype.itemsize)
    with range_reader(indices, w.pool) as read:
        return sum(
            int(np.count_nonzero(keep_col[read(a, min(a + step, hi))]))
            for a in range(lo, hi, step)
        )


def _parent(store: Any, path: str) -> tuple[Any, str]:
    """The group holding *path* (created if need be, as an anndata dict), and its name in it."""
    head, _, name = path.rpartition("/")
    if not head:
        return store, name
    group = store.require_group(head)
    group.attrs["encoding-type"] = "dict"
    group.attrs["encoding-version"] = "0.1.0"
    return group, name


def _close(store: Any) -> None:
    if hasattr(store, "close"):
        store.close()


# ---------------------------------------------------------------------------
# Output integrity validation
# ---------------------------------------------------------------------------


def _validate_merge_indptr(out_store: object, expected_nnz_map: dict[str, int]) -> None:
    """Validate that CSR ``indptr`` arrays in the output store are non-corrupt.

    Checks two conditions for each sparse group path:

    1. No negative values — a negative entry is the signature of an int32
       overflow in the indptr offsets (see :func:`annslicer._rowcopy._row_ends`).
    2. The final value equals the expected total nnz — guards against
       off-by-one errors or a truncated write.

    Only the compact ``indptr`` arrays are read (``n_cells + 1`` int64 values),
    so this check is cheap even for very large files.

    Parameters
    ----------
    out_store:
        An open h5py ``File`` or zarr ``Group`` for the output file.
    expected_nnz_map:
        Mapping of sparse group path to expected total non-zero count,
        e.g. ``{"X": 12_345_678, "layers/counts": 9_876_543}``.

    Raises
    ------
    RuntimeError
        If any ``indptr`` array contains negative values or its final entry
        does not match the expected nnz.
    """
    for path, expected_nnz in expected_nnz_map.items():
        indptr = out_store[path]["indptr"][:].astype(np.int64)  # type: ignore[index]
        if np.any(indptr < 0):
            raise RuntimeError(
                f"Corrupt output detected: '{path}/indptr' contains negative values "
                f"(likely caused by int32 overflow during the indptr shift). "
                f"Re-run the merge to obtain a correct output file."
            )
        actual_nnz = int(indptr[-1])
        if actual_nnz != expected_nnz:
            raise RuntimeError(
                f"Corrupt output detected: '{path}/indptr' ends at {actual_nnz}, "
                f"expected {expected_nnz}."
            )


# ---------------------------------------------------------------------------
# Main merge function
# ---------------------------------------------------------------------------


def merge_out_of_core(
    input_files: list[str],
    output_file: str,
    join: str = "outer",
    validate: bool = False,
    compression: str | None = None,
    n_jobs: int | None = None,
) -> None:
    """
    Merge multiple sharded .h5ad or .zarr files into a single large file
    using minimal RAM.

    X, layers and obsm are copied a block of rows at a time, so memory use depends on the
    block size, not on the size of the shards.  Values keep their dtype; when shards differ,
    they are promoted to a common one.

    Parameters
    ----------
    input_files:
        Ordered list of shard paths to merge (.h5ad or .zarr).
    output_file:
        Destination path for the merged file (.h5ad or .zarr).
        The format is inferred from the file extension.
    join:
        How to join the var (gene) axes when files differ.
        ``"outer"`` (default) takes the union of all gene sets and fills
        missing entries with zeros.  ``"inner"`` keeps only genes present in
        every shard.  Layers absent from any shard are always dropped.
    validate:
        When ``True``, checks every ``indptr`` array in the output file for
        negative values and the correct final nnz immediately after writing,
        raising :class:`RuntimeError` if corruption is detected.  The check
        reads only the compact ``indptr`` arrays so the overhead is negligible
        even for large files.  Defaults to ``False``.
    compression:
        HDF5 compression filter for .h5ad output (e.g. ``"gzip"``, ``"lzf"``); ``None`` (the
        default) writes uncompressed.  Not accepted for .zarr output, which zarr compresses
        with its default codec.
    n_jobs:
        Threads that decompress gzip shards and compress gzip output (default: one per
        available CPU; ``1`` for a single thread).  Other filters run on one thread.
    """
    if join not in ("inner", "outer"):
        raise ValueError(f"join must be 'inner' or 'outer', got {join!r}")
    if compression is not None and output_file.endswith(".zarr"):
        raise ValueError(
            f"compression={compression!r} applies to .h5ad output only; .zarr output is "
            f"compressed with zarr's default codec."
        )
    with workers(n_jobs) as w:
        _merge(input_files, output_file, join, validate, compression, w)


def _merge(
    input_files: list[str],
    output_file: str,
    join: str,
    validate: bool,
    compression: str | None,
    w: Workers,
) -> None:
    """Body of :func:`merge_out_of_core`, with its threads *w*."""
    is_zarr = output_file.endswith(".zarr")
    format_name = "Zarr" if is_zarr else "H5AD"

    # Validate zarr availability early — before doing any work.
    if is_zarr:
        _require_zarr()

    # Must run before anything is written: the skeleton overwrites output_file.
    _check_output_not_an_input(input_files, output_file)

    # -----------------------------------------------------------------------
    # Phase 1: read the metadata (obs, var, uns) and describe each shard's elements
    # -----------------------------------------------------------------------
    logger.info("Phase 1: Building the metadata skeleton (%s format)...", format_name)

    var_frames: list[pd.DataFrame] = []
    obs_list: list[pd.DataFrame] = []
    found: list[dict[str, _Found]] = []
    skipped: set[str] = set()
    dropped: dict[str, list[str]] = {}

    for f in input_files:
        store = open_store(f, "r")
        try:
            if groups := _dropped_groups(store):
                dropped[f] = groups
            var_frames.append(read_elem(store["var"]))
            obs_list.append(read_elem(store["obs"]))
            described: dict[str, _Found] = {}
            for path in _row_paths(store):
                d = _describe(store, path)
                if d is None or (d.sparse and path.startswith("obsm/")):
                    skipped.add(path)
                else:
                    described[path] = d
            found.append(described)
        finally:
            _close(store)

    if dropped:
        first, groups = next(iter(dropped.items()))
        names = ", ".join(groups) + (f" (in {len(dropped)} shards)" if len(dropped) > 1 else "")
        logger.warning(_DROPPED_MESSAGE, first, names)
    if skipped:
        logger.warning(
            "Not merging %s: merge carries over sparse (CSR) and dense matrices, and dense "
            "obsm arrays.",
            ", ".join(sorted(skipped)),
        )

    store_first = open_store(input_files[0], "r")
    try:
        uns: dict = read_elem(store_first["uns"]) if "uns" in store_first else {}
    finally:
        _close(store_first)

    merged_var, col_remaps, _ = _compute_merged_var(var_frames, join, input_files)
    num_genes: int = len(merged_var)
    total_cells = sum(len(obs) for obs in obs_list)

    # Still before the skeleton write below, so a rejected merge leaves output_file untouched.
    elements = _plan_elements(input_files, found, num_genes)

    merged_obs = merge_obs(obs_list)
    skeleton = ad.AnnData(obs=merged_obs, var=merged_var, uns=uns)
    if is_zarr:
        skeleton.write_zarr(output_file, convert_strings_to_categoricals=False)
    else:
        skeleton.write_h5ad(
            output_file, compression=compression, convert_strings_to_categoricals=False
        )

    logger.info("Skeleton saved to %s. Total cells: %d", output_file, total_cells)
    # From here on only the shard lengths are needed: free obs, which can be large.
    shard_cells = [len(obs) for obs in obs_list]
    del obs_list, var_frames, merged_obs, skeleton

    # -----------------------------------------------------------------------
    # Phase 2: size the sparse outputs.  A shard whose genes all survive the join keeps all
    # its entries; for the others (inner join), count the entries in surviving columns.
    # -----------------------------------------------------------------------
    sparse = [el for el in elements if el.sparse]
    dropping = [i for i, remap in enumerate(col_remaps) if (remap < 0).any()]
    for el in sparse:
        el.nnz = sum(
            fd[el.path].nnz for i, fd in enumerate(found) if el.present[i] and i not in dropping
        )
    if sparse and dropping:
        logger.info("Phase 2: Counting the entries kept by the inner join...")
        for i in dropping:
            keep_col = col_remaps[i] >= 0
            store = open_store(input_files[i], "r")
            try:
                for el in sparse:
                    if el.present[i]:
                        el.nnz += _count_kept_entries(store[el.path], keep_col, w)
            finally:
                _close(store)

    # -----------------------------------------------------------------------
    # Phase 3: allocate the outputs and copy each shard into them, a block at a time
    # -----------------------------------------------------------------------
    logger.info("Phase 3: Pre-allocating and streaming data to disk...")

    out_store = open_store(output_file, "a" if is_zarr else "r+")
    outs: dict[str, CsrOut | Any] = {}
    for el in elements:
        parent, name = _parent(out_store, el.path)
        if el.sparse:
            outs[el.path] = CsrOut.create(
                parent, name, (total_cells, num_genes), el.nnz, el.dtype, compression, w.pool
            )
        else:
            outs[el.path] = create_dense(
                parent, name, (total_cells, *el.tail), el.dtype, compression, w.pool
            )

    identity = np.arange(num_genes)
    for i, (f, n_cells) in enumerate(zip(input_files, shard_cells, strict=True)):
        remap = col_remaps[i]
        same_genes = np.array_equal(remap, identity)
        sparse_tf = None if same_genes else _remap_sparse(remap)
        dense_tf = None if same_genes else _remap_dense(remap, num_genes)
        logger.info("Merging shard %d/%d: %s (%d cells)", i + 1, len(input_files), f, n_cells)

        in_store = open_store(f, "r")
        try:
            for el in elements:
                dest = outs[el.path]
                if not el.present[i]:
                    dest.append_zeros(n_cells, w.block_bytes)
                elif el.sparse:
                    src = CsrSource.open(in_store[el.path])
                    copy_sparse_rows(src, dest, w, transform=sparse_tf, label=el.path)
                else:
                    tf = dense_tf if el.by_gene else None
                    copy_dense_rows(in_store[el.path], dest, w, transform=tf, label=el.path)
        finally:
            _close(in_store)

    # Write carried rows and check that every array received exactly its expected length.
    for dest in outs.values():
        dest.close()

    if validate:
        _validate_merge_indptr(out_store, {el.path: el.nnz for el in sparse})

    _close(out_store)

    # For zarr output, update consolidated metadata (.zmetadata) so that
    # all newly-created groups and arrays are visible to zarr v2 readers
    # (including anndata's read_zarr).
    if is_zarr:
        zarr_mod = _require_zarr()
        zarr_mod.consolidate_metadata(output_file)

    logger.info("Done! All files merged successfully into %s", output_file)


# ---------------------------------------------------------------------------
# CLI wiring
# ---------------------------------------------------------------------------


def register_subcommand(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Register the ``merge`` subcommand on an existing subparsers action."""
    p = subparsers.add_parser(
        "merge",
        help="Merge multiple shards into one large .h5ad or .zarr file.",
        description=(
            "Merge sharded .h5ad or .zarr files into a single large file "
            "using minimal RAM. Output format is inferred from the file extension."
        ),
    )
    p.add_argument(
        "output_file",
        help="Path for the merged output file (.h5ad or .zarr).",
    )
    p.add_argument(
        "input_files",
        nargs="+",
        help=(
            "Input shard files or glob patterns to merge, in order. "
            "Glob patterns are expanded lexicographically."
        ),
    )
    p.add_argument(
        "--join",
        choices=["inner", "outer"],
        default="outer",
        help="How to join var (gene) axes when files differ (default: outer).",
    )
    p.add_argument(
        "--compression",
        default=None,
        metavar="FILTER",
        help=(
            'HDF5 compression filter for .h5ad output (e.g. "gzip", "lzf"). Default: no '
            "compression. Not accepted for .zarr output, which zarr compresses by default."
        ),
    )
    p.add_argument(
        "--jobs",
        "-j",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Threads for decompressing gzip shards and compressing gzip output (default: one "
            "per available CPU). Other compression filters run on one thread."
        ),
    )
    p.set_defaults(func=_run)


def _run(args: argparse.Namespace) -> None:
    """Dispatch function called by the CLI after argument parsing."""
    import glob as _glob_mod
    import sys

    expanded: list[str] = []
    for pattern in args.input_files:
        matches = sorted(_glob_mod.glob(pattern))
        if not matches:
            sys.exit(f"error: no files matched pattern: {pattern!r}")
        expanded.extend(matches)
    merge_out_of_core(
        expanded,
        args.output_file,
        join=args.join,
        compression=getattr(args, "compression", None),
        n_jobs=getattr(args, "jobs", None),
    )
