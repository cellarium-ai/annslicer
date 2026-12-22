"""
Tests for annslicer._rowcopy: the bounded-memory row-copy engine, through the row-subset
writer behind ``filter`` and ``slice --obs-column``.  (Merge has its own tests.)

Outputs are compared value for value with anndata's own in-memory subsetting.
"""

from __future__ import annotations

import logging
import os
import tracemalloc
from concurrent.futures import ThreadPoolExecutor

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from annslicer import _appender, _rowcopy
from annslicer._appender import _Appender
from annslicer._common import _open_lazy
from annslicer._rowcopy import _plan_blocks, write_rows_streaming
from annslicer.filter import filter_h5ad

N_CELLS = 150

SELECTIONS = {
    "contiguous": np.arange(100),
    "every_third": np.arange(0, N_CELLS, 3),
    "random": np.sort(np.random.default_rng(0).choice(N_CELLS, 60, replace=False)),
    "single": np.array([5]),
    "last_row": np.array([N_CELLS - 1]),
    "empty_rows": np.array([0, 17, 149]),  # the all-zero rows of synthetic_sparse_h5ad
    "all": np.arange(N_CELLS),
    "none": np.array([], dtype=np.int64),
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write(src: str, out: str, rows: np.ndarray, **kwargs) -> None:
    data = _open_lazy(src)
    try:
        write_rows_streaming(data, rows, out, **kwargs)
    finally:
        data.close()


def _read(path: str) -> ad.AnnData:
    return ad.read_zarr(path) if path.endswith(".zarr") else ad.read_h5ad(path)


def _assert_same_matrix(got, expected, name: str) -> None:
    assert sp.issparse(got) == sp.issparse(expected), name
    assert got.dtype == expected.dtype, name
    assert got.shape == expected.shape, name
    if sp.issparse(got):
        got, expected = got.toarray(), expected.toarray()
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected), err_msg=name)


def _assert_matches(src: str, out: str, rows: np.ndarray) -> None:
    """*out* holds exactly rows *rows* of *src*, as anndata would select them in memory."""
    expected = _read(src)[np.sort(rows)]
    got = ad.read_h5ad(out)
    assert list(got.obs_names) == list(expected.obs_names)
    assert list(got.var_names) == list(expected.var_names)
    for col in expected.obs.columns:
        assert list(got.obs[col].astype(str)) == list(expected.obs[col].astype(str)), col
    if expected.X is None:
        assert got.X is None
    else:
        _assert_same_matrix(got.X, expected.X, "X")
    assert set(got.layers) == set(expected.layers)
    for name in expected.layers:
        _assert_same_matrix(got.layers[name], expected.layers[name], f"layers/{name}")
    assert set(got.obsm) == set(expected.obsm)
    for name in expected.obsm:
        np.testing.assert_array_equal(got.obsm[name], expected.obsm[name])


# ---------------------------------------------------------------------------
# Values match anndata's in-memory subsetting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("selection", list(SELECTIONS))
@pytest.mark.parametrize(
    "compression,n_jobs", [(None, 1), (None, 4), ("gzip", 1), ("gzip", 4), ("lzf", 2)]
)
def test_sparse_input_matches_anndata(
    synthetic_sparse_h5ad, tmp_path, selection, compression, n_jobs
):
    """Sparse X (with empty rows), an int32 sparse layer and a dense layer."""
    out = str(tmp_path / "out.h5ad")
    rows = SELECTIONS[selection]
    _write(synthetic_sparse_h5ad, out, rows, compression=compression, n_jobs=n_jobs)
    _assert_matches(synthetic_sparse_h5ad, out, rows)


@pytest.mark.parametrize("selection", ["every_third", "random", "none", "all"])
@pytest.mark.parametrize("n_jobs", [1, 4])
def test_dense_x_matches_anndata(synthetic_h5ad, tmp_path, selection, n_jobs):
    out = str(tmp_path / "out.h5ad")
    rows = SELECTIONS[selection]
    _write(synthetic_h5ad, out, rows, compression="gzip", n_jobs=n_jobs)
    _assert_matches(synthetic_h5ad, out, rows)


@pytest.mark.parametrize("fixture", ["synthetic_sparse_zarr", "synthetic_zarr"])
@pytest.mark.parametrize("n_jobs", [1, 4])
def test_zarr_input_matches_anndata(request, tmp_path, fixture, n_jobs):
    src = request.getfixturevalue(fixture)
    out = str(tmp_path / "out.h5ad")
    rows = SELECTIONS["random"]
    _write(src, out, rows, compression="gzip", n_jobs=n_jobs)
    _assert_matches(src, out, rows)


@pytest.mark.parametrize("fixture", ["synthetic_sparse_h5ad", "synthetic_h5ad"])
@pytest.mark.parametrize("block_bytes", [1, 300, 5000])
@pytest.mark.parametrize("gap_bytes", [0, 500])
@pytest.mark.parametrize("n_jobs", [1, 3])
def test_tiny_blocks_and_chunks(
    request, tmp_path, monkeypatch, fixture, block_bytes, gap_bytes, n_jobs
):
    """
    Tiny blocks, gaps and output chunks exercise span splitting, gap merging, chunk carry-over
    between blocks and the padded last chunk.
    """
    monkeypatch.setattr(_rowcopy, "_GAP_BYTES", gap_bytes)
    monkeypatch.setattr(_appender, "_CHUNK_BYTES", 64)  # 16 values of float32 / int32 per chunk
    src = request.getfixturevalue(fixture)
    for selection in ("contiguous", "every_third", "random", "empty_rows"):
        out = str(tmp_path / f"{selection}.h5ad")
        rows = SELECTIONS[selection]
        _write(src, out, rows, compression="gzip", n_jobs=n_jobs, block_bytes=block_bytes)
        _assert_matches(src, out, rows)


def test_unsorted_indices(synthetic_sparse_h5ad, tmp_path):
    out = str(tmp_path / "out.h5ad")
    rows = np.random.default_rng(1).permutation(SELECTIONS["random"])
    _write(synthetic_sparse_h5ad, out, rows)
    _assert_matches(synthetic_sparse_h5ad, out, rows)


# ---------------------------------------------------------------------------
# Output layout
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def int64_indices_h5ad(synthetic_sparse_h5ad, tmp_path_factory) -> str:
    """synthetic_sparse_h5ad with X's indices and indptr rewritten as int64."""
    path = str(tmp_path_factory.mktemp("int64") / "int64.h5ad")
    with open(synthetic_sparse_h5ad, "rb") as fin, open(path, "wb") as fout:
        fout.write(fin.read())
    with h5py.File(path, "r+") as f:
        for name in ("indices", "indptr"):
            values = f["X"][name][:].astype(np.int64)
            del f["X"][name]
            f["X"].create_dataset(name, data=values)
    return path


@pytest.mark.parametrize("n_jobs", [1, 4])
def test_output_dtypes(int64_indices_h5ad, tmp_path, n_jobs):
    """int64 indices become int32, indptr is int64, and data keeps its dtype."""
    out = str(tmp_path / "out.h5ad")
    rows = SELECTIONS["random"]
    _write(int64_indices_h5ad, out, rows, compression="gzip", n_jobs=n_jobs)
    with h5py.File(out, "r") as f:
        assert f["X/indices"].dtype == np.int32
        assert f["X/indptr"].dtype == np.int64
        assert f["X/data"].dtype == np.float32
        assert f["layers/counts/data"].dtype == np.int32
        assert f["layers/dense"].dtype == np.float32
        assert f["X"].attrs["encoding-type"] == "csr_matrix"
        assert tuple(f["X"].attrs["shape"]) == (len(rows), 50)
        assert f["layers/dense"].attrs["encoding-type"] == "array"
    _assert_matches(int64_indices_h5ad, out, rows)
    # Indices stay sorted within each row (the CSR invariant scipy and anndata rely on).
    assert ad.read_h5ad(out).X.has_sorted_indices


@pytest.mark.parametrize("n_jobs", [1, 4])
def test_gzip_output_is_standard(synthetic_sparse_h5ad, tmp_path, n_jobs):
    """Threaded and single-threaded gzip produce the same plain gzip-filtered datasets."""
    out = str(tmp_path / "out.h5ad")
    _write(synthetic_sparse_h5ad, out, SELECTIONS["all"], compression="gzip", n_jobs=n_jobs)
    with h5py.File(out, "r") as f:
        for name in ("X/data", "X/indices", "layers/counts/data", "layers/dense"):
            assert f[name].compression == "gzip", name
            assert f[name].compression_opts == 4, name
            assert not f[name].shuffle, name


def test_no_compression(synthetic_sparse_h5ad, tmp_path):
    out = str(tmp_path / "out.h5ad")
    _write(synthetic_sparse_h5ad, out, SELECTIONS["random"], compression=None, n_jobs=4)
    with h5py.File(out, "r") as f:
        assert f["X/data"].compression is None


# ---------------------------------------------------------------------------
# _Appender
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "lengths", [[0], [5], [16], [16, 16], [3, 20, 1, 40], [15, 1], [100], [0, 7, 0, 9]]
)
@pytest.mark.parametrize("threads", [0, 3])
@pytest.mark.parametrize("width", [None, 3])
def test_appender_round_trip(tmp_path, monkeypatch, lengths, threads, width):
    """Appends of any length, including partial and exact chunks, read back unchanged."""
    monkeypatch.setattr(_appender, "_CHUNK_BYTES", 64)
    rng = np.random.default_rng(3)
    tail = () if width is None else (width,)
    arrays = [rng.random((n, *tail)).astype(np.float32) for n in lengths]
    shape = (sum(lengths), *tail)
    with h5py.File(tmp_path / "a.h5", "w") as f, ThreadPoolExecutor(max(threads, 1)) as pool:
        app = _Appender.create(f, "x", shape, np.float32, "gzip", pool if threads else None)
        for a in arrays:
            app.append(a)
        app.close()
        np.testing.assert_array_equal(f["x"][:], np.concatenate(arrays).reshape(shape))
        if shape[0]:
            assert f["x"].compression == "gzip"


@pytest.mark.parametrize("threads", [0, 2])
def test_appender_detects_missing_rows(tmp_path, threads):
    with h5py.File(tmp_path / "a.h5", "w") as f, ThreadPoolExecutor(2) as pool:
        app = _Appender.create(f, "x", (10,), np.float32, "gzip", pool if threads else None)
        app.append(np.ones(7, dtype=np.float32))
        with pytest.raises(RuntimeError, match="Wrote 7 rows"):
            app.close()


# ---------------------------------------------------------------------------
# _plan_blocks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(20))
def test_plan_blocks_properties(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(1, 400))
    row_cost = rng.integers(0, 50, n) * rng.integers(0, 2, n)  # about half the rows are empty
    cum = np.r_[0, np.cumsum(row_cost)]
    rows = np.flatnonzero(rng.random(n) < rng.random())
    budget = int(rng.integers(1, 2000))
    monkeypatch.setattr(_rowcopy, "_GAP_BYTES", int(rng.integers(0, 200)))

    blocks = _plan_blocks(rows, cum, budget)
    spans = [span for block in blocks for span in block]
    # Spans are non-empty, in order and non-overlapping.
    assert all(lo < hi for lo, hi in spans)
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:], strict=False))
    # Every kept row is read, exactly once.
    covered = np.zeros(n, dtype=int)
    for lo, hi in spans:
        covered[lo:hi] += 1
    assert covered.max(initial=0) <= 1
    assert covered[rows].all()
    # Blocks keep to the budget, unless one row alone exceeds it.
    for block in blocks:
        cost = sum(cum[hi] - cum[lo] for lo, hi in block)
        assert cost <= budget or (len(block) == 1 and block[0][1] - block[0][0] == 1)
    assert not any(block == [] for block in blocks)


def test_plan_blocks_merges_small_gaps(monkeypatch):
    cum = np.arange(11) * 10  # 10 rows of 10 bytes
    rows = np.array([0, 1, 3, 4, 9])
    monkeypatch.setattr(_rowcopy, "_GAP_BYTES", 10)
    assert _plan_blocks(rows, cum, 10_000) == [[(0, 5), (9, 10)]]
    monkeypatch.setattr(_rowcopy, "_GAP_BYTES", 0)
    assert _plan_blocks(rows, cum, 10_000) == [[(0, 2), (3, 5), (9, 10)]]
    assert _plan_blocks(rows, cum, 20) == [[(0, 2)], [(3, 5)], [(9, 10)]]


# ---------------------------------------------------------------------------
# Errors and cleanup
# ---------------------------------------------------------------------------


def test_csc_input_rejected_before_writing(tmp_path):
    src = str(tmp_path / "csc.h5ad")
    X = sp.random(20, 5, density=0.5, format="csc", dtype=np.float32, random_state=0)
    ad.AnnData(
        X=X, obs=pd.DataFrame({"keep": [True] * 20}, index=[f"c{i}" for i in range(20)])
    ).write_h5ad(src)
    out = str(tmp_path / "out.h5ad")
    with pytest.raises(ValueError, match="CSR"):
        filter_h5ad(src, out, obs_column="keep")
    assert os.listdir(tmp_path) == ["csc.h5ad"]


def test_failure_leaves_no_output(synthetic_h5ad, tmp_path, monkeypatch):
    """An error mid-write removes the partial file and leaves an existing output untouched."""
    out = tmp_path / "out.h5ad"
    out.write_bytes(b"previous output")

    def boom(*args, **kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(_rowcopy, "copy_dense_rows", boom)
    with pytest.raises(RuntimeError, match="boom"):
        _write(synthetic_h5ad, str(out), SELECTIONS["random"])
    assert out.read_bytes() == b"previous output"
    assert sorted(os.listdir(tmp_path)) == ["out.h5ad"]


def test_bad_indices(synthetic_h5ad, tmp_path):
    out = str(tmp_path / "out.h5ad")
    with pytest.raises(ValueError, match="duplicates"):
        _write(synthetic_h5ad, out, np.array([1, 2, 2]))
    with pytest.raises(IndexError):
        _write(synthetic_h5ad, out, np.array([N_CELLS]))
    with pytest.raises(ValueError, match="n_jobs"):
        _write(synthetic_h5ad, out, np.array([1]), n_jobs=0)


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


def test_memory_is_bounded_by_block_size(tmp_path):
    """
    Peak memory follows the block size, not the size of the selection: here the kept part of
    X is about 30 MB, and the copy must peak well below that.
    """
    n_cells, n_genes = 20_000, 2_000
    X = sp.random(n_cells, n_genes, density=0.2, format="csr", dtype=np.float32, random_state=0)
    src = str(tmp_path / "big.h5ad")
    ad.AnnData(X=X, obs=pd.DataFrame(index=[f"c{i}" for i in range(n_cells)])).write_h5ad(src)
    rows = np.arange(0, n_cells, 2)[:9_000]  # scattered: every other row
    kept_bytes = X[rows].nnz * 8  # float32 data + int32 indices

    out = str(tmp_path / "out.h5ad")
    data = _open_lazy(src)
    try:
        tracemalloc.start()
        write_rows_streaming(data, rows, out, compression="gzip", n_jobs=2, block_bytes=10**6)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
        data.close()
    assert kept_bytes > 25e6
    assert peak < kept_bytes / 4, f"peak {peak / 1e6:.1f} MB for {kept_bytes / 1e6:.1f} MB kept"
    _assert_matches(src, out, rows)


# ---------------------------------------------------------------------------
# gzip input: chunks decompressed in parallel (annslicer._gzip_read)
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def gzip_h5ad(synthetic_sparse_h5ad, tmp_path_factory) -> str:
    """synthetic_sparse_h5ad written again by anndata, gzip-compressed."""
    path = str(tmp_path_factory.mktemp("gzip") / "gzip.h5ad")
    ad.read_h5ad(synthetic_sparse_h5ad).write_h5ad(path, compression="gzip")
    return path


@pytest.fixture(scope="module")
def gzip_small_chunks_h5ad(gzip_h5ad, tmp_path_factory) -> str:
    """gzip_h5ad with tiny row-wise gzip chunks in every matrix, so reads cross many chunks."""
    path = str(tmp_path_factory.mktemp("gzip_small") / "gzip_small.h5ad")
    with open(gzip_h5ad, "rb") as fin, open(path, "wb") as fout:
        fout.write(fin.read())
    with h5py.File(path, "r+") as f:
        for name in (
            "X/data",
            "X/indices",
            "layers/counts/data",
            "layers/counts/indices",
            "layers/dense",
        ):
            values, attrs = f[name][:], dict(f[name].attrs)
            del f[name]
            chunks = (7,) if values.ndim == 1 else (4, values.shape[1])
            f.create_dataset(name, data=values, chunks=chunks, compression="gzip")
            f[name].attrs.update(attrs)
    return path


def _parallel_reads(caplog) -> set[str]:
    return {
        r.getMessage().split(":")[0].removeprefix("Reading ")
        for r in caplog.records
        if r.name == "annslicer._gzip_read"
    }


@pytest.mark.parametrize("fixture", ["gzip_h5ad", "gzip_small_chunks_h5ad"])
@pytest.mark.parametrize(
    "selection", ["contiguous", "every_third", "random", "empty_rows", "all", "none"]
)
@pytest.mark.parametrize("compression", [None, "gzip"])
def test_gzip_input_matches_anndata(request, tmp_path, caplog, fixture, selection, compression):
    caplog.set_level(logging.INFO, logger="annslicer._gzip_read")
    src = request.getfixturevalue(fixture)
    out = str(tmp_path / "out.h5ad")
    rows = SELECTIONS[selection]
    _write(src, out, rows, compression=compression, n_jobs=4)
    _assert_matches(src, out, rows)
    parallel = _parallel_reads(caplog)
    assert {"/X/data", "/X/indices", "/layers/counts/data", "/layers/counts/indices"} <= parallel
    if fixture == "gzip_small_chunks_h5ad":
        assert "/layers/dense" in parallel


@pytest.mark.parametrize("block_bytes", [1, 300, 5000])
@pytest.mark.parametrize("gap_bytes", [0, 500])
def test_gzip_input_tiny_blocks(
    gzip_small_chunks_h5ad, tmp_path, monkeypatch, block_bytes, gap_bytes
):
    monkeypatch.setattr(_rowcopy, "_GAP_BYTES", gap_bytes)
    monkeypatch.setattr(_appender, "_CHUNK_BYTES", 64)
    for selection in ("contiguous", "every_third", "random", "empty_rows"):
        out = str(tmp_path / f"{selection}.h5ad")
        rows = SELECTIONS[selection]
        _write(
            gzip_small_chunks_h5ad,
            out,
            rows,
            compression="gzip",
            n_jobs=3,
            block_bytes=block_bytes,
        )
        _assert_matches(gzip_small_chunks_h5ad, out, rows)


def test_one_thread_reads_through_h5py(gzip_h5ad, tmp_path, caplog):
    caplog.set_level(logging.INFO, logger="annslicer._gzip_read")
    out = str(tmp_path / "out.h5ad")
    _write(gzip_h5ad, out, SELECTIONS["random"], compression="gzip", n_jobs=1)
    _assert_matches(gzip_h5ad, out, SELECTIONS["random"])
    assert _parallel_reads(caplog) == set()
