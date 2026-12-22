"""
Tests for merge through the row-copy engine (annslicer._rowcopy): shards are copied a block
of rows at a time, so memory is bounded; dense layers and obsm are carried over; values keep
their dtype, promoted to a common one when shards differ.

Results are compared with anndata's in-memory ``ad.concat``.
"""

from __future__ import annotations

import logging
import tracemalloc
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from annslicer import _appender, _rowcopy
from annslicer.merge import merge_out_of_core


def _dense(m) -> np.ndarray:
    return m.toarray() if sp.issparse(m) else np.asarray(m)


def _shard(
    tmp_path: Path,
    name: str,
    genes: list[str],
    *,
    n: int = 37,
    seed: int = 0,
    dense_x: bool = False,
    dtype=np.float32,
    obsm: dict | None = None,
    compression: str | None = "gzip",
) -> str:
    """A shard with X, a sparse int32 layer, a dense layer and an obsm array; empty rows too."""
    rng = np.random.default_rng(seed)
    X = sp.random(n, len(genes), density=0.3, format="lil", dtype=np.float64, random_state=rng)
    X[[0, n // 2], :] = 0
    X = X.tocsr().astype(dtype)
    adata = ad.AnnData(
        X=X.toarray() if dense_x else X,
        obs=pd.DataFrame(index=[f"{name}_c{i}" for i in range(n)]),
        var=pd.DataFrame(index=genes),
        layers={
            "counts": sp.csr_matrix(rng.integers(0, 4, (n, len(genes))).astype(np.int32)),
            "dense": rng.random((n, len(genes)), dtype=np.float32),
        },
        obsm={"X_pca": rng.random((n, 5))} if obsm is None else obsm,
    )
    path = str(tmp_path / f"{name}.h5ad")
    adata.write_h5ad(path, compression=compression)
    return path


def _expected(paths: list[str], join: str, var_names) -> ad.AnnData:
    """anndata's in-memory merge, with zeros (not NaN) for genes a shard lacks."""
    adatas = [ad.read_h5ad(p) for p in paths]
    kwargs = {"fill_value": 0} if join == "outer" else {}
    return ad.concat(adatas, join=join, merge="first", **kwargs)[:, list(var_names)]


def _assert_merged(out: str, paths: list[str], join: str = "outer") -> ad.AnnData:
    got = ad.read_h5ad(out)
    expected = _expected(paths, join, got.var_names)
    assert list(got.obs_names) == list(expected.obs_names)
    assert sorted(got.var_names) == sorted(expected.var_names)
    for name, a, b in [("X", got.X, expected.X)] + [
        (f"layers/{k}", got.layers[k], expected.layers[k]) for k in expected.layers
    ]:
        assert sp.issparse(a) == sp.issparse(b), name
        np.testing.assert_array_equal(_dense(a), _dense(b), err_msg=name)
        if sp.issparse(a):
            assert a.has_sorted_indices, name
    assert set(got.layers) == set(expected.layers)
    return got


# Three shards with different, unsorted gene sets; B lacks some of A's genes and adds others.
_RNG = np.random.default_rng(11)
_GENES_A = list(_RNG.permutation([f"g{i:03d}" for i in range(30)]))
_GENES_B = list(_RNG.permutation([f"g{i:03d}" for i in range(10, 45)]))


@pytest.fixture()
def three_shards(tmp_path) -> list[str]:
    return [
        _shard(tmp_path, "A", _GENES_A, seed=1),
        _shard(tmp_path, "B", _GENES_B, seed=2, n=23),
        _shard(tmp_path, "C", _GENES_A, seed=3),
    ]


# ---------------------------------------------------------------------------
# Values match ad.concat, with blocks and output chunks far smaller than a shard
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("join", ["outer", "inner"])
@pytest.mark.parametrize("block_bytes", [1, 200, 10**9])
@pytest.mark.parametrize("n_jobs", [1, 3])
def test_tiny_blocks_match_concat(three_shards, tmp_path, monkeypatch, join, block_bytes, n_jobs):
    monkeypatch.setattr(_rowcopy, "_BLOCK_BYTES", block_bytes)
    monkeypatch.setattr(_appender, "_CHUNK_BYTES", 64)  # unfinished chunks carried across shards
    out = str(tmp_path / "merged.h5ad")
    merge_out_of_core(three_shards, out, join=join, compression="gzip", n_jobs=n_jobs)
    got = _assert_merged(out, three_shards, join)
    expected_pca = np.vstack([ad.read_h5ad(p).obsm["X_pca"] for p in three_shards])
    np.testing.assert_array_equal(got.obsm["X_pca"], expected_pca)


@pytest.mark.parametrize("join", ["outer", "inner"])
@pytest.mark.parametrize("block_bytes", [1, 500])
def test_dense_x_tiny_blocks(tmp_path, monkeypatch, join, block_bytes):
    monkeypatch.setattr(_rowcopy, "_BLOCK_BYTES", block_bytes)
    paths = [
        _shard(tmp_path, "A", _GENES_A, seed=1, dense_x=True),
        _shard(tmp_path, "B", _GENES_B, seed=2, dense_x=True),
    ]
    out = str(tmp_path / "merged.h5ad")
    merge_out_of_core(paths, out, join=join, n_jobs=2)
    _assert_merged(out, paths, join)


def test_zarr_output_tiny_blocks(three_shards, tmp_path, monkeypatch):
    pytest.importorskip("zarr", reason="zarr not installed")
    monkeypatch.setattr(_rowcopy, "_BLOCK_BYTES", 300)
    out = str(tmp_path / "merged.zarr")
    merge_out_of_core(three_shards, out, n_jobs=2)
    got = ad.read_zarr(out)
    expected = _expected(three_shards, "outer", got.var_names)
    np.testing.assert_array_equal(_dense(got.X), _dense(expected.X))
    np.testing.assert_array_equal(got.layers["dense"], expected.layers["dense"])


# ---------------------------------------------------------------------------
# Dense layers, obsm and dtypes
# ---------------------------------------------------------------------------


def test_dense_layer_is_carried_over(three_shards, tmp_path):
    out = str(tmp_path / "merged.h5ad")
    merge_out_of_core(three_shards, out)
    with h5py.File(out, "r") as f:
        assert f["layers/dense"].attrs["encoding-type"] == "array"
        assert f["layers/dense"].dtype == np.float32
        assert f["layers/counts/data"].dtype == np.int32


def test_dtypes_kept_and_promoted(tmp_path):
    same = [_shard(tmp_path, n, _GENES_A, seed=i) for i, n in enumerate(["a", "b"])]
    out = str(tmp_path / "same.h5ad")
    merge_out_of_core(same, out)
    with h5py.File(out, "r") as f:
        assert f["X/data"].dtype == np.float32
        assert f["X/indices"].dtype == np.int32
        assert f["X/indptr"].dtype == np.int64
        assert f["obsm/X_pca"].dtype == np.float64

    mixed = [
        _shard(tmp_path, "f32", _GENES_A, seed=1, dtype=np.float32),
        _shard(tmp_path, "f64", _GENES_A, seed=2, dtype=np.float64),
    ]
    out = str(tmp_path / "mixed.h5ad")
    merge_out_of_core(mixed, out)
    with h5py.File(out, "r") as f:
        assert f["X/data"].dtype == np.float64
    _assert_merged(out, mixed)


def test_obsm_missing_from_a_shard_is_zero(tmp_path):
    rng = np.random.default_rng(0)
    pca = rng.random((37, 4))
    paths = [
        _shard(tmp_path, "A", _GENES_A, obsm={"X_pca": pca, "X_umap": rng.random((37, 2))}),
        _shard(tmp_path, "B", _GENES_A, n=20, obsm={"X_pca": rng.random((20, 4))}),
    ]
    out = str(tmp_path / "merged.h5ad")
    merge_out_of_core(paths, out)
    got = ad.read_h5ad(out)
    assert got.obsm["X_umap"].shape == (57, 2)
    np.testing.assert_array_equal(got.obsm["X_umap"][37:], 0)
    np.testing.assert_array_equal(got.obsm["X_pca"][:37], pca)


def test_obsm_width_mismatch_rejected(tmp_path):
    rng = np.random.default_rng(0)
    paths = [
        _shard(tmp_path, "A", _GENES_A, obsm={"X_pca": rng.random((37, 4))}),
        _shard(tmp_path, "B", _GENES_A, obsm={"X_pca": rng.random((37, 5))}),
    ]
    out = tmp_path / "merged.h5ad"
    with pytest.raises(ValueError, match="obsm/X_pca has a different shape"):
        merge_out_of_core(paths, str(out))
    assert not out.exists()


def test_unsupported_obsm_is_skipped_with_warning(tmp_path, caplog):
    frame = pd.DataFrame({"a": np.arange(37.0)}, index=[f"A_c{i}" for i in range(37)])
    paths = [_shard(tmp_path, "A", _GENES_A, obsm={"X_pca": np.ones((37, 2)), "meta": frame})]
    out = str(tmp_path / "merged.h5ad")
    with caplog.at_level(logging.WARNING, logger="annslicer.merge"):
        merge_out_of_core(paths, out)
    assert "obsm/meta" in caplog.text
    got = ad.read_h5ad(out)
    assert set(got.obsm) == {"X_pca"}


def test_layer_sparse_in_one_shard_dense_in_another_rejected(tmp_path):
    a = _shard(tmp_path, "A", _GENES_A)
    adata = ad.read_h5ad(_shard(tmp_path, "B", _GENES_A))
    adata.layers["counts"] = adata.layers["counts"].toarray()
    b = str(tmp_path / "B_dense.h5ad")
    adata.write_h5ad(b)
    with pytest.raises(ValueError, match="layers/counts is sparse in some shards and dense"):
        merge_out_of_core([a, b], str(tmp_path / "merged.h5ad"))


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------


def test_memory_is_bounded_by_block_size(tmp_path, monkeypatch):
    """
    Each shard holds 32 MB of X (in few cells, so obs is small); merging must peak well below
    one shard, since no shard is read whole.
    """
    monkeypatch.setattr(_rowcopy, "_BLOCK_BYTES", 10**6)
    # Output chunks (whose unfinished last one is carried between blocks) well below a block.
    monkeypatch.setattr(_appender, "_CHUNK_BYTES", 2**16)
    n_cells, n_genes, density = 2_000, 10_000, 0.2
    paths = []
    for i in range(2):
        X = sp.random(
            n_cells, n_genes, density=density, format="csr", dtype=np.float32, random_state=i
        )
        adata = ad.AnnData(
            X=X,
            obs=pd.DataFrame(index=[f"s{i}_c{j}" for j in range(n_cells)]),
            var=pd.DataFrame(index=[f"g{j}" for j in range(n_genes)]),
        )
        paths.append(str(tmp_path / f"s{i}.h5ad"))
        adata.write_h5ad(paths[-1], compression="gzip")
    shard_bytes = int(density * n_cells * n_genes) * 8  # float32 data + int32 indices

    out = str(tmp_path / "merged.h5ad")
    tracemalloc.start()
    try:
        merge_out_of_core(paths, out, compression="gzip", n_jobs=2)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < shard_bytes / 4, (
        f"peak {peak / 1e6:.1f} MB for {shard_bytes / 1e6:.1f} MB shards"
    )
    _assert_merged(out, paths)
