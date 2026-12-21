"""
Tests for merge's threaded gzip path: parallel reads of gzip shards (annslicer._gzip_read),
``compression=`` output with chunks compressed on a thread pool (annslicer._appender), and
``n_jobs``.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from annslicer import _appender
from annslicer import merge as merge_mod
from annslicer.merge import merge_out_of_core
from annslicer.slice import shard_h5ad


def _dense(m) -> np.ndarray:
    return m.toarray() if sp.issparse(m) else np.asarray(m)


def _gzip_shards(src: str, tmp_path: Path, shard_size: int = 40) -> list[str]:
    """Slice *src* into gzip-compressed shards, in order."""
    prefix = str(tmp_path / "shards" / "s")
    shard_h5ad(src, prefix, shard_size=shard_size, compression="gzip", n_jobs=1)
    n = -(-ad.read_h5ad(src, backed="r").n_obs // shard_size)
    return [f"{prefix}_shard_{i}.h5ad" for i in range(n)]


def _compressions(elem) -> set:
    """The compression filters of *elem*, if it is a dataset, or of every dataset under it."""
    if isinstance(elem, h5py.Dataset):
        return {elem.compression}
    found: set = set()
    elem.visititems(
        lambda _, obj: found.add(obj.compression) if isinstance(obj, h5py.Dataset) else None
    )
    return found


def _parallel_reads(caplog) -> int:
    return sum(r.name == "annslicer._gzip_read" for r in caplog.records)


# ---------------------------------------------------------------------------
# Round trips: slice into gzip shards, merge back, compare with the original
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("compression", [None, "gzip", "lzf"])
@pytest.mark.parametrize("n_jobs", [1, 4])
def test_sparse_round_trip(synthetic_sparse_h5ad, tmp_path, caplog, compression, n_jobs):
    caplog.set_level(logging.INFO, logger="annslicer._gzip_read")
    shards = _gzip_shards(synthetic_sparse_h5ad, tmp_path)
    out = str(tmp_path / "merged.h5ad")
    merge_out_of_core(shards, out, compression=compression, n_jobs=n_jobs)

    original, merged = ad.read_h5ad(synthetic_sparse_h5ad), ad.read_h5ad(out)
    assert list(merged.obs_names) == list(original.obs_names)
    assert list(merged.var_names) == list(original.var_names)
    np.testing.assert_array_equal(_dense(merged.X), _dense(original.X))
    np.testing.assert_array_equal(
        _dense(merged.layers["counts"]), _dense(original.layers["counts"])
    )
    np.testing.assert_allclose(merged.obsm["X_pca"], original.obsm["X_pca"], rtol=1e-6)
    assert merged.X.has_sorted_indices
    # Parallel reads of the gzip shards happen whenever there is more than one thread.
    assert (_parallel_reads(caplog) > 0) == (n_jobs > 1)
    with h5py.File(out, "r") as f:
        for name in ("X/data", "X/indices", "X/indptr", "layers/counts/data", "obsm/X_pca"):
            assert f[name].compression == compression, name
        if compression == "gzip":
            assert f["X/data"].compression_opts == 4
            # obs (written by anndata) is compressed too.  Depending on the anndata / pandas
            # versions, its index is one string dataset or a group of datasets (a
            # "nullable-string-array": values + mask), so check every dataset under it.
            assert _compressions(f["obs/_index"]) == {"gzip"}


@pytest.mark.parametrize("n_jobs", [1, 3])
def test_dense_round_trip(synthetic_h5ad, tmp_path, n_jobs):
    shards = _gzip_shards(synthetic_h5ad, tmp_path)
    out = str(tmp_path / "merged.h5ad")
    merge_out_of_core(shards, out, compression="gzip", n_jobs=n_jobs)
    original, merged = ad.read_h5ad(synthetic_h5ad), ad.read_h5ad(out)
    np.testing.assert_array_equal(_dense(merged.X), _dense(original.X))
    with h5py.File(out, "r") as f:
        assert f["X"].compression == "gzip"
        assert f["X"].attrs["encoding-type"] == "array"


def test_small_output_chunks_carry_across_shards(synthetic_sparse_h5ad, tmp_path, monkeypatch):
    """Tiny output chunks: unfinished chunks are carried from one shard to the next."""
    monkeypatch.setattr(_appender, "_CHUNK_BYTES", 64)
    shards = _gzip_shards(synthetic_sparse_h5ad, tmp_path, shard_size=17)
    out = str(tmp_path / "merged.h5ad")
    merge_out_of_core(shards, out, compression="gzip", n_jobs=3)
    original, merged = ad.read_h5ad(synthetic_sparse_h5ad), ad.read_h5ad(out)
    np.testing.assert_array_equal(_dense(merged.X), _dense(original.X))
    np.testing.assert_array_equal(
        _dense(merged.layers["counts"]), _dense(original.layers["counts"])
    )


# ---------------------------------------------------------------------------
# Joins with differing, unsorted gene sets: same result as the reference merge
# ---------------------------------------------------------------------------


def _shard(tmp_path: Path, name: str, genes: list[str], *, dense: bool, seed: int) -> str:
    rng = np.random.default_rng(seed)
    X = sp.random(30, len(genes), density=0.3, format="csr", dtype=np.float32, random_state=rng)
    adata = ad.AnnData(
        X=X.toarray() if dense else X,
        obs=pd.DataFrame(index=[f"{name}_c{i}" for i in range(30)]),
        var=pd.DataFrame(index=genes),
        layers={} if dense else {"counts": X.copy()},
    )
    path = str(tmp_path / f"{name}.h5ad")
    adata.write_h5ad(path, compression="gzip")
    return path


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("join", ["outer", "inner"])
def test_joins_match_reference(tmp_path, dense, join):
    rng = np.random.default_rng(5)
    genes_a = list(rng.permutation([f"g{i:03d}" for i in range(40)]))
    genes_b = list(rng.permutation([f"g{i:03d}" for i in range(15, 55)]))
    shards = [
        _shard(tmp_path, "A", genes_a, dense=dense, seed=1),
        _shard(tmp_path, "B", genes_b, dense=dense, seed=2),
        _shard(tmp_path, "C", genes_a, dense=dense, seed=3),
    ]
    reference = str(tmp_path / "reference.h5ad")
    merge_out_of_core(shards, reference, join=join, n_jobs=1)
    out = str(tmp_path / "threaded.h5ad")
    merge_out_of_core(shards, out, join=join, compression="gzip", n_jobs=4)

    ref, got = ad.read_h5ad(reference), ad.read_h5ad(out)
    assert list(got.obs_names) == list(ref.obs_names)
    assert list(got.var_names) == list(ref.var_names)
    np.testing.assert_array_equal(_dense(got.X), _dense(ref.X))
    if not dense:
        np.testing.assert_array_equal(_dense(got.layers["counts"]), _dense(ref.layers["counts"]))
        assert got.X.has_sorted_indices


# ---------------------------------------------------------------------------
# Shards without X, mixed formats, bad arguments
# ---------------------------------------------------------------------------


def _write(tmp_path: Path, name: str, X, n: int = 6) -> str:
    adata = ad.AnnData(
        X=X,
        obs=pd.DataFrame(index=[f"{name}{i}" for i in range(n)]),
        var=pd.DataFrame(index=[f"g{j}" for j in range(4)]),
    )
    path = str(tmp_path / f"{name}.h5ad")
    adata.write_h5ad(path)
    return path


@pytest.mark.parametrize("dense", [False, True])
@pytest.mark.parametrize("n_jobs", [1, 2])
def test_shard_without_x_gives_empty_rows(tmp_path, dense, n_jobs):
    values = np.arange(24, dtype=np.float32).reshape(6, 4)
    X = values if dense else sp.csr_matrix(values)
    shards = [_write(tmp_path, "a", X), _write(tmp_path, "b", None), _write(tmp_path, "c", X)]
    out = str(tmp_path / "merged.h5ad")
    merge_out_of_core(shards, out, compression="gzip", n_jobs=n_jobs)
    merged = _dense(ad.read_h5ad(out).X)
    np.testing.assert_array_equal(merged, np.vstack([values, np.zeros((6, 4)), values]))


def test_mixed_sparse_and_dense_x_rejected(tmp_path):
    values = np.ones((6, 4), dtype=np.float32)
    shards = [_write(tmp_path, "a", sp.csr_matrix(values)), _write(tmp_path, "b", values)]
    with pytest.raises(ValueError, match="sparse in some shards and dense in others"):
        merge_out_of_core(shards, str(tmp_path / "merged.h5ad"))


def test_compression_rejected_for_zarr_output(synthetic_sparse_h5ad, tmp_path):
    out = tmp_path / "merged.zarr"
    with pytest.raises(ValueError, match="h5ad output only"):
        merge_out_of_core([synthetic_sparse_h5ad], str(out), compression="gzip")
    assert not out.exists()


def test_bad_n_jobs(synthetic_sparse_h5ad, tmp_path):
    with pytest.raises(ValueError, match="n_jobs"):
        merge_out_of_core([synthetic_sparse_h5ad], str(tmp_path / "m.h5ad"), n_jobs=0)


def test_cli_passes_compression_and_jobs(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(merge_mod, "merge_out_of_core", lambda *a, **kw: seen.update(kw))
    shard = tmp_path / "s.h5ad"
    shard.touch()
    parser = argparse.ArgumentParser()
    merge_mod.register_subcommand(parser.add_subparsers())
    args = parser.parse_args(["merge", "out.h5ad", str(shard), "--compression", "gzip", "-j", "3"])
    args.func(args)
    assert seen["compression"] == "gzip"
    assert seen["n_jobs"] == 3
