"""
Tests for annslicer._gzip_read: parallel reads of gzip-compressed HDF5 datasets.

Every read is compared with an ordinary h5py slice of the same dataset.
"""

from __future__ import annotations

import zlib
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import pytest

from annslicer._gzip_read import _GzipChunks, range_reader


@pytest.fixture(scope="module")
def pool():
    with ThreadPoolExecutor(4) as p:
        yield p


def _ranges(n: int, chunk_rows: int) -> list[tuple[int, int]]:
    """Empty, whole, edge, within-chunk, chunk-aligned and boundary-crossing ranges, plus random."""
    fixed = [
        (0, 0),
        (0, n),
        (n - 1, n),
        (0, 1),
        (1, chunk_rows - 1),
        (0, chunk_rows),
        (chunk_rows, 2 * chunk_rows),
        (chunk_rows - 1, chunk_rows + 1),
        (n // 3, n - n // 3),
    ]
    rng = np.random.default_rng(0)
    rand = [tuple(sorted(int(x) for x in rng.integers(0, n + 1, 2))) for _ in range(30)]
    return [(lo, hi) for lo, hi in fixed + rand if 0 <= lo <= hi <= n]


def _check(ds: h5py.Dataset, pool, expect_parallel: bool) -> None:
    assert (_GzipChunks.open(ds) is not None) == expect_parallel
    with range_reader(ds, pool) as read:
        for lo, hi in _ranges(ds.shape[0], (ds.chunks or (7,))[0]):
            got = read(lo, hi)
            want = ds[lo:hi]
            assert got.dtype == want.dtype
            np.testing.assert_array_equal(got, want, err_msg=f"rows [{lo}, {hi})")


@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int32, np.int64, np.uint16])
@pytest.mark.parametrize("n,chunk", [(1000, 64), (1024, 64), (5, 64), (1, 1), (257, 1)])
def test_1d_matches_h5py(tmp_path, pool, dtype, n, chunk):
    values = (np.random.default_rng(1).random(n) * 1000).astype(dtype)
    with h5py.File(tmp_path / "a.h5", "w") as f:
        ds = f.create_dataset(
            "a", data=values, chunks=(min(chunk, n),), compression="gzip", compression_opts=6
        )
        _check(ds, pool, expect_parallel=True)


@pytest.mark.parametrize(
    "shape,chunks", [((203, 7), (16, 7)), ((10, 3), (10, 3)), ((9, 1), (2, 1))]
)
def test_2d_row_chunks_match_h5py(tmp_path, pool, shape, chunks):
    values = np.random.default_rng(2).random(shape).astype(np.float32)
    with h5py.File(tmp_path / "a.h5", "w") as f:
        ds = f.create_dataset("a", data=values, chunks=chunks, compression="gzip")
        _check(ds, pool, expect_parallel=True)


def _make(f: h5py.File, case: str) -> h5py.Dataset:
    values = np.arange(1000, dtype=np.float32)
    if case == "lzf":
        return f.create_dataset("a", data=values, chunks=(64,), compression="lzf")
    if case == "gzip+shuffle":
        return f.create_dataset("a", data=values, chunks=(64,), compression="gzip", shuffle=True)
    if case == "chunked, uncompressed":
        return f.create_dataset("a", data=values, chunks=(64,))
    if case == "contiguous":
        return f.create_dataset("a", data=values)
    if case == "chunked across columns":
        return f.create_dataset(
            "a", data=values.reshape(100, 10), chunks=(16, 3), compression="gzip"
        )
    if case == "big-endian":
        return f.create_dataset("a", data=values.astype(">f4"), chunks=(64,), compression="gzip")
    if case == "bool":
        return f.create_dataset("a", data=values > 500, chunks=(64,), compression="gzip")
    if case == "unwritten chunks":
        ds = f.create_dataset(
            "a", shape=(1000,), dtype=np.float32, chunks=(64,), compression="gzip"
        )
        ds[0:100] = values[0:100]  # chunks past row 128 are never written
        return ds
    if case == "chunk that skipped the filter":
        ds = f.create_dataset("a", data=values, chunks=(64,), compression="gzip")
        # filter_mask=1: this chunk is stored raw, bypassing gzip (HDF5 allows this per chunk).
        ds.id.write_direct_chunk((64,), values[64:128].tobytes(), filter_mask=1)
        return ds
    raise ValueError(case)


@pytest.mark.parametrize(
    "case",
    [
        "lzf",
        "gzip+shuffle",
        "chunked, uncompressed",
        "contiguous",
        "chunked across columns",
        "big-endian",
        "bool",
        "unwritten chunks",
        "chunk that skipped the filter",
    ],
)
def test_ineligible_datasets_fall_back_to_h5py(tmp_path, pool, case):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        _check(_make(f, case), pool, expect_parallel=False)


def test_no_pool_reads_through_h5py(tmp_path, monkeypatch):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        ds = f.create_dataset("a", data=np.arange(100.0), chunks=(8,), compression="gzip")

        def fail(*args, **kwargs):
            raise AssertionError("must not index chunks without a pool")

        monkeypatch.setattr(_GzipChunks, "open", fail)
        with range_reader(ds, None) as read:
            np.testing.assert_array_equal(read(3, 50), ds[3:50])


def test_corrupt_chunk_raises(tmp_path, pool):
    """A chunk that fails to inflate raises rather than returning wrong data."""
    with h5py.File(tmp_path / "a.h5", "w") as f:
        values = np.arange(256, dtype=np.float32)
        ds = f.create_dataset("a", data=values, chunks=(64,), compression="gzip")
        ds.id.write_direct_chunk((64,), b"not gzip data")
        with range_reader(ds, pool) as read:
            np.testing.assert_array_equal(read(0, 64), values[:64])  # other chunks still fine
            with pytest.raises(zlib.error):
                read(0, 256)


def test_wrong_inflated_size_raises(tmp_path, pool):
    with h5py.File(tmp_path / "a.h5", "w") as f:
        ds = f.create_dataset(
            "a", data=np.arange(256, dtype=np.float32), chunks=(64,), compression="gzip"
        )
        ds.id.write_direct_chunk((64,), zlib.compress(np.zeros(10, np.float32).tobytes()))
        with range_reader(ds, pool) as read, pytest.raises(ValueError, match="inflated to"):
            read(60, 70)
