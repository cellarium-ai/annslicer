# annslicer

**Out-of-core sharding and merging of large AnnData files with minimal memory usage.**

[![License](https://img.shields.io/github/license/cellarium-ai/annslicer?color=white)](LICENSE.md)
[![PyPI](https://img.shields.io/pypi/v/annslicer.svg)](https://pypi.org/project/annslicer)
[![Downloads](https://static.pepy.tech/personalized-badge/annslicer?period=total&units=international_system&left_color=grey&right_color=blue&left_text=pypi%20downloads)](https://pepy.tech/project/annslicer)
[![Stars](https://img.shields.io/github/stars/cellarium-ai/annslicer?color=yellow&logoColor=yellow)](https://github.com/cellarium-ai/annslicer/stargazers)

![Diagram](diagram.png)

Large single-cell datasets stored as `.h5ad` or `.zarr` files can easily exceed available RAM. `annslicer` filters them, slices them into manageable shards and merges them back — without loading full matrices into memory. It uses best practices from `anndata` with a few small speed improvements for random shuffling.

Consolidates best practices into a simple command-line tool.

```bash
annslicer slice input.h5ad output_prefix --size 10000
```

```bash
annslicer slice input.h5ad output_prefix --obs-column cell_type
```

```bash
annslicer filter input.h5ad filtered.h5ad --obs-column keep
```

```bash
annslicer merge output.h5ad shard_*.h5ad
```

## Features

- Shards, filters, and merges `X`, all `layers`, `obs`, `var`, `obsm`, and `uns`
- Handles both dense and sparse (CSR) matrices
- Constant, low memory footprint regardless of file size
- Input supports both `.h5ad` and `.zarr` formats for slicing and filtering
- Merge output supports both `.h5ad` and `.zarr` formats
- **Fixed-size sharding** (`--size`) with optional random cell shuffling — out-of-core, with shards written in parallel (`--jobs`)
- **Categorical sharding** (`--obs-column`) — one shard per category value, named by category
- **Always-include cells** — append control cells (e.g. non-targeting controls) to every shard
- **Auxiliary CSV metadata** — provide extra `obs` columns from a CSV file without modifying the source
- **Cell filtering** — keep only cells matching a boolean obs column, out-of-core, in bounded memory however many cells are kept, with multi-threaded gzip compression (`--jobs`)
- **Merging** — combine shards (including shards with different gene sets) in bounded memory however large each shard is, with multi-threaded gzip (`--jobs`, `--compression`)
- Simple CLI and Python API

## Installation

```bash
pip install annslicer
```

For Zarr input/output support (optional):

```bash
pip install annslicer[zarr]
```

## CLI Usage

`annslicer` provides three subcommands: `slice`, `filter`, and `merge`.

### Sharding a large file

`annslicer slice` supports two sharding modes: fixed-size (default) and categorical.

#### Fixed-size sharding

Split the file into equal-sized shards by cell count:

```bash
annslicer slice input.h5ad output_prefix --size 10000
```

Both `.h5ad` and `.zarr` inputs are supported.

| Argument | Description |
|---|---|
| `input.h5ad` or `input.zarr` | Path to the source file |
| `output_prefix` | Prefix for output files (e.g. `atlas` → `atlas_shard_0.h5ad`, …) |
| `--size N` | Number of cells per shard (default: `10000`) |
| `--shuffle` | Randomly assign cells to shards (each shard is a representative draw) |
| `--seed N` | Random seed for reproducible shuffling (requires `--shuffle`) |
| `--jobs N`, `-j N` | Worker processes (default: one per available CPU, fewer for small inputs; further limited by `--memory-limit`) |
| `--memory-limit SIZE` | Memory budget for the workers, e.g. `16GB` (1 GB = 10⁹ bytes; `GiB` for powers of 1024) (default: half of the available RAM). A sizing target, not a hard cap |
| `--tmpdir PATH` | Directory for `--shuffle` scratch files (default: the system temp directory); see [Shuffling and scratch space](#shuffling-and-scratch-space) |
| `--compression FILTER` | HDF5 compression filter for shard files (e.g. `gzip`, `lzf`); default: no compression |

**Example — basic sharding:**

```bash
annslicer slice /data/large_atlas.h5ad /outputs/atlas --size 20000
```

**Example — shuffled sharding:**

```bash
annslicer slice /data/large_atlas.h5ad /outputs/atlas --size 10000 --shuffle --seed 0
```

**Example — shuffled sharding with explicit resources:**

```bash
annslicer slice /data/large_atlas.h5ad /outputs/atlas --size 10000 --shuffle --seed 0 \
    --jobs 8 --memory-limit 32GB --tmpdir /local/scratch
```

#### Shuffling and scratch space

Shuffling needs scratch space: temporary files about the size of the (uncompressed) `X` and layer matrices, in `--tmpdir` (default: the system temp directory, e.g. `$TMPDIR`). Point it at a large local disk if the default is small. The scratch files are removed when the run finishes or fails, and annslicer checks the free space up front.

The same seed always produces the same shards, regardless of `--jobs`, `--memory-limit`, or `--tmpdir`.

**Example — gzip-compressed shards:**

```bash
annslicer slice /data/large_atlas.h5ad /outputs/atlas --size 10000 --compression gzip
```

Produces: `atlas_shard_0.h5ad`, `atlas_shard_1.h5ad`, …

#### What the shards contain

Every output file holds `X`, the layers, `obs`, `var`, `obsm` and `uns`. **`obsp`, `varm`, `varp` and `raw` are not carried over** (annslicer logs a warning if the input has any of them).

`obs` columns are written so that all shards agree:

- A **categorical column keeps all of its categories in every shard**, including categories that no cell of that shard uses, so the shards can be compared and merged without harmonising them first.
- A categorical column with **more than 50,000 categories is not treated as categorical**. If all its categories are numbers (including numbers stored as text, like `"0.70218"`) it is written as a numeric column, using 32-bit integers or floats whenever that loses nothing; otherwise it is written as a plain string column, with missing values as empty strings. Columns with 50,000 categories or fewer always stay categorical, whatever they look like (cluster `0..30`, donor `"001"`). The limit is `MAX_CATEGORIES` in `annslicer/_obs.py`.
- A **plain string column stays a plain string column**: it is not turned into a categorical, which anndata would otherwise do separately in each shard, giving every shard different categories. Missing values are written as empty strings.

#### Categorical sharding by obs column

Split cells into one shard per category value, named by the category:

```bash
annslicer slice input.h5ad output_prefix --obs-column cell_type
```

| Argument | Description |
|---|---|
| `--obs-column COLUMN` | Categorical obs column to partition on |
| `--csv-file PATH` | Optional CSV file with extra per-cell metadata (see below) |
| `--join-column COLUMN` | Column in the CSV to use as the cell-barcode key (default: first column) |
| `--always-include VALUE [VALUE ...]` | Category values to copy into **every** shard (e.g. non-targeting controls); no dedicated file is written for these categories |
| `--compression FILTER` | HDF5 compression filter; default: no compression |
| `--jobs N`, `-j N` | Threads for reading gzip input and compressing gzip output (default: one per available CPU) |

The `--obs-column` column must be a pandas `Categorical`. If the column comes from `--csv-file`, it is coerced to categorical automatically.

**Example — shard a perturbation dataset by perturbation, including controls in every shard:**

```bash
annslicer slice perturb.h5ad /outputs/perturb \
    --obs-column perturbation \
    --always-include non-targeting
```

Produces: `perturb_KRAS.h5ad`, `perturb_TP53.h5ad`, … (one file per non-control perturbation, each containing the perturbation's cells plus all `non-targeting` cells).

**Example — obs column from an auxiliary CSV:**

```bash
annslicer slice atlas.h5ad /outputs/atlas \
    --obs-column tissue \
    --csv-file metadata.csv
```

The CSV must contain one row per cell. Its first column (or `--join-column`) is matched to the h5ad obs index. All CSV columns are coerced to categorical.

### Filtering cells

Produce a single output file containing only cells for which a boolean obs column is `True`:

```bash
annslicer filter input.h5ad filtered.h5ad --obs-column keep
```

| Argument | Description |
|---|---|
| `input_file` | Path to the source `.h5ad` or `.zarr` file |
| `output_file` | Path for the filtered output `.h5ad` file |
| `--obs-column COLUMN` | *(required)* Column whose truthy values determine which cells to keep |
| `--csv-file PATH` | Optional CSV file with extra per-cell metadata |
| `--join-column COLUMN` | Column in the CSV to use as the cell-barcode key (default: first column) |
| `--compression FILTER` | HDF5 compression filter; default: no compression |
| `--jobs N`, `-j N` | Threads for reading gzip input and compressing gzip output (default: one per available CPU; `1` for a single thread). Other filters, such as `lzf`, run on one thread |

The filter column is interpreted leniently: `bool` dtype is used directly; numeric columns treat non-zero as `True`; string columns accept `"true"`/`"false"`/`"1"`/`"0"` (case-insensitive).

**Example — filter using a pre-existing obs column:**

```bash
annslicer filter atlas.h5ad atlas_qc_pass.h5ad --obs-column qc_pass
```

**Example — filter using a column from an auxiliary CSV:**

```bash
annslicer filter atlas.h5ad atlas_filtered.h5ad \
    --obs-column keep \
    --csv-file cell_flags.csv
```

### Merging shards back into one file

```bash
annslicer merge output.h5ad shard_0.h5ad shard_1.h5ad shard_2.h5ad
```

Output format is inferred from the extension — use `.zarr` for Zarr output (requires `annslicer[zarr]`):

```bash
annslicer merge output.zarr shard_0.h5ad shard_1.h5ad shard_2.h5ad
```

Input files can also be specified as glob patterns (expanded lexicographically):

```bash
annslicer merge output.h5ad "shards/atlas_shard_*.h5ad"
```

| Argument | Description |
|---|---|
| `output_file` | Path for the merged output file (`.h5ad` or `.zarr`) |
| `input_files` | One or more shard paths or glob patterns, in order |
| `--join {inner,outer}` | How to join var (gene) axes when files differ (default: `outer`) |
| `--compression FILTER` | HDF5 compression filter for `.h5ad` output (e.g. `gzip`, `lzf`); default: no compression. Not accepted for `.zarr` output, which zarr compresses with its default codec |
| `--jobs N`, `-j N` | Threads for reading gzip shards and compressing gzip output (default: one per available CPU; `1` for a single thread) |

When shards have **different gene sets**, `--join outer` (default) takes the union of all genes and fills missing entries with zeros; `--join inner` keeps only genes present in every shard. Layers absent from any shard are always dropped.

Values keep their dtype; when shards differ (say `float32` in one and `float64` in another) they are promoted to a common type. Dense layers and `obsm` arrays are carried over. An `obsm` array missing from some shards is filled with zeros for their cells; `obsm` entries that are not dense arrays (such as DataFrames) are skipped with a warning.

**Example — gzip-compressed output:**

```bash
annslicer merge output.h5ad "shards/atlas_shard_*.h5ad" --compression gzip
```

Shards' `X` and `layers` must be stored as CSR (or dense), and `X` and each layer must be stored the same way (sparse or dense) in every shard; CSC input is rejected up front with an error naming the offending shards, before any output is written. The output file must not also be one of the inputs (watch for globs like `*.h5ad` that match a previous output).

Shards do not need matching `obs` categories. A column that is categorical in any shard comes out categorical, with the **union of all shards' categories** in order of first appearance (plain strings from other shards are added as categories, and shards without the column get missing values). If the shards disagree on the type of a column's values (numbers in one, text in another), the values are cast to strings and a message is logged. As in slicing, a merged categorical with more than 50,000 categories is written as a numeric or string column instead. Category order is not preserved beyond first appearance, and the categories' "ordered" flag is kept only if every shard has identical ordered categories. Colour lists in `uns` (such as `leiden_colors`) come from the first shard and are not updated to match merged categories.

### Global options

| Flag | Description |
|---|---|
| `--debug` | Enable verbose debug-level logging |

## Python API

```python
from annslicer import shard_h5ad, shard_by_obs_column, filter_h5ad, merge_out_of_core

# --- Fixed-size sharding ---

# Basic sharding (h5ad or zarr input)
shard_h5ad("large_atlas.h5ad", "atlas", shard_size=20000)
shard_h5ad("large_atlas.zarr", "atlas", shard_size=20000)  # requires annslicer[zarr]

# Shuffled sharding — cells are randomly distributed across shards
shard_h5ad("large_atlas.h5ad", "atlas", shard_size=20000, shuffle=True, seed=0)

# Explicit resources, for shuffled or unshuffled sharding (defaults: n_jobs=one per CPU, memory_limit=half of RAM).
# Worker processes are started safely, so no `if __name__ == "__main__":` guard is needed.
shard_h5ad(
    "large_atlas.h5ad",
    "atlas",
    shard_size=20000,
    shuffle=True,
    seed=0,
    n_jobs=8,
    memory_limit="32GB",
    tmpdir="/local/scratch",
)

# Gzip-compressed shards — smaller files at the cost of write speed
shard_h5ad("large_atlas.h5ad", "atlas", shard_size=20000, compression="gzip")

# Custom output filenames — provide explicit paths instead of auto-generated names
shard_h5ad(
    "large_atlas.h5ad",
    "atlas",  # ignored when output_filenames is provided
    shard_size=20000,
    output_filenames=["batch_0.h5ad", "batch_1.h5ad", "batch_2.h5ad"],
)

# --- Categorical sharding by obs column ---

# Shard by a categorical obs column — one file per category, named by category value
shard_by_obs_column("atlas.h5ad", "atlas", obs_column="tissue")
# Produces: atlas_brain.h5ad, atlas_liver.h5ad, atlas_lung.h5ad, …

# Perturbation dataset — include control cells in every shard
shard_by_obs_column(
    "perturb.h5ad",
    "perturb",
    obs_column="perturbation",
    always_include=["non-targeting"],
)

# Obs column from an auxiliary CSV (coerced to categorical automatically)
shard_by_obs_column(
    "atlas.h5ad",
    "atlas",
    obs_column="tissue",
    csv_file="metadata.csv",  # first column matched to obs index
)

# --- Filtering ---

# Keep only cells where obs column is truthy (bool, 0/1, or 'True'/'False' strings)
filter_h5ad("atlas.h5ad", "atlas_qc.h5ad", obs_column="qc_pass")

# Filter using a boolean column from an auxiliary CSV
filter_h5ad("atlas.h5ad", "atlas_filtered.h5ad", obs_column="keep", csv_file="flags.csv")

# Gzip-compressed output; gzip input and output are (de)compressed on 8 threads (default: one per CPU)
filter_h5ad("atlas.h5ad", "atlas_qc.h5ad", obs_column="qc_pass", compression="gzip", n_jobs=8)

# --- Merging ---

# Merge shards back into one file (identical-var fast path used automatically)
merge_out_of_core(["atlas_shard_0.h5ad", "atlas_shard_1.h5ad"], "merged.h5ad")

# Merge shards with different gene sets — outer join (union, fills absent genes with 0)
merge_out_of_core(["shard_a.h5ad", "shard_b.h5ad"], "merged.h5ad", join="outer")

# Merge shards with different gene sets — inner join (intersection only)
merge_out_of_core(["shard_a.h5ad", "shard_b.h5ad"], "merged.h5ad", join="inner")

# Gzip-compressed output; gzip shards are read and the output compressed on 8 threads
merge_out_of_core(shards, "merged.h5ad", compression="gzip", n_jobs=8)
```

## How it works

### Fixed-size slicing
1. Opens the input file lazily for both `.h5ad` and `.zarr`: `X` and every layer stay on disk (sparse matrices through `anndata.io.sparse_dataset`, dense ones as plain h5py / zarr arrays), while `obs`, `var`, `obsm` and `uns` are read into memory.
2. Without shuffling, each shard is one contiguous row range, read with a single slice per matrix. Shards are independent, so worker processes each read and write their own shards in parallel.
3. With shuffling, a global cell permutation is generated up front with `numpy.random.default_rng(seed)`, and the shards are built in two sequential passes instead of fetching each shard's cells at random from the input (which costs a small read per cell, or a chunk decompression per cell for compressed input):
   - **Pass 1 (scatter):** worker processes stream the input in contiguous row blocks, sort each block's rows by the shard they belong to, and write them to scratch files.
   - **Pass 2 (gather):** worker processes read back the rows of each group of shards from the scratch files, put them in their final shuffled order, and write the shards.
4. The number of workers (and, when shuffling, the block sizes) are chosen from `--memory-limit`, so memory stays bounded however large the file is.
5. Each shard is reassembled into a valid `AnnData` object and written to disk.

### Categorical slicing
1. Opens the input file in the same backed/lazy mode as fixed-size slicing.
2. If `--csv-file` is provided, reads the CSV and merges it into `adata.obs` in memory (the backing file is never written to). All new columns are coerced to categorical.
3. Validates that the target column is categorical. Validates that any `--always-include` values exist in the category list.
4. Sanitises category names to safe filename fragments (`re.sub(r'[^\w.-]', '_', name)`); raises an error if two names collide after sanitisation.
5. For each non-always-include category: collects cell indices via `numpy.where`, appends always-include indices, sorts for sequential I/O, then writes the shard with the same bounded-memory writer as filtering (below). Empty categories are skipped with a warning.

### Filtering
1. Opens the input file in backed/lazy mode.
2. Optionally merges an auxiliary CSV into `adata.obs` (same merge logic as categorical slicing).
3. Reads the filter column and coerces it to boolean leniently (bool → direct; numeric → non-zero; string → `'true'`/`'false'`/`'1'`/`'0'`).
4. Collects the indices of cells where the column is `True` and writes them to a new file without ever holding the selected matrices in memory:
   - `obs`, `var`, `obsm` and `uns` are written first, by anndata.
   - For each sparse matrix, the output `data` / `indices` datasets are created at their final size, computed from the input `indptr` alone; `indptr` is written block by block alongside them. `indices` are written as 32-bit integers whenever the number of genes allows.
   - The matrices are then copied in blocks of about 256 MB of input: each block is a few contiguous row ranges (runs of kept cells, joined across short gaps), read with one slice each, reduced to the kept cells and appended to the output. Memory therefore stays around a gigabyte however many cells are kept.
   - Gzip-compressed `.h5ad` input is read in parallel: the location of each chunk in the file is looked up once, then the chunks are read and decompressed with zlib on `--jobs` threads instead of one after another inside h5py. This applies to arrays chunked by rows with gzip as their only filter (which is how anndata writes sparse matrices with `compression="gzip"`); other inputs (zarr, `lzf`, uncompressed) are read through h5py or zarr as usual.
   - With `--compression gzip`, output chunks are compressed with zlib on the same threads and written as ready-made gzip chunks, which produces an ordinary gzip-compressed file; the next block is read in the background meanwhile.
   - The file is written as `<output_file>.partial` and renamed when complete, so an interrupted run never leaves a file that looks finished.

### Merging
1. Reads `obs`, `var`, and `uns` from **all** shards to build a skeleton output file; the `obs` tables are combined column by column, taking the union of the categories of categorical columns.
2. Computes the merged `var` index: union (outer join) or intersection (inner join) of gene sets across all shards. If every shard shares the identical `var`, remapping is skipped entirely (fast path).
3. Sizes the output from each shard's metadata, without reading matrix data. Only an inner join that drops genes needs a scan: the `indices` of shards that lose genes are read a block at a time to count the entries that survive.
4. Copies `X`, layers and `obsm` shard by shard into the pre-allocated output arrays, with the same block-by-block engine as filtering (above): each block of about 256 MB is read, its columns are remapped onto the merged gene order where needed (re-sorting each row's entries, and dropping genes outside an inner join), and it is appended to the output. Memory therefore stays around a gigabyte plus the merged `obs`, however large the shards are.
   - Gzip-compressed `.h5ad` shards are read in parallel, decompressing their chunks on `--jobs` threads, and the next block is read in the background (as in filtering).
   - With `--compression gzip`, the output chunks are compressed on the same threads and written as ready-made gzip chunks; `obs` and `var` are compressed by h5py. A shard without `X` contributes empty rows (zeros for a dense `X`).
5. Layers absent from any shard are dropped so every cell has consistent layer coverage.

> **Note:** CSC (column-compressed) sparse matrices are not supported for out-of-core row-slicing. Convert to CSR before sharding; `--shuffle`, `filter` and `--obs-column` sharding reject CSC input with an error before writing anything.

## Benchmarks

Run on a synthetic sparse anndata object with 40k cells and 30k genes (about 1,500 non-zeros per cell; `X` and one layer, about 1 GB of uncompressed data), cut into 5k-cell shards, on a laptop with warm file caches. All shards are written gzip-compressed, for annslicer and the baselines alike. Reproduce with `make benchmark`, or benchmark your own `.h5ad` file with `make benchmark INPUT=my_file.h5ad` (see [CONTRIBUTING.md](CONTRIBUTING.md)).

The `anndata` baselines use only what anndata itself offers: `read_h5ad(backed="r")` for h5ad, and `read_zarr` for zarr, which loads the whole store into memory because anndata has no backed mode for zarr. The `annslicer` shuffle rows marked "1 job" run in a single process, so their memory is directly comparable with the baselines.

### For h5ad format

| Slicing method | Mean runtime (s) | Peak memory (MB) |
|---|---|---|
| `anndata` backed | 18.3 | 614 |
| `annslicer slice` (1 job) | 18.0 | 134 |
| `annslicer slice --jobs 4` (explicit 4 workers) | 5.4 | ≈1295 (all processes)\* |
| `anndata` backed with shuffle | 19.3 | 616 |
| `annslicer slice --shuffle` (1 job) | 19.1 | 491 |
| `annslicer slice --shuffle --jobs 4` (explicit 4 workers) | 6.0 | ≈2569 (all processes)\* |

### For zarr format

| Slicing method | Mean runtime (s) | Peak memory (MB) |
|---|---|---|
| `anndata` `read_zarr` (in memory) | 18.9 | 1095 |
| `annslicer slice` (1 job) | 18.3 | 142 |
| `annslicer slice --jobs 4` (explicit 4 workers) | 5.5 | ≈1590 (all processes)\* |
| `anndata` `read_zarr` (in memory) with shuffle | 20.0 | 1096 |
| `annslicer slice --shuffle` (1 job) | 19.4 | 491 |
| `annslicer slice --shuffle --jobs 4` (explicit 4 workers) | 6.1 | ≈2978 (all processes)\* |

\* Summed resident memory of the main process and its workers, sampled during the run: an upper-bound estimate, since it counts shared pages once per process. It grows roughly linearly with the number of workers: each holds about one shard's worth of buffers plus its own imported libraries. `--memory-limit` caps the number of workers.

What these show:

- **Time:** compressing the output shards (gzip) dominates the run time here, so single-process annslicer is on par with the anndata baselines, shuffled or not. Parallel workers split that work: 4 jobs were about 3x faster, shuffled or not.
- **Memory, unshuffled:** at one job annslicer holds only the shard being written: more than 4x less than anndata's backed mode and about 8x less than `read_zarr`, which has to hold the whole store. With several workers the total grows with the worker count.
- **Memory, shuffled:** at one job annslicer uses somewhat less than the baselines. With several workers the total grows with the worker count, bounded by `--memory-limit`.
- **Where the shuffle design matters most is not measured here:** this input is uncompressed and sits in the file cache, which is the best case for per-cell random reads (the anndata backed shuffle). Compressed or cold-storage inputs make those reads much slower, while annslicer reads the input sequentially, once. Use `make benchmark INPUT=...` to measure your own data.

For shuffled sharding of files too large for memory, use `annslicer slice --shuffle`.

## Real usage on real data

The 2.4M single-cell heart dataset at https://singlecell.broadinstitute.org/single_cell/study/SCP3689 is around 44GB on disk.

This benchmark can be reproduced by running
```console
make benchmark INPUT=HeartMap_V1.0_raw_counts.h5ad PYTEST_ARGS="--log-cli-level=INFO --benchmark-json=results.json"
```
on a google `n1-standard-16` VM with 60GB RAM and a 500GB SSD boot disk. Benchmarks here all write gzipped output files.

| Slicing method | Mean runtime (s) | Peak memory (MB) |
|---|---|---|
| `anndata` backed with shuffle | 1593 | ≈4465 |
| `annslicer slice --shuffle --jobs 1` (forced 1 job) | 1113 | ≈4485 |
| `annslicer slice --shuffle --jobs auto` (used 16 workers) | 163 | ≈16923 (all processes)\* |

\* As in the tables above. The 248 output shards total about 12 GB (gzip), roughly 48 MB each.

With one job annslicer is about 1.4x faster than the `anndata` backed shuffle at the same memory. With all 16 vCPUs it is about 10x faster, and memory grows to roughly 1 GB per worker, well within the default memory limit (half of the 60GB RAM).

## License

BSD 3-clause
