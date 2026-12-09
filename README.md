# WFDF — Website Fingerprinting Dataset Format

WFDF is a high-performance, parallel, compressed binary format designed for high-throughput Website Fingerprinting datasets. It replaces standard `.npz` archives with a standardized binary layout featuring parallel chunked Zstandard compression, memory-mapped C decompression, and hardware-accelerated SHA-256 integrity verification.

This repository provides the official reference implementation of **WFDF** from our published journal article (**Open Access:** [Download / Read Paper](https://link.springer.com/article/10.1007/s44443-026-01137-z) | [BibTeX Citation](#citation)).

---

## Directory Structure

```text
wfdf/
├── pyproject.toml          # Package metadata & build configuration
├── setup.py                # C extension compiler script (wfdf_native)
├── pixi.toml               # Local Pixi environment & task configuration
├── LICENSE                 # MIT License
├── README.md               # Documentation
├── src/                    # Package source code
│   ├── wfdf.py             # High-level Python API & CLI converter
│   └── wfdf_native.c       # Native C extension for parallel zstd & SHA-256
└── tests/                  # Unit test suite
    └── test_core.py        # Core round-trip, dtype, selective load, and integrity tests
```

---

## Installation

### From Source (Pixi — Recommended)

Pixi automatically provisions `zstd`, `OpenSSL`, and the Python dependencies across Windows, Linux, and macOS (requires a system C compiler such as `gcc`, `clang`, or MSVC Build Tools):

```bash
pixi install
pixi run build-extension
```

### From Source (pip)

Requires a C compiler, `libzstd`, and `OpenSSL` (`libcrypto`) headers and libraries:

```bash
pip install .
```

Or directly from the GitHub repository:

```bash
pip install git+https://github.com/irsyadpage/wfdf.git
```

---

## Running Unit Tests

```bash
# Via Pixi
pixi run test

# Or directly with pytest
pytest tests/
```

---

## Usage

```python
import numpy as np
import wfdf

X = np.random.rand(10000, 100).astype(np.float32)
y = np.arange(10000, dtype=np.int32)

# Write arrays to .wfdf
wfdf.save("dataset.wfdf", X=X, y=y, level=9)

# Load all arrays
data = wfdf.load("dataset.wfdf")
X_loaded = data["X"]
y_loaded = data["y"]

# Selective loading (skip unrequested arrays)
labels_only = wfdf.load("dataset.wfdf", keys=["y"])

# Inspect header metadata without decompressing payloads
header = wfdf.read_wfdf_header("dataset.wfdf")

# Convert a legacy dataset (.npz, .npy, .pkl) to .wfdf
wfdf.convert_format(in_file="dataset.npz", out_file="dataset.wfdf")
```

### CLI Conversion

```bash
python src/wfdf.py --in-file dataset.npz --out-file dataset.wfdf --level 9
```

Supports 1D–3D NumPy arrays with standard numeric dtypes (`float32`/`64`, `int8`/`16`/`32`/`64`, `uint8`/`16`/`32`/`64`). See [src/wfdf.py](src/wfdf.py) for full parameter options (`chunk_samples`, `max_workers`, `ignore_corrupted`, and `iter_wfdf_chunks`).

---

## Citation

If you find this repository or the WFDF format useful in your research or work, please consider citing [our published paper](https://link.springer.com/article/10.1007/s44443-026-01137-z):

```bibtex
@article{aminuddin2026wfdf,
author = {Aminuddin, Mohamad Amar Irsyad Mohd and Zaaba, Zarul Fitri and Shariff, Mohd Ridzuan M},
doi = {10.1007/s44443-026-01137-z},
issn = {2213-1248},
journal = {Journal of King Saud University Computer and Information Sciences},
number = {7},
pages = {795},
title = {{Website Fingerprinting Data Format (WFDF): Harnessing Parallelisation Performance on Dataset Encoding and Decoding Operations}},
url = {https://doi.org/10.1007/s44443-026-01137-z},
volume = {38},
year = {2026}
}
```

---

## License

MIT — see [LICENSE](LICENSE).
