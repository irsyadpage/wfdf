# Website Fingerprinting Data Format (WFDF)

Reference implementation for **Website Fingerprinting Data Format (WFDF): Harnessing Parallelisation Performance on Dataset Encoding and Decoding Operations** (*Journal of King Saud University Computer and Information Sciences*, Open Access: https://doi.org/10.1007/s44443-026-01137-z).

WFDF stores NumPy arrays in a binary layout with parallel chunked Zstandard compression, memory-mapped C decompression, and SHA-256 integrity verification.

## Structure

```
.
├── src/
│   ├── wfdf.py
│   └── wfdf_native.c
├── tests/
│   └── test_core.py
├── pixi.toml
├── pyproject.toml
├── setup.py
├── LICENSE
└── .gitignore
```

## Installation

### Pixi

Pixi provisions `zstd`, `OpenSSL`, and Python dependencies across Windows, Linux, and macOS (requires a C compiler such as `gcc`, `clang`, or MSVC Build Tools):

```bash
pixi install
pixi run build-extension
```

### pip

Requires a C compiler, `libzstd`, and `OpenSSL` (`libcrypto`) headers and libraries:

```bash
pip install .
```

Or install directly from GitHub:

```bash
pip install git+https://github.com/irsyadpage/wfdf.git
```

## Usage

Supports 1D-3D NumPy arrays with standard numeric dtypes (`float32`/`64`, `int8`/`16`/`32`/`64`, `uint8`/`16`/`32`/`64`). See [`src/wfdf.py`](src/wfdf.py) for options such as `chunk_samples`, `max_workers`, `ignore_corrupted`, and `iter_wfdf_chunks`.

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

## Tests

```bash
# Via Pixi
pixi run test

# Or directly with pytest
pytest tests/
```

## Citation

If you use this code in your research, please cite:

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

## License

MIT License (see [`LICENSE`](LICENSE)).
