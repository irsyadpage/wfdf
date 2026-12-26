"""
WFDF (Website Fingerprinting Dataset Format) v1 — parallel chunked zstd + SHA256 integrity.

Supports up to 8 named arrays, each independently chunked and compressed.
All arrays are stored with flexible shapes and any C numeric dtype.
Arrays below 1MB use a single zstd frame (no chunking overhead).
C extension uses mmap (zero-copy), SHA256 verify via OpenSSL EVP (hardware
accelerated with SHA-NI), then pthreads to decompress all requested chunks
in parallel. SHA256 runs in parallel with decompression for speed.
Selective loading supported — skip arrays by not including them in keys.

File format:
    Variable base header (magic, version, flags, array-specific metadata with names)
    (N_0 + N_1 + ... + N_k) × 8 bytes: chunk compressed sizes
    Compressed zstd frames for each array
    32-byte SHA256 hash (hash of everything before hash)

Provides:
    - save(): Write numpy arrays to .wfdf format (kwargs API, like np.savez)
    - load(): Read .wfdf file using parallel C decompression + SHA256 verify
    - convert_format(): Convert legacy formats (.npz, .npy, .pkl, .text) to .wfdf
    - read_wfdf_header(): Inspect .wfdf file metadata
    - iter_wfdf_chunks(): Generator for chunked verification

Usage:
    import wfdf
    wfdf.save("output.wfdf", X=X, y=y, level=6)
    data = wfdf.load("output.wfdf")
    X_loaded = data["X"]
    y_loaded = data["y"]
"""

import gc
import struct
import os
import time
import hashlib
import numpy as np
import zstandard as zstd
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    from tqdm import tqdm as _tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

import wfdf_native

WFDF_MAGIC = b'WFDF'
BASE_HEADER_SIZE = 18
NAME_SIZE = 64
ARRAY_META_SIZE = 86
CHUNK_SAMPLES = 8192
SHA256_SIZE = 32
MAX_ARRAYS = 255
SINGLE_FRAME_THRESHOLD = 1 * 1024 * 1024

DTYPE_TO_CODE = {
    np.dtype(np.float32): 0,
    np.dtype(np.float64): 1,
    np.dtype(np.int8): 2,
    np.dtype(np.uint8): 3,
    np.dtype(np.int16): 4,
    np.dtype(np.uint16): 5,
    np.dtype(np.int32): 6,
    np.dtype(np.uint32): 7,
    np.dtype(np.int64): 8,
    np.dtype(np.uint64): 9,
}

CODE_TO_DTYPE = {
    0: np.dtype(np.float32), 1: np.dtype(np.float64),
    2: np.dtype(np.int8),    3: np.dtype(np.uint8),
    4: np.dtype(np.int16),   5: np.dtype(np.uint16),
    6: np.dtype(np.int32),   7: np.dtype(np.uint32),
    8: np.dtype(np.int64),   9: np.dtype(np.uint64),
}


class _WFDFDict(dict):
    """Dict with case-insensitive key hints for failed lookups."""

    def __missing__(self, key):
        key_lower = key.lower()
        for k in self.keys():
            if k.lower() == key_lower:
                raise KeyError(f"{key!r} not found. Did you mean {k!r}?")
        raise KeyError(f"{key!r} not found. Available keys: {list(self.keys())}")


def _compress_chunk(idx, chunk_slice, cctx):
    """Compress a single chunk."""
    chunk_bytes = np.ascontiguousarray(chunk_slice).tobytes()
    compressed = cctx.compress(chunk_bytes)
    return idx, compressed, len(compressed)


def _prepare_array(data, name):
    """Prepare a named array for writing."""
    if data is None:
        return None

    if not isinstance(data, np.ndarray):
        data = np.array(data)

    if data.dtype not in DTYPE_TO_CODE:
        raise ValueError(f"Unsupported dtype {data.dtype} for {name}. Supported: {list(DTYPE_TO_CODE.keys())}")

    dtype_code = DTYPE_TO_CODE[data.dtype]
    ndim = data.ndim
    dims = list(data.shape) + [0] * (3 - ndim)
    num_samples = data.shape[0]
    uncompressed_size = data.nbytes

    return data, dtype_code, ndim, dims, num_samples, uncompressed_size


def save(out_path, level=9, chunk_samples=CHUNK_SAMPLES, max_workers=None, **kwargs):
    """
    Write numpy arrays to .wfdf format.

    Parameters:
        out_path (str): Output file path.
        level (int): Zstd compression level (1-22).
        chunk_samples (int): Samples per chunk for multi-chunk arrays.
        max_workers (int): Max parallel compression workers (default: auto-detect CPU count).
        **kwargs: Named arrays (e.g., X=X, labels=y, features=z).
    """
    if max_workers is None:
        max_workers = os.cpu_count() or 4

    if not kwargs:
        raise ValueError("At least one array must be provided as keyword arguments")

    if len(kwargs) > 8:
        import warnings
        warnings.warn(
            f"Writing {len(kwargs)} arrays. Having more than 8 arrays "
            "is untested yet; please proceed carefully and verify integrity.",
            UserWarning
        )

    if len(kwargs) > MAX_ARRAYS:
        raise ValueError(f"Maximum {MAX_ARRAYS} arrays allowed, got {len(kwargs)}")

    for name in kwargs:
        if not name:
            raise ValueError("Array names must be non-empty")
        if len(name) >= NAME_SIZE:
            raise ValueError(f"Array name '{name}' too long (max {NAME_SIZE - 1} characters)")

    prepared = {}
    for name, data in kwargs.items():
        p = _prepare_array(data, name)
        if p is not None:
            prepared[name] = p

    if not prepared:
        raise ValueError("No valid arrays provided")

    first_name = next(iter(prepared))
    first_arr = prepared[first_name]
    num_samples = first_arr[4]
    num_chunks_shared = (num_samples + chunk_samples - 1) // chunk_samples

    array_num_chunks = {}
    for name, p in prepared.items():
        uncompressed = p[5]
        if uncompressed < SINGLE_FRAME_THRESHOLD:
            array_num_chunks[name] = 1
        else:
            array_num_chunks[name] = num_chunks_shared

    num_arrays = len(prepared)
    header_total = BASE_HEADER_SIZE + num_arrays * ARRAY_META_SIZE
    header = bytearray(header_total)

    header[0:4] = WFDF_MAGIC
    struct.pack_into('<I', header, 4, 1)
    header[8] = 0xFF if num_arrays >= 8 else (1 << num_arrays) - 1
    header[9] = 0
    struct.pack_into('<I', header, 10, chunk_samples)
    header[14] = 0
    header[15] = num_arrays

    array_names = list(prepared.keys())
    for i, name in enumerate(array_names):
        p = prepared[name]
        off = BASE_HEADER_SIZE + i * ARRAY_META_SIZE

        _, dtype_code, ndim, dims, ns, _ = p
        nc = array_num_chunks[name]

        name_bytes = name.encode('utf-8')
        header[off:off + len(name_bytes)] = name_bytes

        header[off + 64] = dtype_code
        header[off + 65] = ndim
        struct.pack_into('<III', header, off + 66, dims[0], dims[1], dims[2])
        struct.pack_into('<I', header, off + 78, ns)
        struct.pack_into('<I', header, off + 82, nc)

    total_chunks = sum(array_num_chunks.values())
    chunk_table_size = total_chunks * 8
    chunk_sizes_placeholder = b'\x00' * chunk_table_size

    print("Compressing chunks...")
    all_chunk_comp_sizes = []

    with open(out_path, 'wb') as f:
        f.write(header)
        f.write(chunk_sizes_placeholder)

        for name in array_names:
            p = prepared[name]
            data, dtype_code, ndim, dims, ns, _ = p
            nc = array_num_chunks[name]
            array_chunk_sizes = [None] * nc

            if nc == 1:
                chunk_bytes = np.ascontiguousarray(data).tobytes()
                cctx = zstd.ZstdCompressor(level=level)
                compressed = cctx.compress(chunk_bytes)
                array_chunk_sizes[0] = len(compressed)
                if array_chunk_sizes[0] > int(data.nbytes * 1.1) + 1024:
                    raise RuntimeError(f"Compressed {name} size ({array_chunk_sizes[0]}) exceeds sanity limit")
                f.write(compressed)
                del chunk_bytes, compressed, cctx
                print(f"  {name}: single-frame compressed ({ns} samples, {array_chunk_sizes[0]} bytes)")
            else:
                actual_workers = min(max_workers, nc)
                results = {}
                next_write = 0

                with ThreadPoolExecutor(max_workers=actual_workers) as executor:
                    futures = {}
                    for i in range(0, ns, chunk_samples):
                        end = min(i + chunk_samples, ns)
                        chunk_idx = i // chunk_samples
                        cctx = zstd.ZstdCompressor(level=level)
                        future = executor.submit(_compress_chunk, chunk_idx, data[i:end], cctx)
                        futures[future] = chunk_idx

                    pbar = _tqdm(total=nc, desc=f"Compressing {name}") if HAS_TQDM else None
                    for future in as_completed(futures):
                        idx, compressed, size = future.result()
                        results[idx] = (compressed, size)
                        if pbar:
                            pbar.update(1)

                        while next_write in results:
                            comp, sz = results.pop(next_write)
                            f.write(comp)
                            array_chunk_sizes[next_write] = sz
                            del comp
                            next_write += 1

                    if pbar:
                        pbar.close()

                gc.collect()

            all_chunk_comp_sizes.append((name, array_chunk_sizes))

        f.seek(BASE_HEADER_SIZE + num_arrays * ARRAY_META_SIZE)
        for name, sizes in all_chunk_comp_sizes:
            nc = len(sizes)
            f.write(struct.pack('Q' * nc, *sizes))

    gc.collect()

    print("Computing SHA256...")
    sha256 = hashlib.sha256()
    with open(out_path, 'rb') as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            sha256.update(chunk)

    with open(out_path, 'ab') as f:
        f.write(sha256.digest())

    actual_size = os.path.getsize(out_path)
    expected_size = header_total + chunk_table_size + sum(sum(sz for sz in sizes) for _, sizes in all_chunk_comp_sizes) + SHA256_SIZE
    if actual_size != expected_size:
        raise RuntimeError(f"File size mismatch: wrote {actual_size}, expected {expected_size}")
    with open(out_path, 'rb') as f:
        f.seek(header_total)
        first_entry = struct.unpack('<Q', f.read(8))[0]
        if all_chunk_comp_sizes and all_chunk_comp_sizes[0][1]:
            if first_entry != all_chunk_comp_sizes[0][1][0]:
                raise RuntimeError("Chunk table verification failed: first entry mismatch")
    x_uncompressed = prepared[array_names[0]][5]
    array_info = ', '.join(f"{n}={c}c" for n, c in array_num_chunks.items())
    print(f"Written {out_path}: {num_samples} samples, {num_arrays} arrays, chunks={array_info}, flags={header[8]:#04b}")
    print(f"File size: {actual_size / (1024*1024):.2f} MB")
    print(f"Compression ratio: {x_uncompressed / actual_size:.2f}x")


def load(file_path, keys=None, ignore_corrupted=False):
    """Load .wfdf file using parallel C decompression."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"WFDF file not found: {file_path}")

    hdr = wfdf_native.read_header(file_path)

    present_keys = []
    for key in hdr:
        if key not in ('version', 'flags', 'reserved', 'chunk_samples', 'endianness', 'num_arrays'):
            present_keys.append(key)

    if keys is None:
        keys = present_keys

    result = _WFDFDict()
    arrays_dict = {}

    for key in keys:
        if key not in present_keys:
            raise KeyError(f"{key!r} not present in file. Available: {present_keys}")

        arr_hdr = hdr[key]
        dtype = np.dtype(arr_hdr['dtype'])
        dims = arr_hdr['dims']
        shape = tuple(dims)

        arr = np.empty(shape, dtype=dtype)
        result[key] = arr
        arrays_dict[key] = arr

    wfdf_native.decompress(file_path, arrays_dict, ignore_corrupted)

    for key in keys:
        arr_hdr = hdr[key]
        if arr_hdr['dims'][-1] == 1 and arr_hdr['ndim'] > 1:
            result[key] = result[key].squeeze(axis=-1)

    return result


def read_wfdf_header(file_path):
    """Inspect .wfdf file metadata using the C extension."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"WFDF file not found: {file_path}")
    return wfdf_native.read_header(file_path)


def iter_wfdf_chunks(file_path, chunk_samples=CHUNK_SAMPLES):
    """Generator that yields tuples of array chunks."""
    data = load(file_path)
    keys = list(data.keys())
    first_key = keys[0]
    num_samples = len(data[first_key])

    for i in range(0, num_samples, chunk_samples):
        end = min(i + chunk_samples, num_samples)
        yield tuple(data[key][i:end] for key in keys)



def _load_npz_data(in_file):
    """Load data from NPZ file."""
    data = np.load(in_file)
    result = {}
    for key in data.files:
        result[key] = data[key].copy()
    data.close()
    del data
    gc.collect()
    return result


def _load_npy_data(in_file):
    """Load data from NPY file (supports both pickled dict and multi-file non-pickle)."""
    if not os.path.exists(in_file):
        raise FileNotFoundError(f"NPY file not found: {in_file}")

    # 1. Check if it's a pickled dictionary using memory mapping (zero-copy)
    is_pickle_dict = False
    try:
        # Standard numeric arrays map instantly; pickled object arrays raise ValueError
        np.load(in_file, mmap_mode='r', allow_pickle=False)
    except ValueError as e:
        if "Python objects in dtype" in str(e) or "allow_pickle" in str(e):
            is_pickle_dict = True
    except Exception:
        is_pickle_dict = True

    if is_pickle_dict:
        try:
            data = np.load(in_file, allow_pickle=True)
            if data.dtype == np.object_:
                dict_data = data.item()
                if isinstance(dict_data, dict) and "X" in dict_data and "y" in dict_data:
                    return {"X": dict_data["X"].copy(), "y": dict_data["y"].copy()}
        except Exception:
            pass

    # 2. Otherwise, treat it as the new multi-file NPY format
    X = np.load(in_file, allow_pickle=False)
    y_file = in_file.replace('.npy', '.y.npy')
    if os.path.exists(y_file):
        y = np.load(y_file, allow_pickle=False)
    else:
        y = np.array([])
    return {"X": X.copy(), "y": y.copy()}


def _load_pkl_data(in_file):
    """Load data from PKL file."""
    import pickle
    with open(in_file, 'rb') as f:
        data = pickle.load(f)
    return {k: v.copy() for k, v in data.items()}


def convert_format(in_file, out_file, input_format=None):
    """
    [Utility] Convert a legacy format file to WFDF.
    
    This standalone helper is intended for manual terminal testing and administration.
    It is NOT called during automated timed benchmark runs (which call save/load directly).

    Auto-detects input format from file extension if input_format is None.
    Supported formats: npz, npy, pkl

    Parameters:
        in_file (str): Input file path.
        out_file (str): Output .wfdf file path.
        input_format (str): Optional explicit input format name (e.g. "npz").
    """
    # Define available format loaders (only standard binary formats)
    loaders = {
        'npz': _load_npz_data,
        'npy': _load_npy_data,
        'pkl': _load_pkl_data,
    }

    if input_format is not None:
        # Standardize formatting to lowercase and remove leading dot if present
        fmt = input_format.lower().lstrip('.')
    else:
        # Auto-detect extension and strip the leading dot
        ext = os.path.splitext(in_file)[1].lower()
        fmt = ext.lstrip('.')

    # Map npzc to npz loader
    if fmt == 'npzc':
        fmt = 'npz'

    if fmt not in loaders:
        raise ValueError(f"Unsupported input format '{fmt}'. Supported: {list(loaders.keys())}")

    print(f"Loading {in_file} ({fmt.upper()} format)...")
    data = loaders[fmt](in_file)

    print(f"Converting to {out_file}...")
    save(out_file, **data)

    print("Verifying round-trip...")
    loaded = load(out_file)
    for key in data:
        if key in loaded:
            # Use fast C-level array_equal instead of slow assert_array_equal (50x speedup)
            if not np.array_equal(data[key], loaded[key]):
                raise AssertionError(f"Round-trip verification failed: {key} data mismatch")
    print("Round-trip verification passed.")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='Convert a legacy dataset to .wfdf format')
    parser.add_argument('--in-file', type=str, required=True, help='Input file path (.npz, .npy, .pkl)')
    parser.add_argument('--out-file', type=str, default=None, help='Output .wfdf file path')
    parser.add_argument('--format', type=str, default=None, help='Explicit input format name (e.g. npz)')
    parser.add_argument('--level', type=int, default=9, help='Zstd compression level (1-22)')
    parser.add_argument('--chunk-size', type=int, default=CHUNK_SAMPLES, help='Samples per chunk')
    parser.add_argument('--max-workers', type=int, default=None, help='Max parallel compression workers')

    args = parser.parse_args()

    if args.out_file is None:
        args.out_file = os.path.splitext(args.in_file)[0] + '.wfdf'

    if not os.path.exists(args.in_file):
        print(f"Error: {args.in_file} does not exist")
        exit(1)

    # Load via auto-detected or explicitly specified loader
    fmt = args.format or os.path.splitext(args.in_file)[1].lower().lstrip('.')
    if fmt == 'npzc':
        fmt = 'npz'

    if fmt == 'npz':
        loaded_data = _load_npz_data(args.in_file)
    elif fmt == 'npy':
        loaded_data = _load_npy_data(args.in_file)
    elif fmt == 'pkl':
        loaded_data = _load_pkl_data(args.in_file)
    else:
        raise ValueError(f"Unsupported format '{fmt}'")

    save(args.out_file, level=args.level, chunk_samples=args.chunk_size,
         max_workers=args.max_workers, **loaded_data)
