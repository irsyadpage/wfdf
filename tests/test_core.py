import os
import pytest
import numpy as np
import wfdf

# =====================================================================
# TEST CONFIGURATION & FIXTURES
# =====================================================================

@pytest.fixture
def temp_wfdf_path(tmp_path):
    """
    Fixture providing a unique temporary path for writing test .wfdf files.
    Pytest automatically cleans up this temporary directory after the run.
    """
    return os.path.join(tmp_path, "test_dataset.wfdf")


# =====================================================================
# 1. CORE FUNCTIONAL ROUND-TRIP TESTS (CORRECTNESS)
# =====================================================================

def test_roundtrip_basic(temp_wfdf_path):
    """
    Verifies the fundamental save-and-load flow for typical feature/label arrays.
    Asserts that values, shapes, and types are preserved perfectly.
    """
    # Generate mock 2D feature matrices and 1D label vectors
    X = np.random.rand(100, 10).astype(np.float32)
    y = np.arange(100).astype(np.int32)
    
    # Save arrays to a temporary file
    wfdf.save(temp_wfdf_path, X=X, y=y)
    
    # Read the data back in
    loaded = wfdf.load(temp_wfdf_path)
    
    # Verify that the restored arrays are identical to original data
    assert np.array_equal(X, loaded['X'])
    assert np.array_equal(y, loaded['y'])
    assert loaded['X'].dtype == np.float32
    assert loaded['y'].dtype == np.int32


def test_roundtrip_all_numeric_dtypes(temp_wfdf_path):
    """
    Validates that supported C numeric dtypes round-trip correctly.
    Tests float32/64 and signed/unsigned integers up to 8 arrays.
    """
    # Dictionary of 8 supported numeric types and small mock 2D arrays (shape 3x2)
    test_arrays = {
        "f32": np.array([[1.5, 2.5], [3.5, 4.5], [5.5, 6.5]], dtype=np.float32),
        "f64": np.array([[1.11, 2.22], [3.33, 4.44], [5.55, 6.66]], dtype=np.float64),
        "i8":  np.array([[-5, 0], [5, 10], [-10, 20]], dtype=np.int8),
        "u8":  np.array([[0, 10], [255, 100], [50, 60]], dtype=np.uint8),
        "i16": np.array([[-300, 0], [300, 400], [-500, 600]], dtype=np.int16),
        "u16": np.array([[0, 500], [65000, 1000], [2000, 3000]], dtype=np.uint16),
        "i32": np.array([[-200000, 0], [200000, 300000], [-400000, 500000]], dtype=np.int32),
        "u32": np.array([[0, 400000], [4000000000, 100000], [200000, 300000]], dtype=np.uint32),
    }
    
    # Save the dictionary of arrays to wfdf
    wfdf.save(temp_wfdf_path, **test_arrays)
    
    # Load and assert value + dtype equality
    loaded = wfdf.load(temp_wfdf_path)
    for key, original in test_arrays.items():
        assert np.array_equal(original, loaded[key])
        assert original.dtype == loaded[key].dtype


def test_roundtrip_dimensions(temp_wfdf_path):
    """
    Validates formatting of multi-dimensional shapes (1D, 2D, and 3D).
    WFDF supports flexible dimensions up to rank 3.
    """
    arr_1d = np.arange(10, dtype=np.int32)
    arr_2d = np.ones((10, 5), dtype=np.float32)
    arr_3d = np.zeros((10, 3, 2), dtype=np.float64)
    
    wfdf.save(temp_wfdf_path, a1=arr_1d, a2=arr_2d, a3=arr_3d)
    loaded = wfdf.load(temp_wfdf_path)
    
    assert np.array_equal(arr_1d, loaded['a1'])
    assert np.array_equal(arr_2d, loaded['a2'])
    assert np.array_equal(arr_3d, loaded['a3'])


# =====================================================================
# 2. CHUNKING & THRESHOLD PATH VALIDATION
# =====================================================================

def test_single_frame_vs_multi_chunk(temp_wfdf_path):
    """
    Validates single-frame (< 1MB) and multi-chunk (>= 1MB) code branch options.
    Verifies header chunk count maps as expected.
    """
    # 1. Under 1MB: 100 samples of float32 -> single frame (1 chunk)
    small = np.random.rand(100, 2).astype(np.float32)
    wfdf.save(temp_wfdf_path, small=small)
    
    hdr_small = wfdf.read_wfdf_header(temp_wfdf_path)
    assert hdr_small['small']['num_chunks'] == 1
    
    # 2. 100MB Multi-chunk validation: 25,000,000 float32s -> exactly 100,000,000 bytes (100MB)
    large = np.ones((25000000, 1), dtype=np.float32)
    wfdf.save(temp_wfdf_path, large=large, chunk_samples=1000000)
    
    hdr_large = wfdf.read_wfdf_header(temp_wfdf_path)
    assert hdr_large['large']['num_chunks'] == 25  # 25,000,000 / 1,000,000 = 25 chunks


# =====================================================================
# 3. ADVANCED FORMAT & SELECTIVE LOADING FEATURES
# =====================================================================

def test_selective_loading(temp_wfdf_path):
    """
    Validates high-performance selective loading.
    Only requested arrays are loaded; unrequested arrays are completely bypassed.
    """
    X = np.random.rand(50, 5).astype(np.float32)
    y = np.arange(50).astype(np.int32)
    z = np.ones(50).astype(np.uint8)
    
    wfdf.save(temp_wfdf_path, X=X, y=y, z=z)
    
    # Request ONLY array 'y'
    loaded = wfdf.load(temp_wfdf_path, keys=['y'])
    
    # Check that requested key is loaded, and unrequested ones are skipped
    assert 'y' in loaded
    assert 'X' not in loaded
    assert 'z' not in loaded
    assert np.array_equal(y, loaded['y'])


# =====================================================================
# 4. DATA INTEGRITY & CORRUPTION CHECKS (SHA256)
# =====================================================================

def test_sha256_cryptographic_integrity(temp_wfdf_path):
    """
    Validates that modifying any portion of the file (corrupting data) 
    fails load operations and raises ValueError due to SHA256 mismatch.
    """
    X = np.random.rand(10, 10).astype(np.float32)
    wfdf.save(temp_wfdf_path, X=X)
    
    # Read raw binary file content into memory
    with open(temp_wfdf_path, 'rb') as f:
        data = bytearray(f.read())
        
    # Corrupt one byte inside the file body (index 50 falls inside headers/table)
    data[50] ^= 0xFF
    
    # Overwrite the temporary file with corrupted content
    with open(temp_wfdf_path, 'wb') as f:
        f.write(data)
        
    # Attempting to load corrupted data must trigger a SHA256 integrity exception
    with pytest.raises(ValueError, match="SHA256 verification failed"):
        wfdf.load(temp_wfdf_path)


# =====================================================================
# 5. CONSTRAINTS & ROBUST ERROR HANDLING
# =====================================================================

def test_save_invalid_dtypes_fails(temp_wfdf_path):
    """
    Ensures that unsupported Python formats (like object arrays, strings, or complex numbers) 
    are immediately caught and fail with ValueError during serialization.
    """
    # Object/String array is unsupported in C numeric layout
    invalid_arr = np.array(["unsupported", "format"], dtype=object)
    
    with pytest.raises(ValueError, match="Unsupported dtype"):
        wfdf.save(temp_wfdf_path, bad_data=invalid_arr)


def test_load_non_existent_file_fails():
    """
    Verifies that trying to load a missing file raises FileNotFoundError.
    """
    with pytest.raises(FileNotFoundError, match="WFDF file not found"):
        wfdf.load("non_existent_file_path_12345.wfdf")

