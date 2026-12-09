/*
 * WFDF (Website Fingerprinting Dataset Format) v1 — parallel chunked zstd decompression + SHA256.
 *
 * Supports up to 8 named arrays, each independently chunked and compressed.
 * All arrays are feature arrays with flexible shapes and any C numeric dtype.
 * Arrays below 1MB use a single zstd frame (no chunking overhead).
 *
 * File format:
 *   Variable base header: magic + version + flags + array-specific metadata
 *   (N_0 + N_1 + ... + N_k) × 8 bytes: chunk compressed sizes
 *   Compressed zstd frames for each array
 *   32 bytes: SHA256 of everything before the hash
 *
 * C extension uses mmap (zero-copy), SHA256 verify via OpenSSL EVP (hardware
 * accelerated with SHA-NI), then pthreads to decompress all requested chunks
 * in parallel. SHA256 runs in parallel with decompression for speed.
 * Selective loading supported — skip arrays by passing NULL.
 *
 * Build:
 *   gcc -shared -fPIC -O3 -o wfdf_native.cpython-314-x86_64-linux-gnu.so \
 *       wfdf_native.c -I$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])") \
 *       -I$(pixi env path)/include -L$(pixi env path)/lib -lzstd -lpthread -lcrypto \
 *       -Wl,-rpath,$(pixi env path)/lib
 */

#define PY_SSIZE_T_CLEAN
#include <Python.h>       /* Python C API */
#include <zstd.h>         /* zstd compression library */
#include <string.h>       /* memcpy, memcmp */
#include <stdio.h>        /* printf (debug) */
#include <stdint.h>       /* fixed-width integer types */
#include <sys/stat.h>     /* stat / fstat */
#include <fcntl.h>        /* open flags */
#include <openssl/evp.h>  /* SHA256 via OpenSSL EVP API */

#ifdef _WIN32
#include <io.h>
#include <windows.h>

#define PROT_READ 1
#define MAP_PRIVATE 2
#define MAP_FAILED ((void*)-1)

typedef HANDLE pthread_t;

static int pthread_create(pthread_t* thread, const void* attr, void* (*start_routine)(void*), void* arg) {
    *thread = CreateThread(NULL, 0, (LPTHREAD_START_ROUTINE)start_routine, arg, 0, NULL);
    return (*thread != NULL) ? 0 : -1;
}

static int pthread_join(pthread_t thread, void** retval) {
    WaitForSingleObject(thread, INFINITE);
    CloseHandle(thread);
    return 0;
}

static void* mmap(void* addr, size_t length, int prot, int flags, int fd, size_t offset) {
    HANDLE hFile = (HANDLE)_get_osfhandle(fd);
    if (hFile == INVALID_HANDLE_VALUE) return MAP_FAILED;

    HANDLE hMapping = CreateFileMapping(hFile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (hMapping == NULL) return MAP_FAILED;

    void* view = MapViewOfFile(hMapping, FILE_MAP_READ, 0, 0, length);
    CloseHandle(hMapping);

    return view ? view : MAP_FAILED;
}

static int munmap(void* addr, size_t length) {
    return UnmapViewOfFile(addr) ? 0 : -1;
}

/* Map POSIX calls to MSVC equivalents */
#define open _open
#define close _close
#define fstat _fstat64
#define stat _stat64
#define O_RDONLY _O_RDONLY
#define O_BINARY _O_BINARY
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)

#else
/* 
 * macOS & Linux POSIX configuration.
 * Note: macOS compilation and execution are currently untested in this specific 
 * environment, but conform fully to the standard POSIX headers below.
 */
#include <pthread.h>      /* POSIX threads for parallel decompression */
#include <sys/mman.h>     /* mmap for zero-copy file access */
#include <unistd.h>       /* close() */
#define O_BINARY 0
#endif


#define WFDF_MAGIC         "WFDF"       /* 4-byte magic identifier */
#define WFDF_MAGIC_LEN     4
#define WFDF_VERSION       1            /* Format version */
#define SHA256_SIZE       32           /* SHA256 digest size in bytes */
#define MAX_ARRAYS           255          /* Maximum number of arrays */
#define MAX_CHUNKS_PER_ARRAY 256          /* Maximum chunks per array */
#define NAME_SIZE         64           /* Fixed name field size in bytes */
#define ARRAY_META_SIZE      86           /* Array-specific metadata size (64+1+1+12+4+4) */
#define BASE_HEADER_SIZE  18           /* Fixed base header size (before array-specific metadata) */

/* Array descriptor — metadata for one named array */
typedef struct {
    char     name[NAME_SIZE];          /* Array name (null-terminated) */
    uint8_t  dtype_code;               /* Dtype: 0-9 (see dtype_from_code) */
    uint8_t  ndim;                     /* Number of dimensions (1-3) */
    uint32_t dim[3];                   /* Dimension sizes */
    uint32_t num_samples;              /* Number of samples */
    uint32_t num_chunks;               /* Number of compressed chunks (1 = single frame) */
    uint64_t uncompressed_size;        /* Total uncompressed size in bytes (computed) */
    uint64_t chunk_sizes[MAX_CHUNKS_PER_ARRAY];  /* Compressed size of each chunk */
    size_t   data_offset;              /* Offset in mmap where compressed data starts */
} DataArray;

/* Full header structure — all metadata parsed from the file header.
 * Heap-allocated to support up to 255 arrays without stack overflow. */
typedef struct {
    uint32_t version;                  /* Format version (must be 1) */
    uint8_t  flags;                    /* Bitmask of present arrays */
    uint8_t  reserved;                 /* Reserved */
    uint32_t chunk_samples;            /* Samples per chunk (shared) */
    uint8_t  endianness;               /* 0=little, 1=big */
    uint8_t  num_arrays;                  /* Number of arrays (1-255) */
    DataArray* arrays;                 /* Heap-allocated array-specific metadata */
} WFDFHeader;

/* Task descriptor for parallel chunk decompression */
typedef struct {
    const unsigned char* chunk_data;       /* Pointer to compressed chunk in mmap */
    size_t chunk_compressed_size;          /* Compressed size of this chunk */
    void* output_buf;                      /* Pointer into pre-allocated numpy array */
    size_t output_size;                    /* Expected decompressed size */
    int error;                             /* Set to 1 if decompression fails */
} DecompressTask;

/* Task descriptor for parallel SHA256 verification */
typedef struct {
    const unsigned char* data;             /* Pointer to data to hash (mmap'd) */
    size_t data_len;                       /* Length of data to hash */
    const unsigned char* expected_hash;    /* Expected SHA256 from file hash value */
    int result;                            /* 0 = success, -1 = failure */
} Sha256Task;

/* Helper macros to read little-endian values from header bytes */
#define READ_U8(ptr)  ((uint8_t)(ptr)[0])
#define READ_U32(ptr) ((uint32_t)((ptr)[0]) | ((uint32_t)((ptr)[1]) << 8) | \
                       ((uint32_t)((ptr)[2]) << 16) | ((uint32_t)((ptr)[3]) << 24))
#define READ_U64(ptr) ((uint64_t)((ptr)[0]) | ((uint64_t)((ptr)[1]) << 8) | \
                       ((uint64_t)((ptr)[2]) << 16) | ((uint64_t)((ptr)[3]) << 24) | \
                       ((uint64_t)((ptr)[4]) << 32) | ((uint64_t)((ptr)[5]) << 40) | \
                       ((uint64_t)((ptr)[6]) << 48) | ((uint64_t)((ptr)[7]) << 56))

/* Get item size from dtype code. Returns 0 for invalid codes. */
static size_t itemsize_from_code(uint8_t code) {
    switch (code) {
        case 0: return 4;   /* float32 */
        case 1: return 8;   /* float64 */
        case 2: return 1;   /* int8 */
        case 3: return 1;   /* uint8 */
        case 4: return 2;   /* int16 */
        case 5: return 2;   /* uint16 */
        case 6: return 4;   /* int32 */
        case 7: return 4;   /* uint32 */
        case 8: return 8;   /* int64 */
        case 9: return 8;   /* uint64 */
        default: return 0;
    }
}

/* Convert dtype code to numpy dtype string */
static const char* dtype_from_code(uint8_t code) {
    switch (code) {
        case 0: return "<f4";   /* float32 */
        case 1: return "<f8";   /* float64 */
        case 2: return "<i1";   /* int8 */
        case 3: return "<u1";   /* uint8 */
        case 4: return "<i2";   /* int16 */
        case 5: return "<u2";   /* uint16 */
        case 6: return "<i4";   /* int32 */
        case 7: return "<u4";   /* uint32 */
        case 8: return "<i8";   /* int64 */
        case 9: return "<u8";   /* uint64 */
        default: return NULL;
    }
}

/* Compute uncompressed size from array metadata. Returns 0 on overflow. */
static uint64_t compute_uncompressed_size(const DataArray* arr) {
    size_t itemsize = itemsize_from_code(arr->dtype_code);
    if (itemsize == 0) return 0;

    uint64_t total_elements = arr->num_samples;
    for (int d = 1; d < arr->ndim; d++) {
        if (arr->dim[d] > 0 && total_elements > UINT64_MAX / arr->dim[d]) {
            return 0;  /* Overflow */
        }
        total_elements *= arr->dim[d];
    }

    if (itemsize > 0 && total_elements > UINT64_MAX / itemsize) {
        return 0;  /* Overflow */
    }

    return total_elements * itemsize;
}

/* Parse one array's 86-byte metadata from header bytes. Returns bytes consumed. */
static size_t parse_array_metadata(const unsigned char* p, DataArray* arr) {
    size_t off = 0;

    /* Copy name field (64 bytes, null-padded) */
    memcpy(arr->name, p + off, NAME_SIZE);
    arr->name[NAME_SIZE - 1] = '\0';  /* Ensure null termination */
    off += NAME_SIZE;

    arr->dtype_code = READ_U8(p + off); off += 1;
    arr->ndim = READ_U8(p + off); off += 1;
    arr->dim[0] = READ_U32(p + off); off += 4;
    arr->dim[1] = READ_U32(p + off); off += 4;
    arr->dim[2] = READ_U32(p + off); off += 4;
    arr->num_samples = READ_U32(p + off); off += 4;
    arr->num_chunks = READ_U32(p + off); off += 4;
    arr->uncompressed_size = compute_uncompressed_size(arr);

    return ARRAY_META_SIZE;  /* 64+1+1+12+4+4 = 86 bytes */
}

/* Parse the variable-size base header from mmap'd data. Returns 0 on success, -1 on failure.
 * Allocates hdr->arrays on the heap. Caller must free(hdr->arrays) when done. */
static int parse_header(const unsigned char* base_header, WFDFHeader* hdr) {
    /* Check magic bytes match "WFDF" */
    if (memcmp(base_header, WFDF_MAGIC, WFDF_MAGIC_LEN) != 0) {
        return -1;
    }

    /* Parse base header fields (18 bytes: offset 0-17) */
    hdr->version = READ_U32(base_header + 4);
    hdr->flags = READ_U8(base_header + 8);
    hdr->reserved = READ_U8(base_header + 9);
    hdr->chunk_samples = READ_U32(base_header + 10);
    hdr->endianness = READ_U8(base_header + 14);
    hdr->num_arrays = READ_U8(base_header + 15);

    /* Allocate array-specific metadata on heap */
    hdr->arrays = (DataArray*)calloc(hdr->num_arrays, sizeof(DataArray));
    if (!hdr->arrays) return -1;

    /* Parse array-specific metadata */
    for (int i = 0; i < hdr->num_arrays; i++) {
        parse_array_metadata(base_header + BASE_HEADER_SIZE + i * ARRAY_META_SIZE, &hdr->arrays[i]);
    }

    return 0;
}

/* Validate header fields for logical consistency. Returns 0 on success, -1 on failure. */
static int validate_header(const WFDFHeader* hdr, size_t file_size, char* err_buf, size_t err_buf_size) {
    /* Check version is known */
    if (hdr->version != WFDF_VERSION) { snprintf(err_buf, err_buf_size, "version != %d", WFDF_VERSION); return -1; }

    /* Must have at least one array, max 255 */
    if (hdr->num_arrays == 0 || hdr->num_arrays > MAX_ARRAYS) { snprintf(err_buf, err_buf_size, "num_arrays %d out of range", hdr->num_arrays); return -1; }

    /* Flags must match num_arrays: for >= 8 arrays flags is 0xFF, otherwise (1<<n)-1 */
    uint8_t expected_flags = (hdr->num_arrays >= 8) ? 0xFF : (uint8_t)((1 << hdr->num_arrays) - 1);
    if (hdr->flags != expected_flags) { snprintf(err_buf, err_buf_size, "flags 0x%X != expected 0x%X", hdr->flags, expected_flags); return -1; }

    /* Check chunk_samples is valid */
    if (hdr->chunk_samples == 0) { snprintf(err_buf, err_buf_size, "chunk_samples is 0"); return -1; }

    /* Validate each array */
    for (int i = 0; i < hdr->num_arrays; i++) {
        const DataArray* arr = &hdr->arrays[i];

        /* Name must be non-empty (first byte != 0) */
        if (arr->name[0] == '\0') { snprintf(err_buf, err_buf_size, "array %d name is empty", i); return -1; }

        /* Dtype code must be valid (0-9) */
        if (arr->dtype_code > 9) { snprintf(err_buf, err_buf_size, "array %d dtype_code %d invalid", i, arr->dtype_code); return -1; }

        /* Dimensions must be valid */
        if (arr->ndim == 0 || arr->ndim > 3) { snprintf(err_buf, err_buf_size, "array %d ndim %d invalid", i, arr->ndim); return -1; }
        for (int d = 0; d < arr->ndim; d++) {
            if (arr->dim[d] == 0) { snprintf(err_buf, err_buf_size, "array %d dim[%d] is 0", i, d); return -1; }
        }
        /* Unused dimensions must be zero */
        for (int d = arr->ndim; d < 3; d++) {
            if (arr->dim[d] != 0) { snprintf(err_buf, err_buf_size, "array %d dim[%d] is non-zero", i, d); return -1; }
        }

        /* num_samples and num_chunks must be positive */
        if (arr->num_samples == 0 || arr->num_chunks == 0) { snprintf(err_buf, err_buf_size, "array %d samples/chunks is 0", i); return -1; }
        if (arr->num_chunks > MAX_CHUNKS_PER_ARRAY) { snprintf(err_buf, err_buf_size, "array %d chunks > %d", i, MAX_CHUNKS_PER_ARRAY); return -1; }

        /* uncompressed_size must be non-zero (computed from dims) */
        if (arr->uncompressed_size == 0) { snprintf(err_buf, err_buf_size, "array %d uncompressed_size is 0", i); return -1; }

        /* All chunk sizes must be non-zero */
        for (uint32_t j = 0; j < arr->num_chunks; j++) {
            if (arr->chunk_sizes[j] == 0) { snprintf(err_buf, err_buf_size, "array %d chunk %d size is 0", i, j); return -1; }
        }

        /* Name uniqueness: check against all previous arrays */
        for (int k = 0; k < i; k++) {
            if (strcmp(arr->name, hdr->arrays[k].name) == 0) { snprintf(err_buf, err_buf_size, "array name %s duplicated", arr->name); return -1; }
        }
    }

    /* Calculate expected file size */
    uint32_t total_chunks = 0;
    size_t sum_compressed = 0;
    for (int i = 0; i < hdr->num_arrays; i++) {
        const DataArray* arr = &hdr->arrays[i];
        total_chunks += arr->num_chunks;
        for (uint32_t j = 0; j < arr->num_chunks; j++) {
            /* Check for overflow in sum */
            size_t new_sum = sum_compressed + arr->chunk_sizes[j];
            if (new_sum < sum_compressed) return -1;  /* Overflow */
            sum_compressed = new_sum;
        }
    }

    /* Check chunk table size doesn't overflow */
    size_t chunk_table_size;
    if (total_chunks > SIZE_MAX / 8) return -1;  /* Overflow */
    chunk_table_size = total_chunks * 8;

    /* Check total file size doesn't overflow */
    size_t header_total = BASE_HEADER_SIZE + hdr->num_arrays * ARRAY_META_SIZE;
    size_t expected_file = header_total + chunk_table_size + sum_compressed + SHA256_SIZE;
    if (expected_file < header_total) return -1;  /* Overflow */

    /* Verify file size matches */
    if (expected_file != file_size) return -1;

    /* Verify data region does not overlap with SHA256 hash */
    size_t data_start = header_total + chunk_table_size;
    size_t data_end = data_start + sum_compressed;
    if (data_end > file_size - SHA256_SIZE) return -1;

    return 0;
}

/* Read chunk sizes table from mmap data. Populates arr->chunk_sizes for each array. */
static int read_chunk_sizes(const unsigned char* table, WFDFHeader* hdr) {
    const unsigned char* p = table;

    for (int i = 0; i < hdr->num_arrays; i++) {
        DataArray* arr = &hdr->arrays[i];
        for (uint32_t j = 0; j < arr->num_chunks; j++) {
            arr->chunk_sizes[j] = READ_U64(p);
            p += 8;
        }
    }

    return 0;
}

/* Compute data offsets for each array based on chunk sizes. */
static void compute_data_offsets(WFDFHeader* hdr) {
    size_t header_total = BASE_HEADER_SIZE + hdr->num_arrays * ARRAY_META_SIZE;
    uint32_t total_chunks = 0;
    for (int i = 0; i < hdr->num_arrays; i++) {
        total_chunks += hdr->arrays[i].num_chunks;
    }

    /* Data starts after header + chunk table */
    size_t offset = header_total + total_chunks * 8;

    /* Set data_offset for each array */
    for (int i = 0; i < hdr->num_arrays; i++) {
        DataArray* arr = &hdr->arrays[i];
        arr->data_offset = offset;
        /* Advance offset by sum of this array's compressed chunk sizes */
        for (uint32_t j = 0; j < arr->num_chunks; j++) {
            offset += arr->chunk_sizes[j];
        }
    }
}

/* Verify SHA256 hash of data against expected hash. Returns 0 on match, -1 on mismatch. */
static int verify_sha256(const unsigned char* data, size_t data_len,
                         const unsigned char* expected_hash) {
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) return -1;

    if (EVP_DigestInit_ex(ctx, EVP_sha256(), NULL) != 1) {
        EVP_MD_CTX_free(ctx);
        return -1;
    }

    /* Process data in 1MB chunks to avoid large allocations */
    size_t offset = 0;
    const size_t chunk = 1024 * 1024;
    while (offset < data_len) {
        size_t to_process = data_len - offset;
        if (to_process > chunk) to_process = chunk;
        if (EVP_DigestUpdate(ctx, data + offset, to_process) != 1) {
            EVP_MD_CTX_free(ctx);
            return -1;
        }
        offset += chunk;
    }

    unsigned char computed[32];
    unsigned int len;
    if (EVP_DigestFinal_ex(ctx, computed, &len) != 1) {
        EVP_MD_CTX_free(ctx);
        return -1;
    }
    EVP_MD_CTX_free(ctx);

    return memcmp(computed, expected_hash, 32) != 0 ? -1 : 0;
}

/* Thread function: decompress a single zstd chunk into the output buffer */
static void* decompress_chunk(void* arg) {
    DecompressTask* task = (DecompressTask*)arg;

    size_t result = ZSTD_decompress(
        task->output_buf,
        task->output_size,
        task->chunk_data,
        task->chunk_compressed_size
    );

    if (ZSTD_isError(result)) {
        task->error = 1;
    }

    return NULL;
}

/* Thread function: verify SHA256 in parallel with decompression */
static void* sha256_verify_thread(void* arg) {
    Sha256Task* task = (Sha256Task*)arg;
    task->result = verify_sha256(task->data, task->data_len, task->expected_hash);
    return NULL;
}

/* Python-callable function: decompress WFDF file with SHA256 verify and parallel chunks */
static PyObject* wfdf_native_decompress(PyObject* self, PyObject* args) {
    const char* file_path;
    PyObject* arrays_dict;  /* Dict mapping name -> numpy array (or None for selective loading) */
    int ignore_corrupted = 0;  /* If non-zero, emit warning on SHA256 mismatch instead of raising */

    if (!PyArg_ParseTuple(args, "sO|p", &file_path, &arrays_dict, &ignore_corrupted)) {
        return NULL;
    }

    if (!PyDict_Check(arrays_dict)) {
        PyErr_SetString(PyExc_TypeError, "Second argument must be a dict");
        return NULL;
    }

    /* Open file for reading */
    int fd = open(file_path, O_RDONLY | O_BINARY);
    if (fd < 0) {
        PyErr_Format(PyExc_IOError, "Cannot open file: %s", file_path);
        return NULL;
    }

    /* Get file size via fstat */
    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        PyErr_Format(PyExc_IOError, "Cannot stat file: %s", file_path);
        return NULL;
    }

    size_t file_size = (size_t)st.st_size;
    if (file_size < BASE_HEADER_SIZE + SHA256_SIZE) {
        close(fd);
        PyErr_SetString(PyExc_ValueError, "File too small for header + SHA256");
        return NULL;
    }

    /* Memory-map the entire file for zero-copy access */
    unsigned char* mapped = (unsigned char*)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);

    if (mapped == MAP_FAILED) {
        PyErr_SetString(PyExc_IOError, "mmap failed");
        return NULL;
    }

    /* Parse the variable-size base header (allocates hdr.arrays on heap) */
    WFDFHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    if (parse_header(mapped, &hdr) != 0) {
        munmap(mapped, file_size);
        PyErr_SetString(PyExc_ValueError, "Invalid header or magic");
        return NULL;
    }

    /* Read chunk sizes table (located immediately after base header + array-specific metadata) */
    size_t header_total = BASE_HEADER_SIZE + hdr.num_arrays * ARRAY_META_SIZE;
    read_chunk_sizes(mapped + header_total, &hdr);

    /* Compute data offsets for each array */
    compute_data_offsets(&hdr);

    /* Validate header fields for logical consistency and file size match */
    char err_buf[256];
    if (validate_header(&hdr, file_size, err_buf, sizeof(err_buf)) != 0) {
        free(hdr.arrays);
        munmap(mapped, file_size);
        char exc_msg[512];
        snprintf(exc_msg, sizeof(exc_msg), "Invalid header: %s", err_buf);
        PyErr_SetString(PyExc_ValueError, exc_msg);
        return NULL;
    }

    /* Locate SHA256 hash at end of file */
    const unsigned char* expected_hash = mapped + file_size - SHA256_SIZE;
    size_t hash_data_len = file_size - SHA256_SIZE;

    /* Get writable buffer pointers for each requested array */
    Py_buffer bufs[MAX_ARRAYS];
    int has_buf[MAX_ARRAYS];
    memset(has_buf, 0, sizeof(has_buf));

    for (int i = 0; i < hdr.num_arrays; i++) {
        PyObject* arr = PyDict_GetItemString(arrays_dict, hdr.arrays[i].name);
        if (arr == NULL || arr == Py_None) continue;

        if (PyObject_GetBuffer(arr, &bufs[i], PyBUF_WRITABLE | PyBUF_CONTIG) < 0) {
            /* Release any previously acquired buffers */
            for (int j = 0; j < i; j++) {
                if (has_buf[j]) PyBuffer_Release(&bufs[j]);
            }
            munmap(mapped, file_size);
            return NULL;
        }
        has_buf[i] = 1;
    }

    /* Count total threaded tasks (only multi-chunk arrays need threads) */
    int total_tasks = 0;
    for (int i = 0; i < hdr.num_arrays; i++) {
        if (has_buf[i] && hdr.arrays[i].num_chunks > 1) {
            total_tasks += hdr.arrays[i].num_chunks;
        }
    }

    /* Allocate task and thread arrays (only for multi-chunk arrays) */
    DecompressTask* tasks = NULL;
    pthread_t* threads = NULL;
    if (total_tasks > 0) {
        tasks = (DecompressTask*)malloc(total_tasks * sizeof(DecompressTask));
        threads = (pthread_t*)malloc(total_tasks * sizeof(pthread_t));
    }
    int task_idx = 0;

    /* Build decompression tasks for multi-chunk arrays only */
    for (int i = 0; i < hdr.num_arrays; i++) {
        if (!has_buf[i]) continue;

        DataArray* arr = &hdr.arrays[i];

        /* Single-frame arrays (num_chunks == 1): decompress directly, no threading */
        if (arr->num_chunks == 1) {
            /* Overflow check: data_offset + chunk_size must fit in size_t */
            if (arr->chunk_sizes[0] > SIZE_MAX - arr->data_offset ||
                arr->data_offset + arr->chunk_sizes[0] > file_size - SHA256_SIZE) {
                free(tasks);
                free(threads);
                free(hdr.arrays);
                for (int k = 0; k < hdr.num_arrays; k++) {
                    if (has_buf[k]) PyBuffer_Release(&bufs[k]);
                }
                munmap(mapped, file_size);
                PyErr_SetString(PyExc_ValueError, "Chunk data exceeds file bounds");
                return NULL;
            }

            /* Bounds check: ensure output buffer doesn't exceed array size */
            if ((size_t)bufs[i].len < arr->uncompressed_size) {
                free(tasks);
                free(threads);
                free(hdr.arrays);
                for (int k = 0; k < hdr.num_arrays; k++) {
                    if (has_buf[k]) PyBuffer_Release(&bufs[k]);
                }
                munmap(mapped, file_size);
                PyErr_SetString(PyExc_ValueError, "Chunk output exceeds array bounds");
                return NULL;
            }

            /* Direct decompress — no thread needed for single frame */
            size_t result = ZSTD_decompress(
                bufs[i].buf,
                (size_t)bufs[i].len,
                mapped + arr->data_offset,
                arr->chunk_sizes[0]
            );

            if (ZSTD_isError(result)) {
                free(tasks);
                free(threads);
                free(hdr.arrays);
                for (int k = 0; k < hdr.num_arrays; k++) {
                    if (has_buf[k]) PyBuffer_Release(&bufs[k]);
                }
                munmap(mapped, file_size);
                PyErr_SetString(PyExc_ValueError, "Decompression error in single-frame array");
                return NULL;
            }

            continue;  /* Skip thread task creation for this array */
        }

        /* Multi-chunk array: build thread tasks */
        size_t itemsize = itemsize_from_code(arr->dtype_code);
        size_t chunk_offset = arr->data_offset;

        for (uint32_t j = 0; j < arr->num_chunks; j++) {
            /* Calculate actual sample count for this chunk (last chunk may be smaller) */
            size_t cs = (j < arr->num_chunks - 1) ? hdr.chunk_samples :
                        (arr->num_samples - (size_t)(arr->num_chunks - 1) * hdr.chunk_samples);

            /* Calculate output buffer size in bytes */
            size_t out_bytes = cs;
            for (int d = 1; d < arr->ndim; d++) {
                out_bytes *= arr->dim[d];
            }
            out_bytes *= itemsize;

            /* Calculate offset into array for this chunk */
            size_t out_idx = (size_t)j * hdr.chunk_samples;
            for (int d = 1; d < arr->ndim; d++) {
                out_idx *= arr->dim[d];
            }
            out_idx *= itemsize;

            /* Overflow + bounds check: ensure chunk data is within mmap range */
            if (arr->chunk_sizes[j] > SIZE_MAX - chunk_offset ||
                chunk_offset + arr->chunk_sizes[j] > file_size - SHA256_SIZE) {
                free(tasks);
                free(threads);
                free(hdr.arrays);
                for (int k = 0; k < hdr.num_arrays; k++) {
                    if (has_buf[k]) PyBuffer_Release(&bufs[k]);
                }
                munmap(mapped, file_size);
                PyErr_SetString(PyExc_ValueError, "Chunk data exceeds file bounds");
                return NULL;
            }

            /* Bounds check: ensure output buffer doesn't exceed array size */
            if (out_idx + out_bytes > (size_t)bufs[i].len) {
                free(tasks);
                free(threads);
                free(hdr.arrays);
                for (int k = 0; k <= i; k++) {
                    if (has_buf[k]) PyBuffer_Release(&bufs[k]);
                }
                munmap(mapped, file_size);
                PyErr_SetString(PyExc_ValueError, "Chunk output exceeds array bounds");
                return NULL;
            }

            /* Set up decompression task */
            tasks[task_idx].chunk_data = mapped + chunk_offset;
            tasks[task_idx].chunk_compressed_size = arr->chunk_sizes[j];
            tasks[task_idx].output_buf = (char*)bufs[i].buf + out_idx;
            tasks[task_idx].output_size = out_bytes;
            tasks[task_idx].error = 0;

            chunk_offset += arr->chunk_sizes[j];
            task_idx++;
        }
    }

    /* Release GIL — decompression and SHA256 are pure C, no Python objects needed */
    PyThreadState* _save = PyEval_SaveThread();

    /* Start SHA256 verification thread first (runs in parallel with decompression) */
    Sha256Task sha256_task;
    sha256_task.data = mapped;
    sha256_task.data_len = hash_data_len;
    sha256_task.expected_hash = expected_hash;
    sha256_task.result = -2;  /* Not started */
    pthread_t sha256_thread;
    pthread_create(&sha256_thread, NULL, sha256_verify_thread, &sha256_task);

    /* Spawn one thread per multi-chunk task */
    for (int i = 0; i < total_tasks; i++) {
        pthread_create(&threads[i], NULL, decompress_chunk, &tasks[i]);
    }

    /* Wait for all decompression threads and check for errors */
    int decompress_error = 0;
    for (int i = 0; i < total_tasks; i++) {
        pthread_join(threads[i], NULL);
        if (tasks[i].error) {
            decompress_error = 1;
        }
    }

    /* Wait for SHA256 thread */
    pthread_join(sha256_thread, NULL);
    int sha256_failed = (sha256_task.result != 0);

    /* Re-acquire GIL before touching Python objects */
    PyEval_RestoreThread(_save);

    /* Free parallel decompression resources */
    free(tasks);
    free(threads);

    /* Release numpy buffers */
    for (int i = 0; i < hdr.num_arrays; i++) {
        if (has_buf[i]) PyBuffer_Release(&bufs[i]);
    }

    /* Unmap file */
    munmap(mapped, file_size);

    /* Check SHA256 — if failed and not ignoring, raise error */
    if (sha256_failed) {
        if (ignore_corrupted) {
            /* Emit warning but continue — data may be partially corrupt */
            PyErr_WarnEx(PyExc_UserWarning,
                "SHA256 verification failed — file may be corrupted, returning data anyway",
                1);
        } else {
            free(hdr.arrays);
            PyErr_SetString(PyExc_ValueError, "SHA256 verification failed");
            return NULL;
        }
    }

    /* Check decompression errors */
    if (decompress_error) {
        free(hdr.arrays);
        PyErr_SetString(PyExc_ValueError, "Decompression error in chunk");
        return NULL;
    }

    /* Free heap-allocated arrays metadata */
    free(hdr.arrays);

    Py_RETURN_NONE;
}

/* Python-callable function: read and parse WFDF file header (returns dict) */
static PyObject* wfdf_native_read_header(PyObject* self, PyObject* args) {
    const char* file_path;

    if (!PyArg_ParseTuple(args, "s", &file_path)) {
        return NULL;
    }

    /* Open and stat the file */
    int fd = open(file_path, O_RDONLY | O_BINARY);
    if (fd < 0) {
        PyErr_Format(PyExc_IOError, "Cannot open file: %s", file_path);
        return NULL;
    }

    struct stat st;
    if (fstat(fd, &st) != 0) {
        close(fd);
        PyErr_Format(PyExc_IOError, "Cannot stat file: %s", file_path);
        return NULL;
    }

    size_t file_size = (size_t)st.st_size;
    if (file_size < BASE_HEADER_SIZE + SHA256_SIZE) {
        close(fd);
        PyErr_SetString(PyExc_ValueError, "File too small");
        return NULL;
    }

    /* Memory-map the file */
    unsigned char* mapped = (unsigned char*)mmap(NULL, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);

    if (mapped == MAP_FAILED) {
        PyErr_SetString(PyExc_IOError, "mmap failed");
        return NULL;
    }

    /* Parse header (allocates hdr.arrays on heap) */
    WFDFHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    if (parse_header(mapped, &hdr) != 0) {
        munmap(mapped, file_size);
        PyErr_SetString(PyExc_ValueError, "Invalid header or magic");
        return NULL;
    }

    /* Read chunk sizes */
    size_t header_total = BASE_HEADER_SIZE + hdr.num_arrays * ARRAY_META_SIZE;
    read_chunk_sizes(mapped + header_total, &hdr);
    compute_data_offsets(&hdr);

    /* Validate header */
    char err_buf[256];
    if (validate_header(&hdr, file_size, err_buf, sizeof(err_buf)) != 0) {
        free(hdr.arrays);
        munmap(mapped, file_size);
        char exc_msg[512];
        snprintf(exc_msg, sizeof(exc_msg), "Invalid header: %s", err_buf);
        PyErr_SetString(PyExc_ValueError, exc_msg);
        return NULL;
    }

    munmap(mapped, file_size);

    /* Build Python dict */
    PyObject* result = PyDict_New();
    if (!result) return NULL;

    PyDict_SetItemString(result, "version", PyLong_FromLong(hdr.version));
    PyDict_SetItemString(result, "flags", PyLong_FromLong(hdr.flags));
    PyDict_SetItemString(result, "reserved", PyLong_FromLong(hdr.reserved));
    PyDict_SetItemString(result, "chunk_samples", PyLong_FromLong(hdr.chunk_samples));
    PyDict_SetItemString(result, "endianness", PyLong_FromLong(hdr.endianness));
    PyDict_SetItemString(result, "num_arrays", PyLong_FromLong(hdr.num_arrays));

    for (int i = 0; i < hdr.num_arrays; i++) {
        const DataArray* arr = &hdr.arrays[i];
        PyObject* arr_dict = PyDict_New();

        const char* dtype_str = dtype_from_code(arr->dtype_code);
        PyDict_SetItemString(arr_dict, "dtype", PyUnicode_FromString(dtype_str));
        PyDict_SetItemString(arr_dict, "ndim", PyLong_FromLong(arr->ndim));
        PyDict_SetItemString(arr_dict, "num_samples", PyLong_FromLong(arr->num_samples));
        PyDict_SetItemString(arr_dict, "num_chunks", PyLong_FromLong(arr->num_chunks));
        PyDict_SetItemString(arr_dict, "uncompressed_size", PyLong_FromUnsignedLongLong(arr->uncompressed_size));
        PyDict_SetItemString(arr_dict, "data_offset", PyLong_FromSize_t(arr->data_offset));

        /* Build dims list */
        PyObject* dims = PyList_New(arr->ndim);
        for (int d = 0; d < arr->ndim; d++) {
            PyList_SetItem(dims, d, PyLong_FromLong(arr->dim[d]));
        }
        PyDict_SetItemString(arr_dict, "dims", dims);

        /* Build chunk_sizes list */
        PyObject* chunk_sizes = PyList_New(arr->num_chunks);
        for (uint32_t j = 0; j < arr->num_chunks; j++) {
            PyList_SetItem(chunk_sizes, j, PyLong_FromUnsignedLongLong(arr->chunk_sizes[j]));
        }
        PyDict_SetItemString(arr_dict, "chunk_sizes", chunk_sizes);

        PyDict_SetItemString(result, arr->name, arr_dict);
    }

    /* Free heap-allocated arrays metadata */
    free(hdr.arrays);

    return result;
}

/* Method table: exposes decompress() and read_header() to Python */
static PyMethodDef WFDFMethods[] = {
    {"decompress", wfdf_native_decompress, METH_VARARGS,
     "Decompress WFDF file with parallel chunked zstd + SHA256 verify."},
    {"read_header", wfdf_native_read_header, METH_VARARGS,
     "Read and parse WFDF file header."},
    {NULL, NULL, 0, NULL}
};

/* Module definition */
static struct PyModuleDef wfdf_native_module = {
    PyModuleDef_HEAD_INIT,
    "wfdf_native",
    "Parallel chunked WFDF decompressor with SHA256 and flexible named arrays",
    -1,
    WFDFMethods
};

/* Module initialization function */
PyMODINIT_FUNC PyInit_wfdf_native(void) {
    return PyModule_Create(&wfdf_native_module);
}
