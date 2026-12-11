//
// ggml-atomic-dequant.h
//
// Atomic, resumable dequantization of ggml block-quantized weights into a
// shared float destination buffer.
//
// Problem this solves
// -------------------
// Dequantizing quantized rows straight into a shared float buffer while a job
// can be cancelled (or fails / the process restarts) can leave a row half
// written: the first floats carry the new generation, the tail still carries
// the old one. Readers and a later re-processing pass then mix two
// generations of the same row.
//
// Contract
// --------
//  * The quantization layout and the existing ggml type query / row read
//    interfaces (ggml_get_type_traits()->to_float, ggml_quantize_chunk, ...)
//    are used unchanged; this module only orchestrates them.
//  * Every output row is dequantized into a private staging row and published
//    to the shared destination with one contiguous commit. Cancellation and
//    failure are polled only at row boundaries, so a cancelled/failed job can
//    never leave a torn row: each destination row is either the complete old
//    generation or the complete new generation.
//  * A checkpoint records the contiguous committed prefix together with the
//    exact type/shape/generation/source fingerprint. The checkpoint is
//    published atomically (temp file + rename + fsync). Reopening a matching
//    checkpoint continues from the recorded watermark; a foreign or corrupt
//    checkpoint is rejected instead of silently mixing generations.
//  * In the default row-commit mode the only per-job extra buffer is one
//    staging row (O(row_ne) floats), so 120k x 256 rows add a few KiB.
//    An optional full-shadow mode (GGML_ADQ_FLAG_SHADOW) additionally builds
//    the whole new generation in private memory and atomically publishes a
//    pointer swap; readers then observe either the complete old or the
//    complete new target.
//
// The API is C ABI and is safe to call from C or C++. A session handles one
// dequantization job; a session is not shared concurrently between threads.
//

#ifndef GGML_ATOMIC_DEQUANT_H
#define GGML_ATOMIC_DEQUANT_H

#include "ggml.h"

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define GGML_ADQ_ABI_VERSION 1u

// Result codes. Non-negative values are informational; negative are errors.
enum ggml_adq_status {
    GGML_ADQ_OK          = 0,  // whole job completed and the final checkpoint is complete
    GGML_ADQ_CANCELLED   = 1,  // cooperative cancel at a row boundary; checkpoint is durable

    GGML_ADQ_ERR_PARAM   = -1, // null/invalid configuration
    GGML_ADQ_ERR_TYPE    = -2, // type has no dequant read interface or is a removed/unknown type
    GGML_ADQ_ERR_SHAPE   = -3, // n_rows/row_ne incompatible with the quantization block layout
    GGML_ADQ_ERR_IO      = -4, // checkpoint file could not be read/written/synced
    GGML_ADQ_ERR_CRC     = -5, // checkpoint corrupt or belonging to a different generation/source
    GGML_ADQ_ERR_FAIL    = -6, // failure callback or non-finite dequant output
    GGML_ADQ_ERR_NOMEM   = -7, // out of memory
    GGML_ADQ_ERR_STATE   = -8  // session used in an invalid state (e.g. run after close)
};

// Config flags (ggml_adq_config.flags).
enum ggml_adq_flags {
    // Reject a dequantized row containing NaN/Inf before it is published. On by
    // default in ggml_adq_config_default().
    GGML_ADQ_FLAG_VERIFY_FINITE   = 0x0001u,

    // Build the new generation in a private full-size shadow buffer and publish
    // it with an atomic pointer swap when the job completes. Requires
    // cfg.dst_ptr (and/or ggml_adq_active_ptr()). cfg.dst is not written in
    // this mode; the buffer currently pointed to by *cfg.dst_ptr is the old
    // generation and is left untouched until publication.
    GGML_ADQ_FLAG_SHADOW          = 0x0002u,

    // When resuming from an existing checkpoint, re-render rows
    // [0, committed) into cfg.dst before continuing at the watermark. Use
    // this after a real process restart when the destination memory was not
    // preserved (e.g. a freshly malloc'd buffer). The default assumes the
    // committed prefix is still present in the shared destination (same
    // process, mmap'd file, or shared buffer).
    GGML_ADQ_FLAG_REBUILD_PREFIX  = 0x0004u
};

// Return non-zero to request cancellation at the next row boundary.
typedef int  (*ggml_adq_cancel_fn)(void * user_data);

// Return non-zero to fail the job at `row` (the row is not published). The
// checkpoint at the last committed boundary remains valid and resumable.
typedef int  (*ggml_adq_fail_fn)(int64_t row, void * user_data);

// Called after a row has been committed and the in-memory watermark advanced.
// `committed` is the new number of contiguous committed rows.
typedef void (*ggml_adq_progress_fn)(int64_t committed, int64_t total, void * user_data);

typedef struct ggml_adq_config {
    // Set to sizeof(ggml_adq_config); lets the library detect ABI mismatch.
    uint32_t              struct_size;
    uint32_t              flags;         // bitwise OR of enum ggml_adq_flags

    enum ggml_type        type;        // existing ggml quantized layout of src

    const void *          src;         // n_rows contiguous quantized rows
    int64_t               n_rows;      // number of rows (must be > 0)
    int64_t               row_ne;      // floats per row; multiple of ggml_blck_size(type)

    // Shared float destination, n_rows*row_ne floats. On entry it holds the
    // complete OLD generation. In row-commit mode each row is replaced
    // atomically (whole-row commit). May be NULL only in SHADOW mode when
    // dst_ptr is provided.
    float *               dst;

    // Optional pointer to the current shared buffer pointer. In SHADOW mode
    // the library atomically stores the freshly built generation here on
    // completion; readers that dereference this pointer see a complete
    // generation. In row-commit mode, if non-NULL, *dst_ptr must equal dst.
    float **              dst_ptr;

    // Caller-chosen identity of the NEW generation (e.g. content version).
    // Stamped into the checkpoint; a resume with a different generation is
    // rejected.
    uint64_t              generation;

    // Checkpoint file path. NULL selects an in-memory checkpoint (resume via
    // a new session handle in the same process only).
    const char *          checkpoint_path;

    // Durable flush interval in rows. 0 selects the default (4096). The exact
    // watermark is always flushed on cancel/failure/completion. Smaller
    // intervals shorten crash re-work at the cost of more fsyncs.
    int64_t               checkpoint_every;

    // Non-zero (default in ggml_adq_config_default) fsync() checkpoint files
    // and the parent directory on publish. Set 0 for best throughput when
    // crash durability beyond process exit is not required.
    int                   checkpoint_sync;

    // Cooperative cancellation polled at every row boundary. The flag is
    // read with acquire semantics; a non-zero value stops the job.
    volatile int *        cancel_flag;

    ggml_adq_cancel_fn    cancel;
    void *                cancel_user;

    ggml_adq_fail_fn      fail;
    void *                fail_user;

    ggml_adq_progress_fn  progress;
    void *                progress_user;
} ggml_adq_config;

typedef struct ggml_adq_session ggml_adq_session;

// Initialize a config with safe defaults (VERIFY_FINITE on, sync on,
// checkpoint interval 4096 rows). The caller still fills type/src/shape/dst.
GGML_API void ggml_adq_config_default(ggml_adq_config * cfg);

// Validate a configuration without allocating. Returns GGML_ADQ_OK or a
// negative ggml_adq_status code.
GGML_API int ggml_adq_check_config(const ggml_adq_config * cfg);

// Open a session. If checkpoint_path names a valid checkpoint matching cfg,
// the session resumes at its committed watermark. A missing checkpoint starts
// a new generation and is published immediately. On failure returns NULL and
// sets *status (when status is non-NULL) to the error code.
GGML_API ggml_adq_session * ggml_adq_open(const ggml_adq_config * cfg, int * status);

// Run (or continue) the job until completion, cancellation or failure.
// After GGML_ADQ_CANCELLED / an error the session stays usable: call
// ggml_adq_run() again to continue (or close and ggml_adq_open() the same
// checkpoint). Returns one of enum ggml_adq_status.
GGML_API int ggml_adq_run(ggml_adq_session * s);

// Number of contiguous rows already committed (the checkpoint watermark).
GGML_API int64_t ggml_adq_committed(const ggml_adq_session * s);
GGML_API int64_t ggml_adq_total(const ggml_adq_session * s);
GGML_API uint64_t ggml_adq_generation(const ggml_adq_session * s);

// In SHADOW mode: pointer to the generation currently published by this
// session (the shadow buffer after completion, otherwise the original dst).
// In row-commit mode returns cfg.dst.
GGML_API float * ggml_adq_active_ptr(const ggml_adq_session * s);

// Peak extra bytes allocated by this session for staging/shadow/checkpoint
// buffers (does not include the caller's src/dst). The 64 MiB quality gate
// is checked against this accounting in the benchmark.
GGML_API size_t ggml_adq_extra_peak_bytes(const ggml_adq_session * s);

// Close and release the session. The checkpoint file (if any) remains on
// disk; a completed job leaves a COMPLETE checkpoint that makes a later open
// an immediate no-op success.
GGML_API void ggml_adq_close(ggml_adq_session * s);

// One-shot convenience entry: validate, open, run, close. The returned code
// is the ggml_adq_status from the run (GGML_ADQ_OK / GGML_ADQ_CANCELLED /
// error). A cancelled one-shot leaves a resumable checkpoint at cfg.path.
GGML_API int ggml_adq_dequantize_rows(const ggml_adq_config * cfg);

// Inspect a checkpoint without opening a session. Returns GGML_ADQ_OK when the
// file is a valid ggml-adq checkpoint (fields filled when pointers non-NULL),
// GGML_ADQ_ERR_CRC when corrupt/unknown, GGML_ADQ_ERR_IO when unreadable.
GGML_API int ggml_adq_checkpoint_probe(const char * path,
                                       enum ggml_type * type,
                                       int64_t * n_rows,
                                       int64_t * row_ne,
                                       uint64_t * generation,
                                       int64_t * committed,
                                       int * complete);

// Remove a checkpoint file (best effort). Returns GGML_ADQ_OK on removal or
// when the file does not exist.
GGML_API int ggml_adq_checkpoint_remove(const char * path);

// FNV-1a 64-bit digest, useful for independent target summaries. Seed
// GGML_ADQ_FNV1A64_OFFSET for a fresh digest.
#define GGML_ADQ_FNV1A64_OFFSET UINT64_C(0xcbf29ce484222325)
#define GGML_ADQ_FNV1A64_PRIME   UINT64_C(0x100000001b3)
GGML_API uint64_t ggml_adq_fnv1a64(const void * data, size_t bytes, uint64_t seed);

#ifdef __cplusplus
}
#endif

#endif // GGML_ATOMIC_DEQUANT_H
