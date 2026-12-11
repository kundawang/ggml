//
// ggml-atomic-dequant.c
//
// Atomic, resumable row dequantization over the existing ggml quant layouts.
// See include/ggml-atomic-dequant.h for the contract and semantics.
//

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "ggml-atomic-dequant.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <malloc.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <errno.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/types.h>
#else
#include <errno.h>
#endif

// ---------------------------------------------------------------------------
// small portable helpers
// ---------------------------------------------------------------------------

static void * adq_aligned_malloc(size_t alignment, size_t size) {
    size_t rounded = (size + alignment - 1u) & ~(alignment - 1u);
    if (rounded == 0) {
        rounded = alignment;
    }
#if defined(_WIN32)
    return _aligned_malloc(rounded, alignment);
#else
    // aligned_alloc requires size to be an integral multiple of alignment.
    return aligned_alloc(alignment, rounded);
#endif
}

static void adq_aligned_free(void * p) {
#if defined(_WIN32)
    _aligned_free(p);
#else
    free(p);
#endif
}

static uint64_t adq_fnv1a64(const void * data, size_t bytes, uint64_t seed) {
    const unsigned char * p = (const unsigned char *) data;
    uint64_t h = seed;
    for (size_t i = 0; i < bytes; i++) {
        h ^= (uint64_t) p[i];
        h *= GGML_ADQ_FNV1A64_PRIME;
    }
    return h;
}

uint64_t ggml_adq_fnv1a64(const void * data, size_t bytes, uint64_t seed) {
    if (data == NULL && bytes != 0) {
        return seed;
    }
    return adq_fnv1a64(data, bytes, seed);
}

// CRC-32/ISO-HDLC (same polynomial used by zip/png), used only to guard the
// small fixed-size checkpoint header against torn/corrupt writes.
static uint32_t adq_crc32(const unsigned char * p, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= p[i];
        for (int b = 0; b < 8; b++) {
            if (crc & 1u) {
                crc = (crc >> 1) ^ 0xEDB88320u;
            } else {
                crc >>= 1;
            }
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static void adq_put_u32(unsigned char * p, uint32_t v) {
    p[0] = (unsigned char) (v & 0xFFu);
    p[1] = (unsigned char) ((v >> 8) & 0xFFu);
    p[2] = (unsigned char) ((v >> 16) & 0xFFu);
    p[3] = (unsigned char) ((v >> 24) & 0xFFu);
}

static void adq_put_u64(unsigned char * p, uint64_t v) {
    for (int i = 0; i < 8; i++) {
        p[i] = (unsigned char) ((v >> (8 * i)) & 0xFFu);
    }
}

static uint32_t adq_get_u32(const unsigned char * p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 8) |
           ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
}

static uint64_t adq_get_u64(const unsigned char * p) {
    uint64_t v = 0;
    for (int i = 0; i < 8; i++) {
        v |= (uint64_t) p[i] << (8 * i);
    }
    return v;
}

static int adq_cancel_requested(const ggml_adq_config * cfg) {
    if (cfg->cancel_flag != NULL) {
#if defined(__GNUC__) || defined(__clang__)
        if (__atomic_load_n(cfg->cancel_flag, __ATOMIC_ACQUIRE) != 0) {
            return 1;
        }
#else
        if (*(volatile const int *) cfg->cancel_flag != 0) {
            return 1;
        }
#endif
    }
    if (cfg->cancel != NULL && cfg->cancel(cfg->cancel_user)) {
        return 1;
    }
    return 0;
}

// ---------------------------------------------------------------------------
// checkpoint wire format (fixed 96 bytes, little endian)
// ---------------------------------------------------------------------------

#define ADQ_CKPT_MAGIC       "GGADQCKP"
#define ADQ_CKPT_MAGIC_LEN   8
#define ADQ_CKPT_VERSION     1u
#define ADQ_CKPT_HEADER_SIZE 96u
#define ADQ_CKPT_CRC_OFFSET  80u

enum adq_ckpt_state {
    ADQ_CKPT_RUNNING   = 0,
    ADQ_CKPT_COMPLETE  = 1
};

typedef struct adq_ckpt_record {
    uint32_t type;
    uint32_t flags;
    int64_t  n_rows;
    int64_t  row_ne;
    uint64_t generation;
    int64_t  committed;
    uint32_t state;
    uint64_t src_bytes;
    uint64_t src_fingerprint;
} adq_ckpt_record;

static void adq_ckpt_encode(unsigned char buf[ADQ_CKPT_HEADER_SIZE], const adq_ckpt_record * r) {
    memset(buf, 0, ADQ_CKPT_HEADER_SIZE);
    memcpy(buf, ADQ_CKPT_MAGIC, ADQ_CKPT_MAGIC_LEN);
    adq_put_u32(buf + 8,  ADQ_CKPT_VERSION);
    adq_put_u32(buf + 12, ADQ_CKPT_HEADER_SIZE);
    adq_put_u32(buf + 16, r->type);
    adq_put_u32(buf + 20, r->flags);
    adq_put_u64(buf + 24, (uint64_t) r->n_rows);
    adq_put_u64(buf + 32, (uint64_t) r->row_ne);
    adq_put_u64(buf + 40, r->generation);
    adq_put_u64(buf + 48, (uint64_t) r->committed);
    adq_put_u32(buf + 56, r->state);
    adq_put_u32(buf + 60, 0); // reserved
    adq_put_u64(buf + 64, r->src_bytes);
    adq_put_u64(buf + 72, r->src_fingerprint);
    // CRC covers everything before the crc field.
    adq_put_u32(buf + ADQ_CKPT_CRC_OFFSET, adq_crc32(buf, ADQ_CKPT_CRC_OFFSET));
}

// Returns GGML_ADQ_OK / GGML_ADQ_ERR_CRC / GGML_ADQ_ERR_IO.
// *exists is set to 0 when the path does not exist.
static int adq_ckpt_read(const char * path, adq_ckpt_record * r, int * exists) {
    *exists = 0;
    FILE * f = fopen(path, "rb");
    if (f == NULL) {
        if (errno == ENOENT) {
            return GGML_ADQ_OK;
        }
        return GGML_ADQ_ERR_IO;
    }
    *exists = 1;

    unsigned char buf[ADQ_CKPT_HEADER_SIZE];
    size_t rd = fread(buf, 1, ADQ_CKPT_HEADER_SIZE, f);
    int ferr = ferror(f);
    fclose(f);
    if (rd != ADQ_CKPT_HEADER_SIZE || ferr) {
        return GGML_ADQ_ERR_CRC;
    }
    if (memcmp(buf, ADQ_CKPT_MAGIC, ADQ_CKPT_MAGIC_LEN) != 0 ||
        adq_get_u32(buf + 8) != ADQ_CKPT_VERSION ||
        adq_get_u32(buf + 12) != ADQ_CKPT_HEADER_SIZE) {
        return GGML_ADQ_ERR_CRC;
    }
    uint32_t crc_stored = adq_get_u32(buf + ADQ_CKPT_CRC_OFFSET);
    uint32_t crc_calc   = adq_crc32(buf, ADQ_CKPT_CRC_OFFSET);
    if (crc_stored != crc_calc) {
        return GGML_ADQ_ERR_CRC;
    }

    r->type             = adq_get_u32(buf + 16);
    r->flags            = adq_get_u32(buf + 20);
    r->n_rows           = (int64_t) adq_get_u64(buf + 24);
    r->row_ne           = (int64_t) adq_get_u64(buf + 32);
    r->generation       = adq_get_u64(buf + 40);
    r->committed        = (int64_t) adq_get_u64(buf + 48);
    r->state            = adq_get_u32(buf + 56);
    r->src_bytes        = adq_get_u64(buf + 64);
    r->src_fingerprint  = adq_get_u64(buf + 72);

    if (r->n_rows <= 0 || r->row_ne <= 0 || r->committed < 0 || r->committed > r->n_rows) {
        return GGML_ADQ_ERR_CRC;
    }
    return GGML_ADQ_OK;
}

static void adq_fsync_dir(const char * path) {
#if defined(__linux__)
    char dir[4096];
    const char * slash = strrchr(path, '/');
    if (slash == NULL) {
        snprintf(dir, sizeof(dir), ".");
    } else if (slash == path) {
        snprintf(dir, sizeof(dir), "/");
    } else {
        size_t len = (size_t) (slash - path);
        if (len >= sizeof(dir)) {
            len = sizeof(dir) - 1;
        }
        memcpy(dir, path, len);
        dir[len] = '\0';
    }
    int dfd = open(dir, O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        fsync(dfd);
        close(dfd);
    }
#else
    (void) path;
#endif
}

// Atomically publish a checkpoint: write <path>.tmp, fsync, rename over path,
// fsync the containing directory. A crash at any instant leaves the previous
// valid checkpoint or the new one - never a half-written record.
static int adq_ckpt_write(const char * path, const adq_ckpt_record * r, int do_sync) {
    char tmp[4200];
    int n = snprintf(tmp, sizeof(tmp), "%s.tmp", path);
    if (n < 0 || (size_t) n >= sizeof(tmp)) {
        return GGML_ADQ_ERR_PARAM;
    }

    unsigned char buf[ADQ_CKPT_HEADER_SIZE];
    adq_ckpt_encode(buf, r);

    FILE * f = fopen(tmp, "wb");
    if (f == NULL) {
        return GGML_ADQ_ERR_IO;
    }
    size_t wr = fwrite(buf, 1, ADQ_CKPT_HEADER_SIZE, f);
    if (wr != ADQ_CKPT_HEADER_SIZE || ferror(f)) {
        fclose(f);
        remove(tmp);
        return GGML_ADQ_ERR_IO;
    }
    if (do_sync) {
        fflush(f);
#if defined(__unix__) || defined(__APPLE__)
        fsync(fileno(f));
#endif
    }
    if (fclose(f) != 0) {
        remove(tmp);
        return GGML_ADQ_ERR_IO;
    }
    if (rename(tmp, path) != 0) {
        remove(tmp);
        return GGML_ADQ_ERR_IO;
    }
    if (do_sync) {
        adq_fsync_dir(path);
    }
    return GGML_ADQ_OK;
}

// ---------------------------------------------------------------------------
// session
// ---------------------------------------------------------------------------

struct ggml_adq_session {
    ggml_adq_config cfg;          // owned copy (checkpoint_path strdup'd)
    char * ckpt_path_owned;

    const struct ggml_type_traits * traits;
    int64_t total;
    size_t  row_f32_bytes;        // row_ne * sizeof(float)
    size_t  row_q_bytes;          // ggml_row_size(type, row_ne)

    float * stage;                // private staging row (one row)
    float * shadow;               // private full new-generation buffer (SHADOW mode)
    float * target;               // buffer rows are committed into: shadow or cfg.dst

    int64_t committed;
    int     published;            // shadow pointer swap done
    int     ckpt_complete;

    uint64_t src_fingerprint;
    size_t   extra_peak;
    int      closed;
};

void ggml_adq_config_default(ggml_adq_config * cfg) {
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->struct_size      = (uint32_t) sizeof(ggml_adq_config);
    cfg->flags            = GGML_ADQ_FLAG_VERIFY_FINITE;
    cfg->type             = GGML_TYPE_F32;
    cfg->checkpoint_every = 4096;
    cfg->checkpoint_sync  = 1;
}

int ggml_adq_check_config(const ggml_adq_config * cfg) {
    if (cfg == NULL || cfg->struct_size < (uint32_t) sizeof(ggml_adq_config)) {
        return GGML_ADQ_ERR_PARAM;
    }
    if (cfg->type < 0 || cfg->type >= GGML_TYPE_COUNT) {
        return GGML_ADQ_ERR_TYPE;
    }
    const struct ggml_type_traits * tr = ggml_get_type_traits(cfg->type);
    if (tr == NULL || tr->to_float == NULL || tr->blck_size <= 0 || tr->type_size == 0) {
        return GGML_ADQ_ERR_TYPE;
    }
    if (cfg->src == NULL || cfg->n_rows <= 0 || cfg->row_ne <= 0) {
        return GGML_ADQ_ERR_PARAM;
    }
    if (cfg->row_ne % tr->blck_size != 0) {
        return GGML_ADQ_ERR_SHAPE;
    }
    const int shadow = (cfg->flags & GGML_ADQ_FLAG_SHADOW) != 0;
    if (shadow) {
        if (cfg->dst_ptr == NULL) {
            return GGML_ADQ_ERR_PARAM;
        }
    } else if (cfg->dst == NULL) {
        return GGML_ADQ_ERR_PARAM;
    }
    if (cfg->checkpoint_every < 0) {
        return GGML_ADQ_ERR_PARAM;
    }
    return GGML_ADQ_OK;
}

static int adq_render_row(ggml_adq_session * s, int64_t row, float * dst_row) {
    const unsigned char * qrow = (const unsigned char *) s->cfg.src + (size_t) row * s->row_q_bytes;

    // Dequantize into the private staging row first. A kernel failure or a
    // non-finite result never reaches the shared destination.
    s->traits->to_float(qrow, s->stage, s->cfg.row_ne);

    if (s->cfg.flags & GGML_ADQ_FLAG_VERIFY_FINITE) {
        for (int64_t i = 0; i < s->cfg.row_ne; i++) {
            if (!isfinite(s->stage[i])) {
                return GGML_ADQ_ERR_FAIL;
            }
        }
    }

    // Whole-row publish: one contiguous copy of the complete row.
    memcpy(dst_row, s->stage, s->row_f32_bytes);
    return GGML_ADQ_OK;
}

static int adq_flush_checkpoint(ggml_adq_session * s, uint32_t state) {
    if (s->cfg.checkpoint_path == NULL) {
        return GGML_ADQ_OK;
    }
    adq_ckpt_record r;
    memset(&r, 0, sizeof(r));
    r.type             = (uint32_t) s->cfg.type;
    r.flags            = s->cfg.flags;
    r.n_rows           = s->total;
    r.row_ne           = s->cfg.row_ne;
    r.generation       = s->cfg.generation;
    r.committed        = s->committed;
    r.state            = state;
    r.src_bytes        = (uint64_t) (s->total * s->row_q_bytes);
    r.src_fingerprint  = s->src_fingerprint;
    return adq_ckpt_write(s->cfg.checkpoint_path, &r, s->cfg.checkpoint_sync != 0);
}

ggml_adq_session * ggml_adq_open(const ggml_adq_config * cfg, int * status) {
    int rc = ggml_adq_check_config(cfg);
    if (rc != GGML_ADQ_OK) {
        if (status != NULL) {
            *status = rc;
        }
        return NULL;
    }

    ggml_adq_session * s = (ggml_adq_session *) calloc(1, sizeof(*s));
    if (s == NULL) {
        if (status != NULL) {
            *status = GGML_ADQ_ERR_NOMEM;
        }
        return NULL;
    }
    s->cfg = *cfg;
    s->traits = ggml_get_type_traits(cfg->type);
    s->total = cfg->n_rows;
    s->row_f32_bytes = (size_t) cfg->row_ne * sizeof(float);
    s->row_q_bytes  = ggml_row_size(cfg->type, cfg->row_ne);
    s->committed = 0;
    s->extra_peak = sizeof(*s);

    if (cfg->checkpoint_path != NULL) {
        size_t plen = strlen(cfg->checkpoint_path) + 1;
        s->ckpt_path_owned = (char *) malloc(plen);
        if (s->ckpt_path_owned == NULL) {
            free(s);
            if (status != NULL) {
                *status = GGML_ADQ_ERR_NOMEM;
            }
            return NULL;
        }
        memcpy(s->ckpt_path_owned, cfg->checkpoint_path, plen);
        s->cfg.checkpoint_path = s->ckpt_path_owned;
        // Bind the checkpoint to the exact source bytes of this generation.
        s->src_fingerprint = adq_fnv1a64(cfg->src, (size_t) cfg->n_rows * s->row_q_bytes,
                                         GGML_ADQ_FNV1A64_OFFSET);
        s->extra_peak += plen;
    }

    // Private staging row: the only per-row scratch in row-commit mode.
    s->stage = (float *) adq_aligned_malloc(64, s->row_f32_bytes);
    if (s->stage == NULL) {
        ggml_adq_close(s);
        if (status != NULL) {
            *status = GGML_ADQ_ERR_NOMEM;
        }
        return NULL;
    }
    s->extra_peak += (s->row_f32_bytes + 63u) & ~(size_t) 63u;

    const int shadow_mode = (cfg->flags & GGML_ADQ_FLAG_SHADOW) != 0;
    if (shadow_mode) {
        size_t shadow_bytes = (size_t) cfg->n_rows * s->row_f32_bytes;
        s->shadow = (float *) adq_aligned_malloc(64, shadow_bytes);
        if (s->shadow == NULL) {
            ggml_adq_close(s);
            if (status != NULL) {
                *status = GGML_ADQ_ERR_NOMEM;
            }
            return NULL;
        }
        s->target = s->shadow;
        s->extra_peak += (shadow_bytes + 63u) & ~(size_t) 63u;
        // A shadow is session-private memory: it always starts empty, so a
        // shadow job starts at row 0 even if a checkpoint file exists. The
        // checkpoint still records progress for cooperative resume within
        // this session (ggml_adq_run called again after CANCELLED).
        s->committed = 0;
    } else {
        s->target = cfg->dst;
        if (cfg->dst_ptr != NULL && *cfg->dst_ptr != cfg->dst) {
            // The pointer indirection, if used in row mode, must name dst.
            ggml_adq_close(s);
            if (status != NULL) {
                *status = GGML_ADQ_ERR_PARAM;
            }
            return NULL;
        }
    }

    // Resume from a durable checkpoint (row-commit mode only).
    if (!shadow_mode && s->ckpt_path_owned != NULL) {
        adq_ckpt_record rec;
        int exists = 0;
        rc = adq_ckpt_read(s->ckpt_path_owned, &rec, &exists);
        if (rc != GGML_ADQ_OK) {
            ggml_adq_close(s);
            if (status != NULL) {
                *status = rc; // CRC / IO: refuse rather than mix generations
            }
            return NULL;
        }
        if (exists) {
            uint64_t src_bytes = (uint64_t) cfg->n_rows * (uint64_t) s->row_q_bytes;
            if (rec.type != (uint32_t) cfg->type ||
                rec.n_rows != cfg->n_rows ||
                rec.row_ne != cfg->row_ne ||
                rec.generation != cfg->generation ||
                rec.src_bytes != src_bytes ||
                rec.src_fingerprint != s->src_fingerprint) {
                ggml_adq_close(s);
                if (status != NULL) {
                    *status = GGML_ADQ_ERR_CRC;
                }
                return NULL;
            }
            s->committed = rec.committed;
            s->ckpt_complete = (rec.state == ADQ_CKPT_COMPLETE && rec.committed == s->total);

            // Fresh destination after a real restart: reconstruct the
            // committed prefix before continuing at the watermark.
            if ((cfg->flags & GGML_ADQ_FLAG_REBUILD_PREFIX) && s->committed > 0 && !s->ckpt_complete) {
                for (int64_t r = 0; r < s->committed; r++) {
                    rc = adq_render_row(s, r, s->target + (size_t) r * cfg->row_ne);
                    if (rc != GGML_ADQ_OK) {
                        ggml_adq_close(s);
                        if (status != NULL) {
                            *status = rc;
                        }
                        return NULL;
                    }
                }
            }
        } else {
            // First run for this checkpoint: publish the initial record so a
            // failure before the first row still leaves a valid checkpoint.
            rc = adq_flush_checkpoint(s, ADQ_CKPT_RUNNING);
            if (rc != GGML_ADQ_OK) {
                ggml_adq_close(s);
                if (status != NULL) {
                    *status = rc;
                }
                return NULL;
            }
        }
    }

    if (status != NULL) {
        *status = GGML_ADQ_OK;
    }
    return s;
}

int ggml_adq_run(ggml_adq_session * s) {
    if (s == NULL || s->closed) {
        return GGML_ADQ_ERR_STATE;
    }
    if (s->committed >= s->total) {
        // Already complete (e.g. opened a COMPLETE checkpoint): idempotent.
        if ((s->cfg.flags & GGML_ADQ_FLAG_SHADOW) && s->shadow != NULL && s->cfg.dst_ptr != NULL && !s->published) {
#if defined(__GNUC__) || defined(__clang__)
            __atomic_store_n(s->cfg.dst_ptr, s->shadow, __ATOMIC_RELEASE);
#else
            *s->cfg.dst_ptr = s->shadow;
#endif
            s->published = 1;
        }
        return GGML_ADQ_OK;
    }

    const int64_t every = s->cfg.checkpoint_every > 0 ? s->cfg.checkpoint_every : 4096;

    for (int64_t r = s->committed; r < s->total; r++) {
        // Cancellation is honored only at a row boundary: the row currently
        // being processed lives entirely in the private staging buffer.
        if (adq_cancel_requested(&s->cfg)) {
            int rc = adq_flush_checkpoint(s, ADQ_CKPT_RUNNING);
            return rc == GGML_ADQ_OK ? GGML_ADQ_CANCELLED : rc;
        }
        if (s->cfg.fail != NULL && s->cfg.fail(r, s->cfg.fail_user)) {
            int rc = adq_flush_checkpoint(s, ADQ_CKPT_RUNNING);
            return rc == GGML_ADQ_OK ? GGML_ADQ_ERR_FAIL : rc;
        }

        float * row_dst = s->target + (size_t) r * s->cfg.row_ne;
        int rc = adq_render_row(s, r, row_dst);
        if (rc != GGML_ADQ_OK) {
            // Do not publish the bad row; watermark stays at r.
            int crc_rc = adq_flush_checkpoint(s, ADQ_CKPT_RUNNING);
            return crc_rc == GGML_ADQ_OK ? rc : crc_rc;
        }

        s->committed = r + 1;

        if (s->cfg.progress != NULL) {
            s->cfg.progress(s->committed, s->total, s->cfg.progress_user);
        }

        if (s->ckpt_path_owned != NULL && (s->committed % every == 0)) {
            rc = adq_flush_checkpoint(s, ADQ_CKPT_RUNNING);
            if (rc != GGML_ADQ_OK) {
                return rc;
            }
        }
    }

    // Whole generation rendered: durable completion marker.
    int rc = adq_flush_checkpoint(s, ADQ_CKPT_COMPLETE);
    if (rc != GGML_ADQ_OK) {
        return rc;
    }
    s->ckpt_complete = 1;

    // Atomic generation publication for shadow mode. Readers dereferencing
    // dst_ptr either see the complete old buffer or the complete new one.
    if ((s->cfg.flags & GGML_ADQ_FLAG_SHADOW) && s->cfg.dst_ptr != NULL) {
#if defined(__GNUC__) || defined(__clang__)
        __atomic_store_n(s->cfg.dst_ptr, s->shadow, __ATOMIC_RELEASE);
#else
        *s->cfg.dst_ptr = s->shadow;
#endif
        s->published = 1;
    }
    return GGML_ADQ_OK;
}

int64_t ggml_adq_committed(const ggml_adq_session * s) {
    return s == NULL ? -1 : s->committed;
}

int64_t ggml_adq_total(const ggml_adq_session * s) {
    return s == NULL ? -1 : s->total;
}

uint64_t ggml_adq_generation(const ggml_adq_session * s) {
    return s == NULL ? 0 : s->cfg.generation;
}

float * ggml_adq_active_ptr(const ggml_adq_session * s) {
    if (s == NULL) {
        return NULL;
    }
    if ((s->cfg.flags & GGML_ADQ_FLAG_SHADOW) && s->published) {
        return s->shadow;
    }
    if (s->cfg.dst_ptr != NULL) {
        return *s->cfg.dst_ptr;
    }
    return s->cfg.dst;
}

size_t ggml_adq_extra_peak_bytes(const ggml_adq_session * s) {
    return s == NULL ? 0 : s->extra_peak;
}

void ggml_adq_close(ggml_adq_session * s) {
    if (s == NULL) {
        return;
    }
    s->closed = 1;
    adq_aligned_free(s->stage);
    adq_aligned_free(s->shadow);
    free(s->ckpt_path_owned);
    free(s);
}

int ggml_adq_dequantize_rows(const ggml_adq_config * cfg) {
    int status = GGML_ADQ_ERR_STATE;
    ggml_adq_session * s = ggml_adq_open(cfg, &status);
    if (s == NULL) {
        return status;
    }
    int rc = ggml_adq_run(s);
    ggml_adq_close(s);
    return rc;
}

int ggml_adq_checkpoint_probe(const char * path,
                              enum ggml_type * type,
                              int64_t * n_rows,
                              int64_t * row_ne,
                              uint64_t * generation,
                              int64_t * committed,
                              int * complete) {
    if (path == NULL) {
        return GGML_ADQ_ERR_PARAM;
    }
    adq_ckpt_record rec;
    int exists = 0;
    int rc = adq_ckpt_read(path, &rec, &exists);
    if (rc != GGML_ADQ_OK) {
        return rc;
    }
    if (!exists) {
        return GGML_ADQ_ERR_IO;
    }
    if (type != NULL)       { *type = (enum ggml_type) rec.type; }
    if (n_rows != NULL)     { *n_rows = rec.n_rows; }
    if (row_ne != NULL)     { *row_ne = rec.row_ne; }
    if (generation != NULL) { *generation = rec.generation; }
    if (committed != NULL)  { *committed = rec.committed; }
    if (complete != NULL)   { *complete = (rec.state == ADQ_CKPT_COMPLETE && rec.committed == rec.n_rows); }
    return GGML_ADQ_OK;
}

int ggml_adq_checkpoint_remove(const char * path) {
    if (path == NULL) {
        return GGML_ADQ_ERR_PARAM;
    }
    if (remove(path) == 0) {
        return GGML_ADQ_OK;
    }
    if (errno == ENOENT) {
        return GGML_ADQ_OK;
    }
    return GGML_ADQ_ERR_IO;
}
