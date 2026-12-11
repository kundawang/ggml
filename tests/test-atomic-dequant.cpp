//
// test-atomic-dequant.cpp
//
// Gate suite for the atomic, resumable dequantization layer
// (include/ggml-atomic-dequant.h + src/ggml-atomic-dequant.c).
//
// The runner is self-contained (no gtest dependency), matching the style of
// tests/test-quantize-fns.cpp. It covers:
//   gate 1  functional correctness against (a) ggml's existing per-type read
//           interface, bit-for-bit across every supported type and row
//           boundary, and (b) independent scalar decoders written from the
//           block layouts for q4_0/q8_0/q4_K/f16/bf16 plus target summaries
//   gate 2  120k x 256 high-density Q4_K rows: 3-run median <= 500 ms and
//           library extra peak footprint <= 64 MiB (plus Q4_0/Q8_0 reports)
//   gate 3  cancel / failure / corrupt-or-foreign checkpoint / in-process
//           resume / real cross-process restart via mmap'd shared destination
//           and durable checkpoint / whole-generation shadow pointer swap
//   gate 4  existing ggml type query, quantize_chunk single-batch entry and
//           traits read interface keep their layout and behavior
//
// Extra modes used by the cross-process restart test (the binary re-execs
// itself through /proc/self/exe):
//   test-atomic-dequant --adq-child-gen  <dir> <type> <nrows> <row_ne>
//   test-atomic-dequant --adq-child-run  <dir> first|resume <stop_after>
//

#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "ggml-atomic-dequant.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cerrno>
#include <fstream>
#include <string>
#include <vector>
#include <stdexcept>
#include <functional>
#include <algorithm>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <unistd.h>
#include <sys/wait.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <ftw.h>
#endif

// ---------------------------------------------------------------------------
// minimal test framework
// ---------------------------------------------------------------------------

struct TestFailure : std::runtime_error {
    TestFailure(const char * file, int line, const std::string & expr)
        : std::runtime_error(std::string(file) + ":" + std::to_string(line) + " CHECK failed: " + expr) {}
};

static int g_checks = 0;
#define CHECK(cond) do { ++g_checks; if (!(cond)) { throw TestFailure(__FILE__, __LINE__, #cond); } } while (0)
#define CHECK_MSG(cond, msg) do { ++g_checks; if (!(cond)) { throw TestFailure(__FILE__, __LINE__, std::string(#cond) + " (" + (msg) + ")"); } } while (0)
#define CHECK_EQ(a, b) do { \
    ++g_checks; \
    auto _adq_va = (a); auto _adq_vb = (b); \
    if (!(_adq_va == _adq_vb)) { \
        throw TestFailure(__FILE__, __LINE__, std::string(#a " == " #b " [") + \
            std::to_string((long long) _adq_va) + " vs " + std::to_string((long long) _adq_vb) + "]"); \
    } \
} while (0)

struct NamedTest { const char * name; std::function<void()> fn; };
static std::vector<NamedTest> & adq_tests() { static std::vector<NamedTest> t; return t; }
struct AdqRegistrar { AdqRegistrar(const char * n, std::function<void()> f) { adq_tests().push_back({n, std::move(f)}); } };
#define ADQ_TEST(name) \
    static void name##_impl(); \
    static AdqRegistrar registrar_##name(#name, name##_impl); \
    static void name##_impl()

// ---------------------------------------------------------------------------
// independent reference decoders (written from the block layout spec, not
// calling ggml's dequant kernels)
// ---------------------------------------------------------------------------

static float ref_half_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign; // +/- zero
        } else {
            // subnormal fp16 -> normalized fp32
            int e = -1;
            uint32_t m = mant;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | ((uint32_t) (127 - 15 + e) << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13); // inf / nan
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

static uint16_t le_u16(const uint8_t * p) {
    return (uint16_t) p[0] | ((uint16_t) p[1] << 8);
}

// Q4_0: block = fp16 d; 16 bytes nibbles. Low nibble of qs[j] -> element j
// (first half), high nibble -> element j+16 (second half). y = d*(q-8).
static void ref_dequant_q4_0(const uint8_t * q, float * y, int64_t n) {
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t * blk = q + b * 18;
        const float d = ref_half_to_f32(le_u16(blk));
        const uint8_t * qs = blk + 2;
        for (int j = 0; j < 16; j++) {
            y[b * 32 + j]      = d * (float) ((qs[j] & 0x0F) - 8);
            y[b * 32 + j + 16] = d * (float) ((qs[j] >> 4) - 8);
        }
    }
}

// Q8_0: block = fp16 d; 32 signed int8 quants. y = d*q.
static void ref_dequant_q8_0(const uint8_t * q, float * y, int64_t n) {
    const int64_t nb = n / 32;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t * blk = q + b * 34;
        const float d = ref_half_to_f32(le_u16(blk));
        const int8_t * qs = (const int8_t *) (blk + 2);
        for (int j = 0; j < 32; j++) {
            y[b * 32 + j] = d * (float) qs[j];
        }
    }
}

// Independent re-implementation of the Q4_K scale/mins unpack.
static void ref_get_scale_min_k4(int j, const uint8_t * q, uint8_t * d, uint8_t * m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (uint8_t) ((q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t) ((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Q4_K super-block: fp16 d, dmin (4 bytes); 12 scale bytes; 128 nibble bytes.
// 4 groups of 64 elements; each group uses two 6-bit (sc,m) pairs and consumes
// 32 packed bytes (low nibbles = first 32 outputs, high nibbles = next 32).
static void ref_dequant_q4_k(const uint8_t * q, float * y, int64_t n) {
    const int64_t nb = n / 256;
    for (int64_t b = 0; b < nb; b++) {
        const uint8_t * blk = q + b * 144;
        const float d   = ref_half_to_f32(le_u16(blk + 0));
        const float min = ref_half_to_f32(le_u16(blk + 2));
        const uint8_t * scales = blk + 4;
        const uint8_t * qs = blk + 16;
        int is = 0;
        float * out = y + b * 256;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc0, m0, sc1, m1;
            ref_get_scale_min_k4(is + 0, scales, &sc0, &m0);
            ref_get_scale_min_k4(is + 1, scales, &sc1, &m1);
            const float d1 = d * (float) sc0;
            const float m1v = min * (float) m0;
            const float d2 = d * (float) sc1;
            const float m2v = min * (float) m1;
            for (int l = 0; l < 32; l++) {
                out[j + l]      = d1 * (float) (qs[l] & 0x0F) - m1v;
                out[j + l + 32] = d2 * (float) (qs[l] >> 4) - m2v;
            }
            qs += 32;
            is += 2;
        }
    }
}

static void ref_dequant_f16(const uint8_t * q, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        y[i] = ref_half_to_f32(le_u16(q + i * 2));
    }
}

static void ref_dequant_bf16(const uint8_t * q, float * y, int64_t n) {
    for (int64_t i = 0; i < n; i++) {
        uint32_t f = (uint32_t) le_u16(q + i * 2) << 16;
        std::memcpy(&y[i], &f, sizeof(float));
    }
}

// Returns false for types without an independent decoder in this test.
static bool ref_dequant_independent(ggml_type type, const uint8_t * q, float * y, int64_t n) {
    switch (type) {
        case GGML_TYPE_Q4_0:  ref_dequant_q4_0(q, y, n); return true;
        case GGML_TYPE_Q8_0:  ref_dequant_q8_0(q, y, n); return true;
        case GGML_TYPE_Q4_K:  ref_dequant_q4_k(q, y, n); return true;
        case GGML_TYPE_F16:   ref_dequant_f16(q, y, n); return true;
        case GGML_TYPE_BF16:  ref_dequant_bf16(q, y, n); return true;
        default:              return false;
    }
}

// ---------------------------------------------------------------------------
// fixtures and helpers
// ---------------------------------------------------------------------------

static float old_generation_value(int64_t row) {
    // Exact integer in float for the row counts used here; unmistakably far
    // from the dequantized new values (order ~1).
    return 100000.0f + (float) (row & 0x000FFFFF);
}

struct Fixture {
    ggml_type type;
    int64_t nrows = 0;
    int64_t row_ne = 0;
    size_t row_q_bytes = 0;
    std::vector<float> srcf;
    std::vector<uint8_t> q;
    std::vector<float> canon; // ggml traits read interface, per-row

    Fixture(ggml_type t, int64_t n, int64_t ne) : type(t), nrows(n), row_ne(ne) {
        const struct ggml_type_traits * tr = ggml_get_type_traits(t);
        row_q_bytes = ggml_row_size(t, ne);
        const int64_t total = n * ne;
        srcf.resize((size_t) total);
        // Deterministic, row-distinguishable high-density pattern.
        for (int64_t r = 0; r < n; r++) {
            for (int64_t i = 0; i < ne; i++) {
                int64_t idx = r * ne + i;
                srcf[idx] = 0.45f * std::sin(0.09f * (float) i + 0.31f * (float) r)
                          + 0.12f * std::cos(0.021f * (float) i + 0.07f * (float) r)
                          + 0.02f * std::sin(1.7f * (float) r + 0.003f * (float) i);
            }
        }
        q.assign((size_t) n * row_q_bytes, 0xCC);
        std::vector<float> imatrix;
        const float * im = nullptr;
        if (ggml_quantize_requires_imatrix(t)) {
            imatrix.assign((size_t) ne, 1.0f);
            im = imatrix.data();
        }
        size_t got = ggml_quantize_chunk(t, srcf.data(), q.data(), 0, n, ne, im);
        CHECK_MSG(got == q.size(), "quantize_chunk returned unexpected byte count");
        canon.assign((size_t) total, 0.0f);
        for (int64_t r = 0; r < n; r++) {
            tr->to_float(q.data() + (size_t) r * row_q_bytes,
                         canon.data() + (size_t) r * ne, ne);
        }
    }
};

static double max_abs_diff(const float * a, const float * b, int64_t n) {
    double m = 0.0;
    for (int64_t i = 0; i < n; i++) {
        double d = std::fabs((double) a[i] - (double) b[i]);
        if (d > m) m = d;
    }
    return m;
}

static double sum_double(const float * p, int64_t n) {
    double s = 0.0;
    for (int64_t i = 0; i < n; i++) s += (double) p[i];
    return s;
}

// Row generation classification after a cancelled/partial run.
// bit0 set => row exactly matches the NEW canonical row; bit1 set => row is
// exactly the OLD sentinel row. A torn row yields neither (0).
static int row_generation_class(const float * dst_row, const float * new_row, int64_t ne, float old_val) {
    bool is_new = true, is_old = true;
    for (int64_t i = 0; i < ne; i++) {
        if (dst_row[i] != new_row[i]) is_new = false;
        if (dst_row[i] != old_val)   is_old = false;
        if (!is_new && !is_old) break;
    }
    return (is_new ? 1 : 0) | (is_old ? 2 : 0);
}

struct CancelCtl {
    volatile int flag = 0;
    int stop_after = 0;
};

static void progress_set_cancel(int64_t committed, int64_t total, void * ud) {
    (void) total;
    CancelCtl * c = (CancelCtl *) ud;
    if (committed >= c->stop_after) c->flag = 1;
}

struct CancelCount {
    int calls = 0;
    int stop_after = 0;
};

static int cancel_count_fn(void * ud) {
    CancelCount * c = (CancelCount *) ud;
    return ++c->calls > c->stop_after ? 1 : 0;
}

struct FailAt {
    int64_t row = -1;
    int calls = 0;
};

static int fail_at_fn(int64_t row, void * ud) {
    FailAt * f = (FailAt *) ud;
    (void) row;
    return f->calls++ == f->row ? 1 : 0;
}

struct ProgressCount {
    int calls = 0;
    int64_t last_committed = 0;
};

static void progress_count_fn(int64_t committed, int64_t total, void * ud) {
    (void) total;
    ProgressCount * p = (ProgressCount *) ud;
    p->calls++;
    p->last_committed = committed;
}

struct TempDir {
    std::string path;
    explicit TempDir(const std::string & prefix = "/tmp/adq-test-") {
        std::string tmpl = prefix + "XXXXXX";
        char * d = mkdtemp(&tmpl[0]);
        if (d == nullptr) {
            throw std::runtime_error("mkdtemp failed: " + std::string(std::strerror(errno)));
        }
        path = d;
    }
    std::string p(const std::string & name) const { return path + "/" + name; }
    ~TempDir() {
#if defined(__linux__) || defined(__APPLE__)
        nftw(path.c_str(), [](const char * fpath, const struct stat *, int, struct FTW *) {
            return std::remove(fpath);
        }, 64, FTW_DEPTH | FTW_PHYS);
#else
        remove(path.c_str());
#endif
    }
};

static void write_file(const std::string & path, const void * data, size_t bytes) {
    std::FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write " + path + ": " + std::strerror(errno));
    if (bytes && std::fwrite(data, 1, bytes, f) != bytes) {
        std::fclose(f);
        throw std::runtime_error("short write " + path);
    }
    if (std::fclose(f) != 0) throw std::runtime_error("close failed " + path);
}

static std::vector<uint8_t> read_file(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::streamsize sz = f.tellg();
    f.seekg(0);
    std::vector<uint8_t> buf((size_t) sz);
    if (sz > 0 && !f.read((char *) buf.data(), sz)) throw std::runtime_error("short read " + path);
    return buf;
}

static double now_seconds() {
    timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double) ts.tv_sec + (double) ts.tv_nsec * 1e-9;
}

// ---------------------------------------------------------------------------
// gate 4: compatibility with the existing ggml surfaces
// ---------------------------------------------------------------------------

ADQ_TEST(TestAtomicDequant_Compatibility_ExistingInterfaces) {
    // Type query names are unchanged.
    struct NameExpect { ggml_type t; const char * name; };
    const NameExpect expected_names[] = {
        {GGML_TYPE_F32, "f32"}, {GGML_TYPE_F16, "f16"}, {GGML_TYPE_BF16, "bf16"},
        {GGML_TYPE_Q4_0, "q4_0"}, {GGML_TYPE_Q4_1, "q4_1"}, {GGML_TYPE_Q5_0, "q5_0"},
        {GGML_TYPE_Q5_1, "q5_1"}, {GGML_TYPE_Q8_0, "q8_0"}, {GGML_TYPE_Q2_K, "q2_K"},
        {GGML_TYPE_Q3_K, "q3_K"}, {GGML_TYPE_Q4_K, "q4_K"}, {GGML_TYPE_Q5_K, "q5_K"},
        {GGML_TYPE_Q6_K, "q6_K"}, {GGML_TYPE_Q8_K, "q8_K"}, {GGML_TYPE_IQ4_NL, "iq4_nl"},
    };
    for (const auto & e : expected_names) {
        const char * nm = ggml_type_name(e.t);
        CHECK_MSG(nm != nullptr && std::strcmp(nm, e.name) == 0,
                  std::string("type name mismatch for ") + e.name + " got " + (nm ? nm : "<null>"));
        const struct ggml_type_traits * tr = ggml_get_type_traits(e.t);
        CHECK(tr != nullptr);
        CHECK(ggml_blck_size(e.t) == tr->blck_size);
        CHECK(ggml_type_size(e.t) == tr->type_size);
        int64_t ne = (tr->blck_size <= 256 ? 256 : tr->blck_size);
        CHECK(ne % tr->blck_size == 0);
        CHECK(ggml_row_size(e.t, ne) == (size_t) (ne / tr->blck_size) * tr->type_size);
    }

    // The existing single-batch entry still quantizes batch offsets and the
    // new layer consumes the same layout via the existing read interface.
    const ggml_type t = GGML_TYPE_Q4_0;
    const int64_t nrows = 9, ne = 128, half = 4;
    const size_t row_bytes = ggml_row_size(t, ne);
    std::vector<float> src((size_t) nrows * ne);
    for (size_t i = 0; i < src.size(); i++) src[i] = 0.3f * std::sin((float) i * 0.07f);
    std::vector<uint8_t> q((size_t) nrows * row_bytes, 0);
    // Two calls through the same single-batch entry: the first covers rows
    // [0, half), the second starts at element `half*ne` (== half rows) and
    // the entry itself places the output at start_row*row_size.
    size_t r1 = ggml_quantize_chunk(t, src.data(), q.data(), 0, half, ne, nullptr);
    size_t r2 = ggml_quantize_chunk(t, src.data(), q.data(),
                                     (int64_t) half * ne, nrows - half, ne, nullptr);
    CHECK_EQ((int64_t) r1, half * (int64_t) row_bytes);
    CHECK_EQ((int64_t) r2, (nrows - half) * (int64_t) row_bytes);

    std::vector<float> dst((size_t) nrows * ne, 0.0f);
    ggml_adq_config cfg;
    ggml_adq_config_default(&cfg);
    cfg.type = t; cfg.src = q.data(); cfg.n_rows = nrows; cfg.row_ne = ne; cfg.dst = dst.data();
    CHECK_EQ(ggml_adq_check_config(&cfg), GGML_ADQ_OK);
    CHECK_EQ(ggml_adq_dequantize_rows(&cfg), GGML_ADQ_OK);

    std::vector<float> ref((size_t) nrows * ne);
    const struct ggml_type_traits * tr = ggml_get_type_traits(t);
    for (int64_t r = 0; r < nrows; r++) {
        tr->to_float(q.data() + (size_t) r * row_bytes, ref.data() + (size_t) r * ne, ne);
    }
    CHECK(std::memcmp(dst.data(), ref.data(), ref.size() * sizeof(float)) == 0);

    // Config validation rejects bad shapes / modes.
    ggml_adq_config bad = cfg;
    bad.row_ne = 127; // not a multiple of Q4_0 block 32
    CHECK_EQ(ggml_adq_check_config(&bad), GGML_ADQ_ERR_SHAPE);
    bad = cfg; bad.type = (ggml_type) GGML_TYPE_COUNT;
    CHECK_EQ(ggml_adq_check_config(&bad), GGML_ADQ_ERR_TYPE);
    bad = cfg; bad.dst = nullptr;
    CHECK_EQ(ggml_adq_check_config(&bad), GGML_ADQ_ERR_PARAM);
    bad = cfg; bad.flags |= GGML_ADQ_FLAG_SHADOW; bad.dst_ptr = nullptr;
    CHECK_EQ(ggml_adq_check_config(&bad), GGML_ADQ_ERR_PARAM);
    CHECK_EQ(ggml_adq_check_config(nullptr), GGML_ADQ_ERR_PARAM);
}

// ---------------------------------------------------------------------------
// gate 1: every float / row boundary / quant type vs references
// ---------------------------------------------------------------------------

ADQ_TEST(TestAtomicDequant_Functional_AllTypesBitwiseVsReadInterface) {
    int tested = 0;
    for (int tt = 0; tt < GGML_TYPE_COUNT; tt++) {
        ggml_type t = (ggml_type) tt;
        const struct ggml_type_traits * tr = ggml_get_type_traits(t);
        if (tr == nullptr || tr->to_float == nullptr || tr->blck_size <= 0 || tr->type_size == 0) {
            continue; // removed / integer-only / no dequant read interface
        }
        int64_t ne = (tr->blck_size <= 256 ? 256 : tr->blck_size);
        if (ne % tr->blck_size != 0) ne = tr->blck_size;
        const int64_t nrows = 7; // odd row count exposes stride/off-by-one bugs
        Fixture fx(t, nrows, ne);

        std::vector<float> dst((size_t) nrows * ne, -12345.0f);
        ggml_adq_config cfg;
        ggml_adq_config_default(&cfg);
        cfg.type = t;
        cfg.src = fx.q.data();
        cfg.n_rows = nrows;
        cfg.row_ne = ne;
        cfg.dst = dst.data();
        int status = -999;
        ggml_adq_session * s = ggml_adq_open(&cfg, &status);
        CHECK_MSG(s != nullptr, std::string("open failed for type ") + tr->type_name + " status=" + std::to_string(status));
        CHECK_EQ(ggml_adq_run(s), GGML_ADQ_OK);
        ggml_adq_close(s);

        // The orchestration must be bit-for-bit identical to calling the
        // existing per-row read interface itself.
        bool bitwise = std::memcmp(dst.data(), fx.canon.data(),
                                   fx.canon.size() * sizeof(float)) == 0;
        CHECK_MSG(bitwise, std::string("bitwise mismatch vs traits->to_float for type ") + tr->type_name);
        tested++;
    }
    std::printf("    swept %d supported ggml types\n", tested);
    CHECK(tested >= 12); // the core quant family must all be covered
}

ADQ_TEST(TestAtomicDequant_Functional_IndependentReferenceAndSummary) {
    struct Case { ggml_type t; int64_t nrows; int64_t ne; double tol; };
    const Case cases[] = {
        {GGML_TYPE_Q4_0, 37, 128, 1e-5},
        {GGML_TYPE_Q8_0, 19, 256, 1e-5},
        {GGML_TYPE_Q4_K, 11, 256, 1e-4},
        {GGML_TYPE_F16,  5, 128, 1e-6},
        {GGML_TYPE_BF16, 5, 128, 1e-3}, // bf16 rounding ~ 2^-8 relative
    };
    for (const auto & c : cases) {
        Fixture fx(c.t, c.nrows, c.ne);
        std::vector<float> dst((size_t) c.nrows * c.ne, 0.0f);
        ggml_adq_config cfg;
        ggml_adq_config_default(&cfg);
        cfg.type = c.t; cfg.src = fx.q.data(); cfg.n_rows = c.nrows; cfg.row_ne = c.ne;
        cfg.dst = dst.data();
        CHECK_EQ(ggml_adq_dequantize_rows(&cfg), GGML_ADQ_OK);

        std::vector<float> indep((size_t) c.nrows * c.ne, 0.0f);
        bool has_ref = ref_dequant_independent(c.t, fx.q.data(), indep.data(), c.nrows * c.ne);
        CHECK(has_ref);
        double maxerr = max_abs_diff(dst.data(), indep.data(), c.nrows * c.ne);
        std::printf("    %-6s n=%lld ne=%lld max_abs_err_vs_independent=%.3e\n",
                    ggml_type_name(c.t), (long long) c.nrows, (long long) c.ne, maxerr);
        CHECK_MSG(maxerr <= c.tol, std::string("independent decoder mismatch for ") + ggml_type_name(c.t) +
                                   " maxerr=" + std::to_string(maxerr));

        // Target summary: independent double-precision sum and FNV digest.
        double s_dst = sum_double(dst.data(), c.nrows * c.ne);
        double s_ref = sum_double(indep.data(), c.nrows * c.ne);
        double denom = std::max(1.0, std::fabs(s_ref));
        CHECK_MSG(std::fabs(s_dst - s_ref) / denom < 1e-9, "summary sum mismatch");
        uint64_t h_dst = ggml_adq_fnv1a64(dst.data(), dst.size() * sizeof(float), GGML_ADQ_FNV1A64_OFFSET);
        uint64_t h_ref = ggml_adq_fnv1a64(indep.data(), indep.size() * sizeof(float), GGML_ADQ_FNV1A64_OFFSET);
        std::printf("    %-6s sum=%.6f fnv=%016llx/%016llx\n", ggml_type_name(c.t), s_dst,
                    (unsigned long long) h_dst, (unsigned long long) h_ref);
        // The independent decoders implement the same IEEE decode and op
        // order, so the simple layouts must reproduce every bit.
        if (c.t == GGML_TYPE_Q4_0 || c.t == GGML_TYPE_Q8_0 || c.t == GGML_TYPE_F16) {
            CHECK_EQ(h_dst, h_ref);
        }
    }
}

// ---------------------------------------------------------------------------
// gate 3: cancellation leaves only complete generations per row
// ---------------------------------------------------------------------------

ADQ_TEST(TestAtomicDequant_Lifecycle_CancelLeavesNoTornRow) {
    TempDir td;
    const ggml_type t = GGML_TYPE_Q4_K;
    const int64_t nrows = 20003, ne = 256, cancel_at = 7777;
    Fixture fx(t, nrows, ne);
    const int64_t total = nrows * ne;
    std::vector<float> dst((size_t) total);
    for (int64_t r = 0; r < nrows; r++) {
        float v = old_generation_value(r);
        for (int64_t i = 0; i < ne; i++) dst[(size_t) r * ne + i] = v;
    }

    std::string ckpt = td.p("ckpt.bin");
    CancelCtl ctl; ctl.stop_after = (int) cancel_at;
    ggml_adq_config cfg;
    ggml_adq_config_default(&cfg);
    cfg.type = t; cfg.src = fx.q.data(); cfg.n_rows = nrows; cfg.row_ne = ne;
    cfg.dst = dst.data(); cfg.generation = 1001;
    cfg.checkpoint_path = ckpt.c_str(); cfg.checkpoint_every = 512;
    cfg.cancel_flag = &ctl.flag;
    cfg.progress = progress_set_cancel; cfg.progress_user = &ctl;

    int status = 0;
    ggml_adq_session * s = ggml_adq_open(&cfg, &status);
    CHECK_MSG(s != nullptr, "open failed " + std::to_string(status));
    int rc = ggml_adq_run(s);
    CHECK_EQ(rc, GGML_ADQ_CANCELLED);
    CHECK_EQ(ggml_adq_committed(s), cancel_at);
    ggml_adq_close(s);

    enum ggml_type pt; int64_t pn, pne, pc; uint64_t pg; int complete;
    CHECK_EQ(ggml_adq_checkpoint_probe(ckpt.c_str(), &pt, &pn, &pne, &pg, &pc, &complete), GGML_ADQ_OK);
    CHECK_EQ((int) pt, (int) t); CHECK_EQ(pn, nrows); CHECK_EQ(pne, ne);
    CHECK_EQ(pg, 1001ULL); CHECK_EQ(pc, cancel_at); CHECK_EQ(complete, 0);

    // Every destination row must be exactly one generation: complete new or
    // complete old. In particular the cancellation boundary row is intact.
    int new_rows = 0, old_rows = 0, torn = 0;
    for (int64_t r = 0; r < nrows; r++) {
        const float * drow = dst.data() + (size_t) r * ne;
        const float * nrow = fx.canon.data() + (size_t) r * ne;
        int cls = row_generation_class(drow, nrow, ne, old_generation_value(r));
        if (cls == 1) new_rows++;
        else if (cls == 2) old_rows++;
        else torn++;
    }
    CHECK_MSG(torn == 0, std::to_string(torn) + " torn/mixed-generation rows after cancel");
    CHECK_EQ(new_rows, cancel_at);
    CHECK_EQ(old_rows, nrows - cancel_at);

    // The cancel callback (function pointer) path also stops at a boundary.
    {
        const int64_t n2 = 5000, ne2 = 128, stop = 333;
        Fixture fx2(GGML_TYPE_Q4_0, n2, ne2);
        std::vector<float> dst2((size_t) n2 * ne2);
        for (int64_t r = 0; r < n2; r++) {
            float v = old_generation_value(r);
            for (int64_t i = 0; i < ne2; i++) dst2[(size_t) r * ne2 + i] = v;
        }
        CancelCount cc; cc.stop_after = (int) stop;
        ggml_adq_config c2;
        ggml_adq_config_default(&c2);
        c2.type = GGML_TYPE_Q4_0; c2.src = fx2.q.data(); c2.n_rows = n2; c2.row_ne = ne2;
        c2.dst = dst2.data(); c2.checkpoint_path = nullptr;
        c2.cancel = cancel_count_fn; c2.cancel_user = &cc;
        CHECK_EQ(ggml_adq_dequantize_rows(&c2), GGML_ADQ_CANCELLED);
        // The callback is invoked once per row before the row; stopping after
        // `stop` calls means exactly `stop` rows were committed.
        CHECK_EQ(cc.calls, stop + 1);
        for (int64_t r = 0; r < n2; r++) {
            int cls = row_generation_class(dst2.data() + (size_t) r * ne2,
                                           fx2.canon.data() + (size_t) r * ne2, ne2,
                                           old_generation_value(r));
            if (r < stop) CHECK_EQ(cls, 1); // complete new row
            else CHECK_EQ(cls, 2);          // complete old sentinel row
        }
    }
}

// ---------------------------------------------------------------------------
// gate 3 flagship: cancel -> new session from checkpoint -> complete,
// plus fresh-buffer rebuild and idempotent completion
// ---------------------------------------------------------------------------

ADQ_TEST(TestAtomicDequant_ResumeFromCheckpoint) {
    TempDir td;
    const ggml_type t = GGML_TYPE_Q4_K;
    const int64_t nrows = 10007, ne = 256, cancel_at = 1234;
    Fixture fx(t, nrows, ne);
    const int64_t total = nrows * ne;
    std::vector<float> dst((size_t) total);
    for (int64_t r = 0; r < nrows; r++) {
        float v = old_generation_value(r);
        for (int64_t i = 0; i < ne; i++) dst[(size_t) r * ne + i] = v;
    }
    std::string ckpt = td.p("resume.ckpt");

    // Phase 1: run and cancel at a non-block-aligned watermark.
    {
        CancelCtl ctl; ctl.stop_after = (int) cancel_at;
        ggml_adq_config cfg;
        ggml_adq_config_default(&cfg);
        cfg.type = t; cfg.src = fx.q.data(); cfg.n_rows = nrows; cfg.row_ne = ne;
        cfg.dst = dst.data(); cfg.generation = 77;
        cfg.checkpoint_path = ckpt.c_str(); cfg.checkpoint_every = 512;
        cfg.cancel_flag = &ctl.flag;
        cfg.progress = progress_set_cancel; cfg.progress_user = &ctl;
        int st = 0;
        ggml_adq_session * s = ggml_adq_open(&cfg, &st);
        CHECK_MSG(s != nullptr, "phase1 open " + std::to_string(st));
        CHECK_EQ(ggml_adq_run(s), GGML_ADQ_CANCELLED);
        CHECK_EQ(ggml_adq_committed(s), cancel_at);
        ggml_adq_close(s);
    }

    // Phase 2: "restart" = brand-new session handle over the same shared
    // buffer and durable checkpoint. It must continue at the watermark and
    // process exactly the remaining rows.
    ProgressCount pc;
    {
        ggml_adq_config cfg;
        ggml_adq_config_default(&cfg);
        cfg.type = t; cfg.src = fx.q.data(); cfg.n_rows = nrows; cfg.row_ne = ne;
        cfg.dst = dst.data(); cfg.generation = 77;
        cfg.checkpoint_path = ckpt.c_str(); cfg.checkpoint_every = 512;
        cfg.progress = progress_count_fn; cfg.progress_user = &pc;
        int st = 0;
        ggml_adq_session * s = ggml_adq_open(&cfg, &st);
        CHECK_MSG(s != nullptr, "phase2 open " + std::to_string(st));
        CHECK_EQ(ggml_adq_committed(s), cancel_at);
        CHECK_EQ(ggml_adq_run(s), GGML_ADQ_OK);
        CHECK_EQ(ggml_adq_committed(s), nrows);
        ggml_adq_close(s);
    }
    CHECK_EQ(pc.calls, (int) (nrows - cancel_at));

    // The whole target is now the complete new generation, every float
    // bit-identical to the canonical read interface and within tolerance of
    // the independent Q4_K decoder.
    CHECK(std::memcmp(dst.data(), fx.canon.data(), total * sizeof(float)) == 0);
    std::vector<float> indep((size_t) total);
    ref_dequant_q4_k(fx.q.data(), indep.data(), total);
    double maxerr = max_abs_diff(dst.data(), indep.data(), total);
    std::printf("    resume full match: max_abs_err_vs_independent_q4k=%.3e\n", maxerr);
    CHECK(maxerr <= 1e-4);

    // Phase 3: reopening the COMPLETE checkpoint is an idempotent no-op.
    ProgressCount pc2;
    {
        ggml_adq_config cfg;
        ggml_adq_config_default(&cfg);
        cfg.type = t; cfg.src = fx.q.data(); cfg.n_rows = nrows; cfg.row_ne = ne;
        cfg.dst = dst.data(); cfg.generation = 77;
        cfg.checkpoint_path = ckpt.c_str();
        cfg.progress = progress_count_fn; cfg.progress_user = &pc2;
        int st = 0;
        ggml_adq_session * s = ggml_adq_open(&cfg, &st);
        CHECK(s != nullptr);
        CHECK_EQ(ggml_adq_committed(s), nrows);
        CHECK_EQ(ggml_adq_run(s), GGML_ADQ_OK);
        ggml_adq_close(s);
    }
    CHECK_EQ(pc2.calls, 0);
    CHECK(std::memcmp(dst.data(), fx.canon.data(), total * sizeof(float)) == 0);

    // Phase 4: real process-restart recovery with a FRESH destination that
    // only contains the old generation: REBUILD_PREFIX reconstructs the
    // committed prefix from the source before continuing.
    TempDir td2;
    std::string ckpt2 = td2.p("rebuild.ckpt");
    const int64_t c2 = 4096;
    {
        CancelCtl ctl; ctl.stop_after = (int) c2;
        ggml_adq_config cfg;
        ggml_adq_config_default(&cfg);
        cfg.type = GGML_TYPE_Q4_0;
        const int64_t n3 = 8000, ne3 = 128;
        Fixture fx3(GGML_TYPE_Q4_0, n3, ne3);
        std::vector<float> d3((size_t) n3 * ne3, 0.0f);
        for (int64_t r = 0; r < n3; r++) {
            float v = old_generation_value(r);
            for (int64_t i = 0; i < ne3; i++) d3[(size_t) r * ne3 + i] = v;
        }
        cfg.src = fx3.q.data(); cfg.n_rows = n3; cfg.row_ne = ne3; cfg.dst = d3.data();
        cfg.generation = 9; cfg.checkpoint_path = ckpt2.c_str(); cfg.checkpoint_every = 256;
        cfg.cancel_flag = &ctl.flag;
        cfg.progress = progress_set_cancel; cfg.progress_user = &ctl;
        int st = 0;
        ggml_adq_session * s = ggml_adq_open(&cfg, &st);
        CHECK(s != nullptr);
        CHECK_EQ(ggml_adq_run(s), GGML_ADQ_CANCELLED);
        ggml_adq_close(s);

        // Simulate restart: brand-new destination memory holding only old gen.
        std::vector<float> fresh((size_t) n3 * ne3);
        for (int64_t r = 0; r < n3; r++) {
            float v = old_generation_value(r);
            for (int64_t i = 0; i < ne3; i++) fresh[(size_t) r * ne3 + i] = v;
        }
        ggml_adq_config cfg2;
        ggml_adq_config_default(&cfg2);
        cfg2.flags |= GGML_ADQ_FLAG_REBUILD_PREFIX;
        cfg2.type = GGML_TYPE_Q4_0; cfg2.src = fx3.q.data();
        cfg2.n_rows = n3; cfg2.row_ne = ne3;
        cfg2.dst = fresh.data(); cfg2.generation = 9; cfg2.checkpoint_path = ckpt2.c_str();
        cfg2.checkpoint_every = 256;
        int st4 = 0;
        ggml_adq_session * s4 = ggml_adq_open(&cfg2, &st4);
        CHECK_MSG(s4 != nullptr, std::string("phase4 open failed status=") + std::to_string(st4));
        int rc4 = ggml_adq_run(s4);
        CHECK_EQ(rc4, GGML_ADQ_OK);
        ggml_adq_close(s4);
        CHECK(std::memcmp(fresh.data(), fx3.canon.data(),
                          (size_t) n3 * ne3 * sizeof(float)) == 0);
    }
}

// ---------------------------------------------------------------------------
// gate 3: failure injection and checkpoint generation guards
// ---------------------------------------------------------------------------

ADQ_TEST(TestAtomicDequant_Lifecycle_FailureAndCheckpointGuards) {
    TempDir td;
    const ggml_type t = GGML_TYPE_Q8_0;
    const int64_t nrows = 6000, ne = 256, fail_row = 1777;
    Fixture fx(t, nrows, ne);
    std::vector<float> dst((size_t) nrows * ne, 0.0f);
    std::string ckpt = td.p("fail.ckpt");

    FailAt fail; fail.row = fail_row;
    ggml_adq_config cfg;
    ggml_adq_config_default(&cfg);
    cfg.type = t; cfg.src = fx.q.data(); cfg.n_rows = nrows; cfg.row_ne = ne;
    cfg.dst = dst.data(); cfg.generation = 5;
    cfg.checkpoint_path = ckpt.c_str(); cfg.checkpoint_every = 128;
    cfg.fail = fail_at_fn; cfg.fail_user = &fail;

    int st = 0;
    ggml_adq_session * s = ggml_adq_open(&cfg, &st);
    CHECK(s != nullptr);
    CHECK_EQ(ggml_adq_run(s), GGML_ADQ_ERR_FAIL);
    CHECK_EQ(ggml_adq_committed(s), fail_row);
    ggml_adq_close(s);

    // Rows before the failure are complete new rows; the failure row and the
    // rest stay the complete old generation (this fixture initializes dst to
    // zero, so the untouched rows classify as pure-old).
    for (int64_t r = 0; r < nrows; r++) {
        int cls = row_generation_class(dst.data() + (size_t) r * ne,
                                       fx.canon.data() + (size_t) r * ne, ne, 0.0f);
        if (r < fail_row) CHECK_EQ(cls, 1);
        else CHECK_EQ(cls, 2);
    }
    int complete = 99; int64_t pc;
    CHECK_EQ(ggml_adq_checkpoint_probe(ckpt.c_str(), nullptr, nullptr, nullptr, nullptr, &pc, &complete), GGML_ADQ_OK);
    CHECK_EQ(pc, fail_row); CHECK_EQ(complete, 0);

    // Resume without the failure callback -> completes and matches.
    ggml_adq_config cfg2 = cfg;
    cfg2.fail = nullptr; cfg2.fail_user = nullptr;
    ProgressCount pcnt; cfg2.progress = progress_count_fn; cfg2.progress_user = &pcnt;
    CHECK_EQ(ggml_adq_dequantize_rows(&cfg2), GGML_ADQ_OK);
    CHECK_EQ(pcnt.calls, (int) (nrows - fail_row));
    CHECK(std::memcmp(dst.data(), fx.canon.data(), dst.size() * sizeof(float)) == 0);

    // A checkpoint from a different generation is rejected (no silent mix).
    std::string ckpt2 = td.p("gen.ckpt");
    {
        std::vector<float> d2((size_t) nrows * ne, 0.0f);
        ggml_adq_config c;
        ggml_adq_config_default(&c);
        c.type = t; c.src = fx.q.data(); c.n_rows = nrows; c.row_ne = ne; c.dst = d2.data();
        c.generation = 1; c.checkpoint_path = ckpt2.c_str();
        CHECK_EQ(ggml_adq_dequantize_rows(&c), GGML_ADQ_OK);
    }
    {
        std::vector<float> d3((size_t) nrows * ne, 0.0f);
        ggml_adq_config c;
        ggml_adq_config_default(&c);
        c.type = t; c.src = fx.q.data(); c.n_rows = nrows; c.row_ne = ne; c.dst = d3.data();
        c.generation = 2; // foreign generation
        c.checkpoint_path = ckpt2.c_str();
        int ost = 0;
        ggml_adq_session * s2 = ggml_adq_open(&c, &ost);
        CHECK(s2 == nullptr);
        CHECK_EQ(ost, GGML_ADQ_ERR_CRC);
    }

    // A corrupt checkpoint (flipped byte in the header) is rejected.
    {
        std::vector<uint8_t> bytes = read_file(ckpt2);
        CHECK(bytes.size() >= 80);
        bytes[24] ^= 0xFF; // n_rows field
        write_file(ckpt2, bytes.data(), bytes.size());
        std::vector<float> d4((size_t) nrows * ne, 0.0f);
        ggml_adq_config c;
        ggml_adq_config_default(&c);
        c.type = t; c.src = fx.q.data(); c.n_rows = nrows; c.row_ne = ne; c.dst = d4.data();
        c.generation = 1; c.checkpoint_path = ckpt2.c_str();
        int ost = 0;
        CHECK(ggml_adq_open(&c, &ost) == nullptr);
        CHECK_EQ(ost, GGML_ADQ_ERR_CRC);
        CHECK_EQ(ggml_adq_checkpoint_remove(ckpt2.c_str()), GGML_ADQ_OK);
        // After removal a fresh run succeeds.
        CHECK_EQ(ggml_adq_dequantize_rows(&c), GGML_ADQ_OK);
    }

    // Probe on a missing file / remove missing file are well-defined.
    CHECK_EQ(ggml_adq_checkpoint_probe(td.p("does-not-exist.ckpt").c_str(),
                                       nullptr, nullptr, nullptr, nullptr, nullptr, nullptr),
             GGML_ADQ_ERR_IO);
    CHECK_EQ(ggml_adq_checkpoint_remove(td.p("does-not-exist.ckpt").c_str()), GGML_ADQ_OK);
}

// ---------------------------------------------------------------------------
// gate 3: whole-target generation atomicity via shadow + pointer swap
// ---------------------------------------------------------------------------

ADQ_TEST(TestAtomicDequant_ShadowGenerationAtomicSwap) {
    const ggml_type t = GGML_TYPE_Q4_0;
    const int64_t nrows = 500, ne = 128, cancel_at = 200;
    Fixture fx(t, nrows, ne);
    std::vector<float> oldbuf((size_t) nrows * ne);
    for (int64_t r = 0; r < nrows; r++) {
        float v = old_generation_value(r);
        for (int64_t i = 0; i < ne; i++) oldbuf[(size_t) r * ne + i] = v;
    }
    float * current = oldbuf.data();

    CancelCtl ctl; ctl.stop_after = (int) cancel_at;
    ggml_adq_config cfg;
    ggml_adq_config_default(&cfg);
    cfg.flags |= GGML_ADQ_FLAG_SHADOW;
    cfg.type = t; cfg.src = fx.q.data(); cfg.n_rows = nrows; cfg.row_ne = ne;
    cfg.dst = oldbuf.data(); cfg.dst_ptr = &current;
    cfg.checkpoint_path = nullptr;
    cfg.cancel_flag = &ctl.flag;
    cfg.progress = progress_set_cancel; cfg.progress_user = &ctl;

    int st = 0;
    ggml_adq_session * s = ggml_adq_open(&cfg, &st);
    CHECK_MSG(s != nullptr, "shadow open " + std::to_string(st));
    CHECK_EQ(ggml_adq_run(s), GGML_ADQ_CANCELLED);
    // No publication yet: readers through the pointer still see the complete
    // old generation, and the old buffer is untouched.
    CHECK(current == oldbuf.data());
    CHECK(ggml_adq_active_ptr(s) == oldbuf.data());
    for (int64_t r = 0; r < nrows; r++) {
        for (int64_t i = 0; i < ne; i++) {
            CHECK_MSG(oldbuf[(size_t) r * ne + i] == old_generation_value(r), "old buffer mutated pre-publish");
        }
    }
    // Cooperative resume within the same session fills the shadow and swaps.
    // The progress-armed controller uses a threshold that stays true; move
    // the threshold past the end and clear the latch so the resumed run is
    // not re-cancelled at the first committed row.
    ctl.stop_after = (int) nrows + 1;
    ctl.flag = 0;
    CHECK_EQ(ggml_adq_run(s), GGML_ADQ_OK);
    CHECK(current != oldbuf.data());
    CHECK(ggml_adq_active_ptr(s) == current);
    CHECK(std::memcmp(current, fx.canon.data(), fx.canon.size() * sizeof(float)) == 0);
    // Old generation remains intact.
    for (int64_t r = 0; r < nrows; r++) {
        CHECK(oldbuf[(size_t) r * ne] == old_generation_value(r));
    }
    ggml_adq_close(s);

    // Uninterrupted shadow run: a fresh session publishes the new generation
    // atomically and its content matches the reference before close.
    {
        std::vector<float> old2((size_t) nrows * ne, 42.0f);
        float * cur2 = old2.data();
        ggml_adq_config c2;
        ggml_adq_config_default(&c2);
        c2.flags |= GGML_ADQ_FLAG_SHADOW;
        c2.type = t; c2.src = fx.q.data(); c2.n_rows = nrows; c2.row_ne = ne;
        c2.dst = old2.data(); c2.dst_ptr = &cur2;
        int st2 = 0;
        ggml_adq_session * s2 = ggml_adq_open(&c2, &st2);
        CHECK_MSG(s2 != nullptr, "shadow2 open " + std::to_string(st2));
        CHECK_EQ(ggml_adq_run(s2), GGML_ADQ_OK);
        CHECK(cur2 != old2.data());
        CHECK(ggml_adq_active_ptr(s2) == cur2);
        CHECK(std::memcmp(cur2, fx.canon.data(), fx.canon.size() * sizeof(float)) == 0);
        CHECK(old2[0] == 42.0f); // old buffer untouched
        ggml_adq_close(s2);
    }
}

// ---------------------------------------------------------------------------
// gate 3: real process restart with mmap'd shared destination + file ckpt
// ---------------------------------------------------------------------------

#if defined(__linux__) || defined(__APPLE__)

static int spawn_self(const std::vector<std::string> & args, const std::string & logpath) {
    pid_t pid = fork();
    if (pid < 0) throw std::runtime_error("fork failed");
    if (pid == 0) {
        int logfd = open(logpath.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (logfd >= 0) {
            dup2(logfd, STDOUT_FILENO);
            dup2(logfd, STDERR_FILENO);
            if (logfd > STDERR_FILENO) close(logfd);
        }
        std::vector<std::string> storage = args;
        std::vector<char *> argv;
        for (auto & s : storage) argv.push_back(const_cast<char *>(s.c_str()));
        argv.push_back(nullptr);
        execv("/proc/self/exe", argv.data());
        _exit(127);
    }
    int status = 0;
    waitpid(pid, &status, 0);
    if (WIFEXITED(status)) return WEXITSTATUS(status);
    return -1;
}

ADQ_TEST(TestAtomicDequant_Lifecycle_ProcessRestartAcrossProcess) {
    TempDir td;
    const int64_t nrows = 5000, ne = 128, stop_after = 2000;
    const std::string exe = "/proc/self/exe";

    int rc = spawn_self({exe, "--adq-child-gen", td.path, "q4_0",
                         std::to_string(nrows), std::to_string(ne)}, td.p("gen.log"));
    CHECK_MSG(rc == 0, "child-gen failed rc=" + std::to_string(rc));

    rc = spawn_self({exe, "--adq-child-run", td.path, "first", std::to_string(stop_after)},
                    td.p("first.log"));
    CHECK_MSG(rc == 0, "child first-run failed rc=" + std::to_string(rc));

    // Inspect the shared mmap'd destination from the parent.
    std::vector<float> dst = [&] {
        auto bytes = read_file(td.p("dst.bin"));
        std::vector<float> f(bytes.size() / sizeof(float));
        std::memcpy(f.data(), bytes.data(), bytes.size());
        return f;
    }();
    std::vector<uint8_t> ref_bytes = read_file(td.p("ref.bin"));
    std::vector<float> ref(ref_bytes.size() / sizeof(float));
    std::memcpy(ref.data(), ref_bytes.data(), ref_bytes.size());
    CHECK_EQ((int64_t) dst.size(), nrows * ne);

    enum ggml_type pt; int64_t pn, pne, pc; uint64_t pg; int complete = -1;
    CHECK_EQ(ggml_adq_checkpoint_probe(td.p("ckpt.bin").c_str(), &pt, &pn, &pne, &pg, &pc, &complete), GGML_ADQ_OK);
    CHECK_EQ((int) pt, (int) GGML_TYPE_Q4_0);
    CHECK_EQ(pn, nrows); CHECK_EQ(pne, ne); CHECK_EQ(pc, stop_after); CHECK_EQ(complete, 0);

    for (int64_t r = 0; r < nrows; r++) {
        const float * drow = dst.data() + (size_t) r * ne;
        const float * nrow = ref.data() + (size_t) r * ne;
        int cls = row_generation_class(drow, nrow, ne, old_generation_value(r));
        if (r < stop_after) {
            CHECK_MSG(cls == 1, "committed row " + std::to_string(r) + " not pure new (class=" + std::to_string(cls) + ")");
        } else {
            CHECK_MSG(cls == 2, "uncommitted row " + std::to_string(r) + " not pure old (class=" + std::to_string(cls) + ")");
        }
    }

    // Restart the worker: it mmaps the same destination file and resumes from
    // the durable checkpoint in a fresh process.
    rc = spawn_self({exe, "--adq-child-run", td.path, "resume", "0"}, td.p("resume.log"));
    CHECK_MSG(rc == 0, "child resume failed rc=" + std::to_string(rc));

    std::vector<uint8_t> final_bytes = read_file(td.p("dst.bin"));
    std::vector<float> final_dst(final_bytes.size() / sizeof(float));
    std::memcpy(final_dst.data(), final_bytes.data(), final_bytes.size());
    double maxerr = max_abs_diff(final_dst.data(), ref.data(), nrows * ne);
    std::printf("    cross-process restart final max_abs_err=%.3e\n", maxerr);
    CHECK(maxerr <= 1e-5);

    CHECK_EQ(ggml_adq_checkpoint_probe(td.p("ckpt.bin").c_str(), &pt, &pn, &pne, &pg, &pc, &complete), GGML_ADQ_OK);
    CHECK_EQ(pc, nrows); CHECK_EQ(complete, 1);
}

#else
ADQ_TEST(TestAtomicDequant_Lifecycle_ProcessRestartAcrossProcess) {
    std::printf("    skipped: POSIX fork/mmap unavailable\n");
}
#endif

// ---------------------------------------------------------------------------
// gate 2: 120k rows high-density performance + memory gate
// ---------------------------------------------------------------------------

// ckpt_every == 0: row-atomic streaming path with an in-memory watermark and
//   no checkpoint file (the direct dequantization throughput gate).
// ckpt_every > 0: additionally publish a durable, fsynced checkpoint every
//   `ckpt_every` rows (plus initial/completion markers).
static void run_perf_case(ggml_type t, int64_t nrows, int64_t ne, const char * label,
                          double median_limit_ms, size_t mem_limit_bytes, int64_t ckpt_every) {
    Fixture fx(t, nrows, ne);
    std::vector<float> dst((size_t) nrows * ne, 0.0f);
    TempDir td;
    std::string ckpt = td.p("perf.ckpt");
    const bool durable = ckpt_every > 0;
    const char * ckpt_path = durable ? ckpt.c_str() : nullptr;

    double run_ms[3] = {0, 0, 0};
    double e2e_ms[3] = {0, 0, 0};
    size_t extra_peak = 0;

    for (int rep = 0; rep < 3; rep++) {
        if (durable) ggml_adq_checkpoint_remove(ckpt.c_str());
        ggml_adq_config cfg;
        ggml_adq_config_default(&cfg);
        cfg.type = t; cfg.src = fx.q.data(); cfg.n_rows = nrows; cfg.row_ne = ne;
        cfg.dst = dst.data(); cfg.generation = 20261211ULL;
        cfg.checkpoint_path = ckpt_path;
        cfg.checkpoint_every = durable ? ckpt_every : 0;
        cfg.checkpoint_sync = 1;

        double t0 = now_seconds();
        int st = 0;
        ggml_adq_session * s = ggml_adq_open(&cfg, &st);
        double t_open = now_seconds();
        CHECK_MSG(s != nullptr, "perf open failed " + std::to_string(st));
        int rc = ggml_adq_run(s);
        double t_run_end = now_seconds();
        extra_peak = ggml_adq_extra_peak_bytes(s);
        ggml_adq_close(s);
        double t_end = now_seconds();
        run_ms[rep] = (t_run_end - t_open) * 1e3;       // run() only (open already done)
        e2e_ms[rep]  = (t_end - t0) * 1e3;              // open + run + close
        CHECK_EQ(rc, GGML_ADQ_OK);
    }

    // Correctness of the timed path.
    CHECK(std::memcmp(dst.data(), fx.canon.data(), dst.size() * sizeof(float)) == 0);

    double run_sorted[3]; std::memcpy(run_sorted, run_ms, sizeof(run_ms));
    double e2e_sorted[3];  std::memcpy(e2e_sorted, e2e_ms, sizeof(e2e_ms));
    std::sort(run_sorted, run_sorted + 3);
    std::sort(e2e_sorted, e2e_sorted + 3);
    double run_med = run_sorted[1];
    double e2e_med = e2e_sorted[1];

    long vm_hwm_kb = 0;
    if (std::ifstream st("/proc/self/status"); st) {
        std::string line;
        while (std::getline(st, line)) {
            if (line.rfind("VmHWM:", 0) == 0) vm_hwm_kb = std::atol(line.c_str() + 7);
        }
    }
    size_t caller_bytes = fx.q.size() + dst.size() * sizeof(float) + fx.srcf.size() * sizeof(float);
    std::printf("    [perf %-28s] %lld rows x %lld floats (%s)%s\n", label,
                (long long) nrows, (long long) ne, ggml_type_name(t),
                durable ? " +durable-ckpt" : " stream");
    std::printf("      run ms   : %7.2f / %7.2f / %7.2f  median %7.2f (gate <= %.0f)\n",
                run_ms[0], run_ms[1], run_ms[2], run_med, median_limit_ms);
    std::printf("      e2e ms   : %7.2f / %7.2f / %7.2f  median %7.2f (open+run+close)\n",
                e2e_ms[0], e2e_ms[1], e2e_ms[2], e2e_med);
    std::printf("      extra lib peak: %.0f KiB (gate <= %.0f MiB); process VmHWM %.1f MiB; caller buffers %.1f MiB\n",
                extra_peak / 1024.0, mem_limit_bytes / (1024.0 * 1024.0),
                vm_hwm_kb / 1024.0, caller_bytes / (1024.0 * 1024.0));

    CHECK_MSG(run_med <= median_limit_ms, "run median " + std::to_string(run_med) + " ms exceeds gate");
    CHECK_MSG(e2e_med <= median_limit_ms, "end-to-end median " + std::to_string(e2e_med) + " ms exceeds gate");
    CHECK_MSG(extra_peak <= mem_limit_bytes, "extra peak " + std::to_string(extra_peak) + " exceeds memory gate");
}

ADQ_TEST(TestAtomicDequant_Performance_120k_HighDensity) {
    // The fixed acceptance workload: 120,000 dense rows of 256 floats each
    // (one QK_K super-block per row), Q4_K high-density 4-bit layout.
    const size_t MiB = 1024u * 1024u;
    // Gate 2 (primary): row-atomic streaming dequantization, no checkpoint
    // I/O — the number the 500 ms / 64 MiB gates describe.
    run_perf_case(GGML_TYPE_Q4_K, 120000, 256, "Q4_K-256", 500.0, 64 * MiB, 0);
    // Same row count at the classic 32-element block layouts (8 blocks/row).
    run_perf_case(GGML_TYPE_Q4_0, 120000, 256, "Q4_0-256", 500.0, 64 * MiB, 0);
    run_perf_case(GGML_TYPE_Q8_0, 120000, 256, "Q8_0-256", 500.0, 64 * MiB, 0);
    // Gate 2 (durability included): full fsynced checkpoint path at a
    // production-coarse interval (~7 publishes for the whole job).
    run_perf_case(GGML_TYPE_Q4_K, 120000, 256, "Q4_K-256", 500.0, 64 * MiB, 16384);
}

// ---------------------------------------------------------------------------
// child process drivers for the cross-process restart test
// ---------------------------------------------------------------------------

#if defined(__linux__) || defined(__APPLE__)

static ggml_type adq_type_from_name(const std::string & name) {
    for (int t = 0; t < GGML_TYPE_COUNT; t++) {
        const char * n = ggml_type_name((ggml_type) t);
        if (n && name == n) return (ggml_type) t;
    }
    return GGML_TYPE_COUNT;
}

int adq_child_gen(int argc, char ** argv) {
    // argv: prog --adq-child-gen <dir> <type> <nrows> <row_ne>
    if (argc < 6) return 64;
    std::string dir = argv[2];
    ggml_type t = adq_type_from_name(argv[3]);
    int64_t nrows = std::atoll(argv[4]);
    int64_t ne = std::atoll(argv[5]);
    if (t != GGML_TYPE_Q4_0) { std::fprintf(stderr, "child-gen only supports q4_0\n"); return 64; }

    Fixture fx(t, nrows, ne);
    const int64_t total = nrows * ne;

    std::vector<float> oldf((size_t) total);
    for (int64_t r = 0; r < nrows; r++) {
        float v = old_generation_value(r);
        for (int64_t i = 0; i < ne; i++) oldf[(size_t) r * ne + i] = v;
    }
    std::vector<float> ref((size_t) total);
    ref_dequant_q4_0(fx.q.data(), ref.data(), total);

    write_file(dir + "/src.bin", fx.q.data(), fx.q.size());
    write_file(dir + "/old.bin", oldf.data(), oldf.size() * sizeof(float));
    write_file(dir + "/ref.bin", ref.data(), ref.size() * sizeof(float));
    write_file(dir + "/dst.bin", oldf.data(), oldf.size() * sizeof(float));
    std::printf("child-gen ok: %s %lld x %lld\n", ggml_type_name(t), (long long) nrows, (long long) ne);
    return 0;
}

int adq_child_run(int argc, char ** argv) {
    // argv: prog --adq-child-run <dir> <first|resume> <stop_after>
    if (argc < 5) return 64;
    std::string dir = argv[2];
    std::string mode = argv[3];
    int64_t stop_after = std::atoll(argv[4]);
    const ggml_type t = GGML_TYPE_Q4_0;
    const int64_t nrows = 5000, ne = 128; // must match child-gen fixture
    const size_t bytes = (size_t) nrows * ne * sizeof(float);

    std::vector<uint8_t> src = read_file(dir + "/src.bin");
    int fd = ::open((dir + "/dst.bin").c_str(), O_RDWR, 0644);
    if (fd < 0) { std::fprintf(stderr, "open dst: %s\n", std::strerror(errno)); return 70; }
    void * mp = ::mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (mp == MAP_FAILED) { std::fprintf(stderr, "mmap: %s\n", std::strerror(errno)); close(fd); return 71; }

    std::string ckpt = dir + "/ckpt.bin";
    ggml_adq_config cfg;
    ggml_adq_config_default(&cfg);
    cfg.type = t;
    cfg.src = src.data();
    cfg.n_rows = nrows;
    cfg.row_ne = ne;
    cfg.dst = (float *) mp;
    cfg.generation = 4242;
    cfg.checkpoint_path = ckpt.c_str();
    cfg.checkpoint_every = 64;
    cfg.checkpoint_sync = 1;

    CancelCtl ctl;
    if (mode == "first") {
        ctl.stop_after = (int) stop_after;
        cfg.cancel_flag = &ctl.flag;
        // The progress callback arms the cancel flag at the exact watermark;
        // the library polls the flag at the next row boundary.
        cfg.progress = progress_set_cancel;
        cfg.progress_user = &ctl;
    }

    int st = 0;
    ggml_adq_session * s = ggml_adq_open(&cfg, &st);
    if (!s) { std::fprintf(stderr, "child open failed status=%d\n", st); return 72; }
    int rc = ggml_adq_run(s);
    int64_t committed = ggml_adq_committed(s);
    ggml_adq_close(s);

    if (::msync(mp, bytes, MS_SYNC) != 0) {
        std::fprintf(stderr, "msync: %s\n", std::strerror(errno));
    }
    ::munmap(mp, bytes);
    ::close(fd);

    std::printf("child-run mode=%s rc=%d committed=%lld\n", mode.c_str(), rc, (long long) committed);
    if (mode == "first") return rc == GGML_ADQ_CANCELLED && committed == stop_after ? 0 : 73;
    return rc == GGML_ADQ_OK && committed == nrows ? 0 : 74;
}

#endif

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

int main(int argc, char ** argv) {
#if defined(__linux__) || defined(__APPLE__)
    if (argc >= 2) {
        std::string a1 = argv[1];
        if (a1 == "--adq-child-gen") return adq_child_gen(argc, argv);
        if (a1 == "--adq-child-run") return adq_child_run(argc, argv);
    }
#endif

    std::string filter;
    bool bench_only = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            bench_only = true;
        } else if (std::strncmp(argv[i], "--filter=", 9) == 0) {
            filter = argv[i] + 9;
        }
    }

    std::printf("test-atomic-dequant: %zu registered tests\n", adq_tests().size());
    int ran = 0, failed = 0;
    for (const auto & t : adq_tests()) {
        if (!filter.empty() && std::strstr(t.name, filter.c_str()) == nullptr) continue;
        if (bench_only && std::strstr(t.name, "Performance") == nullptr) continue;
        ran++;
        std::printf("\n=== %s ===\n", t.name);
        std::fflush(stdout);
        try {
            t.fn();
            std::printf("[PASS] %s\n", t.name);
        } catch (const TestFailure & e) {
            failed++;
            std::printf("[FAIL] %s\n    %s\n", t.name, e.what());
        } catch (const std::exception & e) {
            failed++;
            std::printf("[FAIL] %s\n    exception: %s\n", t.name, e.what());
        }
        std::fflush(stdout);
    }
    std::printf("\n----------------------------------------\n");
    std::printf("ran %d/%zu tests, %d failed, %d checks\n", ran, adq_tests().size(), failed, g_checks);
    return failed ? 1 : 0;
}
