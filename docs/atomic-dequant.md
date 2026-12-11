# Atomic, resumable dequantization into a shared buffer

This document describes the optional `ggml_adq_*` layer added on top of the
existing ggml quantization layouts and read interfaces
(`ggml_get_type_traits(type)->to_float`, `ggml_quantize_chunk`,
`ggml_type_name`, `ggml_row_size`, ...). None of those existing interfaces
change: the new layer only orchestrates them.

Header: [`include/ggml-atomic-dequant.h`](../include/ggml-atomic-dequant.h)
Implementation: [`src/ggml-atomic-dequant.c`](../src/ggml-atomic-dequant.c)
Gate suite: [`tests/test-atomic-dequant.cpp`](../tests/test-atomic-dequant.cpp)
One-command verification: [`scripts/verify-atomic-dequant.sh`](../scripts/verify-atomic-dequant.sh)

## The failure being fixed

Dequantizing quantized rows directly into a shared `float` buffer, with
cancellation (or a failure / process restart) possible mid-job, can leave a
**torn row**: the first floats were overwritten with the new generation while
the tail still holds the old one. Readers and a later re-processing pass then
observe two generations inside one row.

The layer gives three guarantees:

1. **Row-atomic publish.** Each row is dequantized into a private,
   64-byte-aligned staging row, optionally checked for finite values, and only
   then copied to the shared destination with one contiguous whole-row commit.
   Cancellation and failure are polled **only at row boundaries**, never inside
   a row. After cancel/failure the destination therefore contains only rows
   that are either the complete old generation or the complete new
   generation — never a half-new/half-old row.
2. **Durable, generation-checked checkpoint.** A fixed 96-byte little-endian
   checkpoint records the type, shape, new `generation` id, the contiguous
   committed prefix, the source byte count and a FNV-1a fingerprint of the
   exact source bytes, plus a CRC-32 of the header. It is published
   atomically (`<path>.tmp` → fsync → `rename` → directory fsync). Reopening a
   matching checkpoint continues at the recorded watermark; a missing file
   starts a new job; a corrupt or foreign-generation checkpoint is rejected
   with `GGML_ADQ_ERR_CRC` instead of silently mixing generations.
3. **Optional whole-target generation swap.** With
   `GGML_ADQ_FLAG_SHADOW`, the whole new generation is rendered into a private
   full-size buffer and published with an atomic pointer store
   (`__atomic_store_n(..., RELEASE)` into `*cfg.dst_ptr`) only after every row
   completes. Readers that go through the pointer observe either the complete
   old target or the complete new target. The default row-commit mode uses
   O(row width) extra memory; shadow mode costs one extra target-sized buffer.

## Typical use (row-commit + file checkpoint)

```c
#include "ggml-atomic-dequant.h"

ggml_adq_config cfg;
ggml_adq_config_default(&cfg);                 // VERIFY_FINITE, sync on, every 4096 rows
cfg.type            = GGML_TYPE_Q4_K;         // existing ggml layout, unchanged
cfg.src             = quantized_rows;         // n_rows contiguous rows
cfg.n_rows          = 120000;
cfg.row_ne          = 256;                   // multiple of ggml_blck_size(type)
cfg.dst             = shared_float_buffer;    // holds the complete OLD generation on entry
cfg.generation       = 1001;                   // caller-chosen new-generation id
cfg.checkpoint_path = "/var/lib/weights/dequant.ckpt";
cfg.checkpoint_every = 16384;                 // coarse interval for throughput
cfg.cancel_flag     = &cancel_flag;           // set non-zero from another thread / UI

int status = 0;
ggml_adq_session * s = ggml_adq_open(&cfg, &status);
if (!s) { /* status is GGML_ADQ_ERR_CRC / _IO / _SHAPE / ... */ }

int rc = ggml_adq_run(s);     // GGML_ADQ_OK | GGML_ADQ_CANCELLED | GGML_ADQ_ERR_*
if (rc == GGML_ADQ_CANCELLED) {
    // The exact watermark is durable. Clear the cancel latch and call
    // ggml_adq_run() again, or close and ggml_adq_open() the same path in a
    // new process/session: work resumes at the checkpoint.
    cancel_flag = 0;
    rc = ggml_adq_run(s);
}
ggml_adq_close(s);
```

A one-shot entry is also provided:

```c
int rc = ggml_adq_dequantize_rows(&cfg); // open + run + close
```

Checkpoints can be inspected/removed without a session:

```c
enum ggml_type type; int64_t n_rows, row_ne, committed; uint64_t gen; int complete;
ggml_adq_checkpoint_probe(path, &type, &n_rows, &row_ne, &gen, &committed, &complete);
ggml_adq_checkpoint_remove(path);
```

### Restart semantics

- **Same process, new session handle** (the usual "restart the worker" test):
  the shared destination buffer is preserved; opening the checkpoint skips the
  committed prefix and renders the remaining rows.
- **Real process restart with a persistent destination** (mmap'd file, shared
  memory): the destination and checkpoint both survive; the new process mmaps
  the same bytes and resumes. The test suite exercises exactly this with a
  forked child and an `MAP_SHARED` destination file
  (`TestAtomicDequant_Lifecycle_ProcessRestartAcrossProcess`).
- **Real restart with a fresh destination allocation** (old memory gone): pass
  `GGML_ADQ_FLAG_REBUILD_PREFIX`; `ggml_adq_open` re-renders rows
  `[0, committed)` from the deterministic quantized source into the new buffer
  before continuing at the watermark. Dequantization is deterministic, so
  re-rendering a prefix is idempotent.
- A crash (SIGKILL / power loss) between periodic checkpoints can re-do at
  most `checkpoint_every` rows; every commit is a deterministic whole-row
  overwrite, so this never duplicates or corrupts a row. Cancel/failure paths
  always flush the exact current watermark.

### Cancellation model

Cancellation is cooperative and row-granular: a `volatile int *` flag read
with acquire semantics and/or a `ggml_adq_cancel_fn` callback is polled
before each row. There is no asynchronous interruption inside a dequant kernel
or the row copy. A cancel request is a latch (the flag stays set); clear it
before continuing a session, or use a fresh config/session.

## Correctness coverage

`tests/test-atomic-dequant.cpp` is a dependency-free runner (own `main`,
assert/CHECK macros) registered with CMake/CTest as `test-atomic-dequant` and
`test-atomic-dequant_bench`. It contains nine tests:

| Test | Gate | What it proves |
|---|---|---|
| `TestAtomicDequant_Compatibility_ExistingInterfaces` | 4 | Type names/traits/row-size queries unchanged; `ggml_quantize_chunk` single-batch entry with `start` offsets still works; config validation; new layer output equals the traits read interface |
| `TestAtomicDequant_Functional_AllTypesBitwiseVsReadInterface` | 1 | 28 supported ggml types × 7 odd rows × 256-wide rows: session output is **bit-for-bit** identical to calling `traits->to_float` per row |
| `TestAtomicDequant_Functional_IndependentReferenceAndSummary` | 1 | Independent scalar decoders written from the block layouts for Q4_0/Q8_0/Q4_K/F16/BF16 match with **max abs error 0.0**; double-precision sums and FNV-1a digests match (bit-exact for the simple layouts) |
| `TestAtomicDequant_Lifecycle_CancelLeavesNoTornRow` | 3 | Cancel at row 7777/20003 with a file checkpoint: zero torn rows; exactly the prefix is pure-new and the suffix pure-old; checkpoint probe fields; separate cancel-callback path at 333/5000 |
| `TestAtomicDequant_ResumeFromCheckpoint` | 3 | Cancel at 1234/10007 (Q4_K), new session resumes and processes exactly `n-c` rows; full buffer bit-exact + independent Q4_K reference; complete checkpoint is an idempotent no-op; fresh-buffer `REBUILD_PREFIX` recovery |
| `TestAtomicDequant_Lifecycle_FailureAndCheckpointGuards` | 3 | Failure injection at row 1777 leaves a clean boundary; resume completes; foreign-generation and CRC-corrupt checkpoints are rejected (`GGML_ADQ_ERR_CRC`); removal + fresh run succeeds; missing-file semantics |
| `TestAtomicDequant_ShadowGenerationAtomicSwap` | 3 | Shadow mode: cancel before publication leaves `*dst_ptr` on the complete old buffer and the old bytes untouched; same-session resume swaps to a reference-exact new buffer; uninterrupted session publish |
| `TestAtomicDequant_Lifecycle_ProcessRestartAcrossProcess` | 3 | Fork/exec self-test: child generates Q4_0 fixture + independent reference, a first worker cancels at 2000/5000 over an mmap'd shared `dst.bin` + durable checkpoint; parent verifies per-row generation purity; a second fresh process resumes; final file matches the independent decoder with error 0 and the checkpoint is COMPLETE |
| `TestAtomicDequant_Performance_120k_HighDensity` | 2 | Fixed 120,000 × 256 workload (Q4_K QK_K super-blocks, plus Q4_0/Q8_0 at 256-wide rows): three timed runs each, median asserted ≤ 500 ms; session extra peak accounting asserted ≤ 64 MiB; also a fully fsynced durable-checkpoint Q4_K case |

The independent decoders in the test are deliberately written from the block
structs/nibble order and the `get_scale_min_k4` unpacking (not by calling
ggml's dequant kernels), so the exact match is a real cross-check of every
float, the nibble/block ordering and the row strides.

## Measured quality (this WSL2 / Ubuntu 24.04 / AMD Ryzen 7 9700X, gcc 13, Release)

The numbers are printed by the test itself; reproduce with
`bash scripts/verify-atomic-dequant.sh --bench` (or run
`build-adq/bin/test-atomic-dequant --bench`).

- Workload: 120,000 rows × 256 floats = 30,720,000 floats; Q4_K source
  16.5 MiB, float target 117.2 MiB.
- Row-atomic streaming path (staging + whole-row commit + watermark, no
  checkpoint I/O), 3-run medians across repeated process runs:
  **Q4_K ≈ 14–22 ms**, Q4_0 ≈ 20 ms, Q8_0 ≈ 20 ms — gate 500 ms
  (≥ 20× margin).
- Full durable path with fsynced checkpoints every 16384 rows (≈ 7 publishes
  per job): run median ≈ 48–64 ms, end-to-end median ≈ 65–101 ms depending
  on WSL fsync latency — still ≥ 5× inside the gate.
- Library **extra peak footprint ≈ 1 KiB** for the 256-float row (one staging
  row + session/state; O(row width) regardless of row count) — gate 64 MiB.
  The process `VmHWM` (~390–420 MiB in the test) is dominated by the
  caller-owned workload buffers (quantized source, float target, source
  floats and the test's canonical/independent reference arrays), which exist
  independently of this layer and are not counted as the layer's extra
  memory. Shadow mode additionally allocates one full target buffer.

Sanitizer: the suite was also built with `-fsanitize=address,undefined`
(instrumenting the test, this module and the ggml core sources) and all
correctness/lifecycle groups pass with no ASan/UBSan report.

## Build and run

```bash
# One command: configure (CPU-only, tests on), build the new target and the
# upstream test-quantize-fns, run the upstream quant test and the full gate
# suite (9 tests, ~80k checks).
bash scripts/verify-atomic-dequant.sh

# Only the performance/memory gate (120k rows, 3 runs x cases):
bash scripts/verify-atomic-dequant.sh --bench

# The flagship lifecycle test (the same command shape used by the platform
# verification script):
./build-adq/bin/test-atomic-dequant --filter TestAtomicDequant_ResumeFromCheckpoint
```

The script locates CMake on `PATH` or `~/.local/bin/cmake` and uses
`BUILD_DIR` (default `build-adq/`, which is git-ignored via `build-*/`).
The new test is also registered with CTest:
`ctest --test-dir build-adq -R atomic` (runs `test-atomic-dequant` and
`test-atomic-dequant_bench`).

## Compatibility / scope notes

- No existing ggml header, enum, block layout, quantizer, type query or read
  interface was modified; the only build-system changes are adding the new
  source/header to the `ggml-base` source list and the new test target.
  `tests/test-quantize-fns` still passes.
- Any ggml type that exposes a `to_float` row/block read interface with a
  positive block size is supported (28 types exercised, including F32/F16/BF16,
  Q4_0/Q4_1/Q5_0/Q5_1/Q8_0, Q2_K…Q8_K, IQ family, TQ and FP4 types). Types
  without a dequant interface (removed/replaced ids, integer-only tensors)
  are rejected with `GGML_ADQ_ERR_TYPE`.
- The session is single-job and not internally synchronized; the cancel flag
  is the intended cross-thread control. One session should not be driven by
  two threads concurrently.
- The default checkpoint interval (4096 rows) balances crash re-work against
  fsync cost; pass a smaller interval for finer resume granularity or
  `checkpoint_sync = 0` when process-exit durability (not power-loss) is
  enough.
