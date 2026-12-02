# Apple M4 Max GPU: Metal kernels, MPS and FMA peak

Raw data behind [benchmarks.md § Apple M4 Max GPU — Metal](../../benchmarks.md#apple-m4-max-gpu--metal)
the tile sweep in [docs/kernels/metal.md](../../kernels/metal.md), and
Part II of the article [*Matrix multiplication on GPUs*](../../articles/gpu-gemm.md).
Apple M4 Max, 40-core GPU, macOS 26.3.1, Apple Clang 17, on AC power,
automatic power mode. The kernels: [`src/metal/gemm.metal`](../../../src/metal/gemm.metal),
interface and level list: [`src/gemm/metal.hpp`](../../../src/gemm/metal.hpp).

| File | Program | What it measures |
|---|---|---|
| [`session-2026-12-01/`](session-2026-12-01/report.md) | `metal_session.py run --max-load 12` ([protocol](#measurement-protocol)) | every level at its default tile, MPS and the FMA peak, N = 256 … 8192: 3 sessions × 10 interleaved repetitions, High Power mode, GPU clock / power / thermal pressure every 200 ms (`gpu_samples.csv`; the 80 MB raw `powermetrics` plist is not committed). **The table in benchmarks.md and the article.** `report.md` is the per-row result, `summary.json` the same with every session |
| [`counters-2026-12-01/`](counters-2026-12-01/counters.md) | `metal_session.py counters` ([method](#measurement-protocol)) | Instruments GPU counters (occupancy, unit utilization, L1 / LLC, bandwidth) for every level at N = 4096, the Level 2 tile variants, Levels 3–4 at N = 8192 and MPS; means over each benchmark's own compute slices. Other GPU work (an open IDE) overlapped ≤ 5% of every row except Level 0 (13%, best of three recordings) |
| [`bench_gemm_metal.json`](bench_gemm_metal.json), [`load.txt`](load.txt) | `bench_gemm_metal --benchmark_filter='^Metal(Naive\|Tiled\|RegTile\|Simd\|SimdTg\|SimdTgF16\|Mps\|MpsF16\|FmaPeak)/' --benchmark_repetitions=5 --benchmark_min_time=1s --benchmark_enable_random_interleaving=true` | the previous run, before the protocol: same rows, median of 5, one run, no clock log; load average 0.8–4. Within 1–6% of session-2026-12-01 |
| [`variants.json`](variants.json), [`variants_load.txt`](variants_load.txt) | `bench_gemm_metal --benchmark_filter='^(MetalVariant\|MetalMaxThreads\|MetalFmaPeak)/'`, same repetitions | every Level 1–5 tile variant, including Level 3's simdgroup arrangements (1 × 1 to 4 × 4), N = 256 … 4096; load average 2–8. `MetalMaxThreads` records each pipeline's maxTotalThreadsPerThreadgroup: 1,024 for every function |
| [`variants_level1.json`](variants_level1.json), [`variants_level1_load.txt`](variants_level1_load.txt) | the Level 1 variants alone, interleaved | Level 1 at 8, 16 and 32 threads square |
| [`session_a.json`](session_a.json), [`session_b.json`](session_b.json), [`session_log.txt`](session_log.txt) | the levels without variants, median of 3, before and after the PyTorch MPS and JAX-on-Metal rows of [frameworks-m4](../frameworks-m4/README.md) | one bracketed GPU session for the cross-framework comparison only; it ran throttled (see below) and is not comparable with the other files |

## Method

GPU time of the GEMM alone: A, B and C sit in shared-storage `MTLBuffer`s
filled before timing (plus fp16 copies for the F16 rows), and one untimed
call compiles the pipeline. Each Google Benchmark iteration is one command
buffer of `reps` back-to-back dispatches, with `reps` chosen so it lasts at
least ~5 ms (93–256 at N=256, 1 at N ≥ 4096); its `GPUStartTime..GPUEndTime`
span is the iteration time, and the flop counter is `reps × 2N³`. The FMA
peak runs 2²⁰ threads × 16,384 iterations × 8 independent 4-wide FMA
chains (2⁴⁰ flops, ~75 ms), best of 10 after a warm-up run.

## Clock and power

Measured in [`session-2026-12-01`](session-2026-12-01/report.md), High
Power mode on AC: the GPU's top DVFS state is 1578 MHz, and while it was
busy it ran there in 82% of 200 ms samples, below 1500 MHz in 5% (lowest
805). GPU power: median 54 W, 95th percentile 72 W, highest 86 W; Level 1
draws the most (~70 W). Under a sustained memory-heavy GEMM the clock
starts to drop within seconds (MPS at N = 4096: 1578 → ~1490 MHz after
~4 s from cold), which is what the 60 s warm-up absorbs. Thermal pressure
reached Moderate during sessions 2 and 3 (8% and 56% of samples), but
repetitions run under Moderate were not slower than those under Nominal.

So the clock dips are short and power-limited. They widen a row's CV (up
to 4.9%) but not its median: the three session medians agree within 4.1%
for every row. The FMA peak, 14.9 TFLOP/s, was measured at 1578 MHz, so it
is 92% of the theoretical 40 × 128 × 2 × 1.578 GHz = 16.2 TFLOP/s (fp16:
98%).

Earlier runs without the protocol (no clock log, power mode not recorded) came out
up to ~3× lower, `MetalMps` f32 at N = 4096 as low as 4.5 TFLOP/s; those
were not kept. `session_a/b.json` are from such a throttled session.

## Measurement protocol

`session-2026-12-01` and all new Metal data are taken with
[`benchmarks/scripts/metal_session.py`](../../../benchmarks/scripts/metal_session.py):

```bash
sudo pmset -c powermode 2        # High Power mode on AC (M4 Max)
sudo -v                          # powermetrics runs as root
python3 benchmarks/scripts/metal_session.py check   # preflight only
python3 benchmarks/scripts/metal_session.py run     # ~35 min with the defaults
```

`run` checks AC power, High Power mode, load average (≤ 2) and thermal
state; logs GPU clock, power and thermal pressure with `powermetrics`
every 200 ms (the plist's `gpu.freq_hz` is in MHz despite its name);
warms the GPU for 60 s; then runs 3 sessions of 10 randomly
interleaved repetitions of every level, MPS and the FMA peak. Each
repetition records its wall-clock window (`t_begin`, `t_end` counters), so
it is matched with the clock samples taken while it ran.

A run is **accepted** when it reproduces: at least 3 sessions with the
clock logged, every row's session medians within 5% of each other, and no
thermal pressure above Moderate. CV above 3% within a session, a GPU clock
that moved more than 3% across a row's repetitions, and Moderate thermal
pressure are reported as warnings (`--strict` rejects them too). The split
comes from the first full session: the GPU's short power-limit dips (see
[Clock and power](#clock-and-power)) widened CVs to 4.9% and moved
per-repetition clocks by up to 18% without moving any row's median by
more than 4.1% between sessions, and Moderate repetitions were not slower.
`session-2026-12-01` passes with 3 sessions; it ran with `--max-load 12`
because of background CPU load. `report.md` lists each row's clock next to
the FMA peak's, so "% of peak" is read at a known clock. Output goes to
`out/` (gitignored); accepted runs are copied here without the raw plist,
and `metal_session.py analyze <dir>` re-checks them from `gpu_samples.csv`.

`counters` records each row with Instruments (`xctrace record`, template
[`metal-counters.tracetemplate`](../../../benchmarks/scripts/metal-counters.tracetemplate):
Metal System Trace with the Metal GPU Counters instrument set to the M4
Max's 52-counter set) and averages every counter over the benchmark
process's own top-level compute slices, so setup and idle gaps are left
out. Two export quirks are handled. Counters 0–36 use a different time
base from the rest; each group is first matched by its first sample, then
checked by where kernel occupancy lines up with the compute slices. A
match that lines up (score ≥ 5 occupancy points) is only refined within
±5 ms; a poor one (it happened: every shader-core counter at 0 for a kernel
running at 86% of peak) triggers a ±3 s search that takes the smallest
shift scoring within 5% of the best. `alignment_ms` and the scores are in
`counters.json`; rows that still line up poorly are marked, and none in
`counters-2026-12-01` are. And the XML reuses cells by id, so every cell is
parsed. Counters are GPU-wide, so each row is re-recorded (up to three
times) while other processes' GPU work overlaps more than 5% of it.

As a check, F32 utilization equals each kernel's TFLOP/s as a share of the
theoretical 40 × 128 × 2 × 1.578 GHz = 16.2 TFLOP/s: Level 0 7.7% vs 7.7%,
Level 2 46.8% vs 46.8%, Level 3 80.5% vs 78.8%, MPS 84.5% vs 83.6%.

`capture` writes an Xcode GPU trace (`.gputrace`, ~256 MB at N = 4096) of
one GEMM per level, plus the 4 × 4 and 8 × 8 Level 2 variants, via
`HPC_METAL_CAPTURE` in `gemm_metal.mm`. Open a trace in Xcode and profile
it for per-pipeline occupancy, limiters and register and spill counts.

## Unrolling

The tile sweep is only meaningful with the tile loops fully unrolled. Left
to itself, the Metal compiler keeps the fixed-trip loops over the
accumulator array rolled; the array is then indexed at run time and lives
in memory, which puts the 32 × 32-per-simdgroup kernels at 1.2–2.0
TFLOP/s. `HPC_UNROLL` (`clang loop unroll(full)`) in `gemm.metal` forces
the unrolling.
