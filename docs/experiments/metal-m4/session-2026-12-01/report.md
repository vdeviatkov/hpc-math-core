# Metal session report

**ACCEPTED** · 3 sessions · 11278 powermetrics samples · `docs/experiments/metal-m4/session-2026-12-01`

| Row | TFLOP/s (median of sessions) | % of FMA peak | Session spread | Max CV | GPU MHz | Clock span | % of FMA-peak clock | GPU W | Thermal |
|---|--:|--:|--:|--:|--:|--:|--:|--:|---|
| `MetalFmaPeak/f16` | 15.80 | 106% | 0.0% | 1.0% | 1578 | 6.5% | 100% | 60.8 | Moderate, Nominal |
| `MetalFmaPeak/f32` | 14.86 | 100% | 0.0% | 0.2% | 1578 | 1.5% | 100% | 48.9 | Moderate, Nominal |
| `MetalMps/f32/N=256` | 3.57 | 24% | 0.4% | 3.0% | 1514 | 14.6% | 96% | 13.1 | Moderate, Nominal |
| `MetalMps/f32/N=1024` | 12.39 | 83% | 0.2% | 1.1% | 1578 | 3.5% | 100% | 51.8 | Moderate, Nominal |
| `MetalMps/f32/N=2048` | 13.40 | 90% | 1.0% | 2.2% | 1569 | 7.6% | 99% | 60.3 | Moderate, Nominal |
| `MetalMps/f32/N=4096` | 13.51 | 91% | 1.8% | 2.4% | 1538 | 9.0% | 97% | 57.6 | Moderate, Nominal |
| `MetalMps/f32/N=8192` | 12.99 | 87% | 2.5% | 3.4% | 1515 | 12.5% | 96% | 60.1 | Moderate, Nominal |
| `MetalMpsF16/f32/N=256` | 5.13 | 35% | 0.8% | 3.4% | 1496 | 1.1% | 95% | 2.2 | Moderate, Nominal |
| `MetalMpsF16/f32/N=1024` | 13.91 | 94% | 0.1% | 0.6% | 1578 | 0.3% | 100% | 47.2 | Moderate, Nominal |
| `MetalMpsF16/f32/N=2048` | 14.76 | 99% | 2.7% | 2.4% | 1574 | 7.4% | 100% | 55.8 | Moderate, Nominal |
| `MetalMpsF16/f32/N=4096` | 14.72 | 99% | 1.6% | 2.0% | 1540 | 7.1% | 98% | 54.3 | Moderate, Nominal |
| `MetalMpsF16/f32/N=8192` | 14.58 | 98% | 1.1% | 3.2% | 1535 | 18.2% | 97% | 54.7 | Moderate, Nominal |
| `MetalNaive/f32/N=256` | 0.96 | 6% | 0.1% | 0.7% | 1578 | 0.0% | 100% | 40.1 | Moderate, Nominal |
| `MetalNaive/f32/N=1024` | 1.34 | 9% | 0.2% | 1.5% | 1578 | 4.8% | 100% | 57.1 | Moderate, Nominal |
| `MetalNaive/f32/N=2048` | 1.35 | 9% | 0.2% | 3.2% | 1578 | 7.3% | 100% | 59.0 | Moderate, Nominal |
| `MetalNaive/f32/N=4096` | 1.24 | 8% | 0.5% | 1.9% | 1578 | 3.0% | 100% | 57.0 | Moderate, Nominal |
| `MetalNaive/f32/N=8192` | 0.86 | 6% | 0.6% | 1.2% | 1578 | 0.2% | 100% | 47.2 | Moderate, Nominal |
| `MetalRegTile/f32/N=256` | 1.24 | 8% | 1.1% | 1.0% | 1578 | 0.0% | 100% | 12.7 | Moderate, Nominal |
| `MetalRegTile/f32/N=1024` | 6.37 | 43% | 0.2% | 0.1% | 1578 | 0.0% | 100% | 42.3 | Moderate, Nominal |
| `MetalRegTile/f32/N=2048` | 7.35 | 49% | 0.1% | 0.6% | 1578 | 2.2% | 100% | 55.6 | Moderate, Nominal |
| `MetalRegTile/f32/N=4096` | 7.56 | 51% | 0.0% | 2.2% | 1578 | 8.2% | 100% | 59.5 | Moderate, Nominal |
| `MetalRegTile/f32/N=8192` | 7.61 | 51% | 0.4% | 0.9% | 1578 | 3.0% | 100% | 60.4 | Moderate, Nominal |
| `MetalSimd/f32/N=256` | 2.07 | 14% | 2.0% | 1.6% | 1578 | 0.0% | 100% | 14.5 | Moderate, Nominal |
| `MetalSimd/f32/N=1024` | 10.98 | 74% | 0.1% | 0.4% | 1578 | 0.0% | 100% | 47.6 | Moderate, Nominal |
| `MetalSimd/f32/N=2048` | 12.65 | 85% | 0.6% | 3.6% | 1574 | 10.1% | 100% | 53.1 | Moderate, Nominal |
| `MetalSimd/f32/N=4096` | 12.74 | 86% | 2.7% | 3.9% | 1525 | 16.1% | 97% | 55.8 | Moderate, Nominal |
| `MetalSimd/f32/N=8192` | 6.22 | 42% | 4.1% | 2.2% | 1578 | 2.6% | 100% | 45.6 | Moderate, Nominal |
| `MetalSimdTg/f32/N=256` | 1.50 | 10% | 0.8% | 1.1% | 1578 | 0.0% | 100% | 12.6 | Moderate, Nominal |
| `MetalSimdTg/f32/N=1024` | 9.89 | 67% | 0.2% | 0.2% | 1578 | 0.0% | 100% | 46.6 | Moderate, Nominal |
| `MetalSimdTg/f32/N=2048` | 12.36 | 83% | 0.5% | 1.0% | 1578 | 4.3% | 100% | 60.1 | Moderate, Nominal |
| `MetalSimdTg/f32/N=4096` | 12.22 | 82% | 0.7% | 2.3% | 1577 | 12.3% | 100% | 62.1 | Moderate, Nominal |
| `MetalSimdTg/f32/N=8192` | 11.57 | 78% | 0.5% | 0.8% | 1578 | 7.8% | 100% | 61.9 | Moderate, Nominal |
| `MetalSimdTgF16/f32/N=256` | 1.63 | 11% | 0.5% | 2.2% | 1578 | 0.0% | 100% | 12.2 | Moderate, Nominal |
| `MetalSimdTgF16/f32/N=1024` | 10.72 | 72% | 0.1% | 0.2% | 1578 | 0.0% | 100% | 41.4 | Moderate, Nominal |
| `MetalSimdTgF16/f32/N=2048` | 13.37 | 90% | 0.1% | 0.3% | 1578 | 0.0% | 100% | 52.7 | Moderate, Nominal |
| `MetalSimdTgF16/f32/N=4096` | 13.66 | 92% | 0.3% | 0.6% | 1578 | 4.1% | 100% | 56.6 | Moderate, Nominal |
| `MetalSimdTgF16/f32/N=8192` | 13.56 | 91% | 0.1% | 0.6% | 1578 | 1.1% | 100% | 57.9 | Moderate, Nominal |
| `MetalTiled/f32/N=256` | 1.51 | 10% | 0.2% | 1.5% | 1578 | 0.0% | 100% | 42.6 | Moderate, Nominal |
| `MetalTiled/f32/N=1024` | 2.38 | 16% | 0.0% | 2.7% | 1578 | 6.2% | 100% | 67.4 | Moderate, Nominal |
| `MetalTiled/f32/N=2048` | 2.43 | 16% | 0.1% | 4.2% | 1578 | 11.8% | 100% | 69.8 | Moderate, Nominal |
| `MetalTiled/f32/N=4096` | 2.42 | 16% | 0.3% | 4.9% | 1578 | 13.0% | 100% | 71.3 | Moderate, Nominal |
| `MetalTiled/f32/N=8192` | 2.36 | 16% | 0.3% | 4.6% | 1578 | 16.8% | 100% | 69.9 | Moderate, Nominal |

Thresholds: max_cv 0.03, max_session_spread 0.05, max_clock_span 0.03, min_sessions 3, strict False

## Warnings (reported, not rejected; --strict rejects them)

- MetalFmaPeak/f16: GPU clock moved 6.5% > 3%
- MetalFmaPeak/f16: thermal pressure Moderate, Nominal
- MetalFmaPeak/f32: thermal pressure Moderate, Nominal
- MetalMps/f32/N=256: CV 3.0% > 3%
- MetalMps/f32/N=256: GPU clock moved 14.6% > 3%
- MetalMps/f32/N=256: thermal pressure Moderate, Nominal
- MetalMps/f32/N=1024: GPU clock moved 3.5% > 3%
- MetalMps/f32/N=1024: thermal pressure Moderate, Nominal
- MetalMps/f32/N=2048: GPU clock moved 7.6% > 3%
- MetalMps/f32/N=2048: thermal pressure Moderate, Nominal
- MetalMps/f32/N=4096: GPU clock moved 9.0% > 3%
- MetalMps/f32/N=4096: thermal pressure Moderate, Nominal
- MetalMps/f32/N=8192: CV 3.4% > 3%
- MetalMps/f32/N=8192: GPU clock moved 12.5% > 3%
- MetalMps/f32/N=8192: thermal pressure Moderate, Nominal
- MetalMpsF16/f32/N=256: CV 3.4% > 3%
- MetalMpsF16/f32/N=256: thermal pressure Moderate, Nominal
- MetalMpsF16/f32/N=1024: thermal pressure Moderate, Nominal
- MetalMpsF16/f32/N=2048: GPU clock moved 7.4% > 3%
- MetalMpsF16/f32/N=2048: thermal pressure Moderate, Nominal
- MetalMpsF16/f32/N=4096: GPU clock moved 7.1% > 3%
- MetalMpsF16/f32/N=4096: thermal pressure Moderate, Nominal
- MetalMpsF16/f32/N=8192: CV 3.2% > 3%
- MetalMpsF16/f32/N=8192: GPU clock moved 18.2% > 3%
- MetalMpsF16/f32/N=8192: thermal pressure Moderate, Nominal
- MetalNaive/f32/N=256: thermal pressure Moderate, Nominal
- MetalNaive/f32/N=1024: GPU clock moved 4.8% > 3%
- MetalNaive/f32/N=1024: thermal pressure Moderate, Nominal
- MetalNaive/f32/N=2048: CV 3.2% > 3%
- MetalNaive/f32/N=2048: GPU clock moved 7.3% > 3%
- MetalNaive/f32/N=2048: thermal pressure Moderate, Nominal
- MetalNaive/f32/N=4096: GPU clock moved 3.0% > 3%
- MetalNaive/f32/N=4096: thermal pressure Moderate, Nominal
- MetalNaive/f32/N=8192: thermal pressure Moderate, Nominal
- MetalRegTile/f32/N=256: thermal pressure Moderate, Nominal
- MetalRegTile/f32/N=1024: thermal pressure Moderate, Nominal
- MetalRegTile/f32/N=2048: thermal pressure Moderate, Nominal
- MetalRegTile/f32/N=4096: GPU clock moved 8.2% > 3%
- MetalRegTile/f32/N=4096: thermal pressure Moderate, Nominal
- MetalRegTile/f32/N=8192: GPU clock moved 3.0% > 3%
- MetalRegTile/f32/N=8192: thermal pressure Moderate, Nominal
- MetalSimd/f32/N=256: thermal pressure Moderate, Nominal
- MetalSimd/f32/N=1024: thermal pressure Moderate, Nominal
- MetalSimd/f32/N=2048: CV 3.6% > 3%
- MetalSimd/f32/N=2048: GPU clock moved 10.1% > 3%
- MetalSimd/f32/N=2048: thermal pressure Moderate, Nominal
- MetalSimd/f32/N=4096: CV 3.9% > 3%
- MetalSimd/f32/N=4096: GPU clock moved 16.1% > 3%
- MetalSimd/f32/N=4096: thermal pressure Moderate, Nominal
- MetalSimd/f32/N=8192: thermal pressure Moderate, Nominal
- MetalSimdTg/f32/N=256: thermal pressure Moderate, Nominal
- MetalSimdTg/f32/N=1024: thermal pressure Moderate, Nominal
- MetalSimdTg/f32/N=2048: GPU clock moved 4.3% > 3%
- MetalSimdTg/f32/N=2048: thermal pressure Moderate, Nominal
- MetalSimdTg/f32/N=4096: GPU clock moved 12.3% > 3%
- MetalSimdTg/f32/N=4096: thermal pressure Moderate, Nominal
- MetalSimdTg/f32/N=8192: GPU clock moved 7.8% > 3%
- MetalSimdTg/f32/N=8192: thermal pressure Moderate, Nominal
- MetalSimdTgF16/f32/N=256: thermal pressure Moderate, Nominal
- MetalSimdTgF16/f32/N=1024: thermal pressure Moderate, Nominal
- MetalSimdTgF16/f32/N=2048: thermal pressure Moderate, Nominal
- MetalSimdTgF16/f32/N=4096: GPU clock moved 4.1% > 3%
- MetalSimdTgF16/f32/N=4096: thermal pressure Moderate, Nominal
- MetalSimdTgF16/f32/N=8192: thermal pressure Moderate, Nominal
- MetalTiled/f32/N=256: thermal pressure Moderate, Nominal
- MetalTiled/f32/N=1024: GPU clock moved 6.2% > 3%
- MetalTiled/f32/N=1024: thermal pressure Moderate, Nominal
- MetalTiled/f32/N=2048: CV 4.2% > 3%
- MetalTiled/f32/N=2048: GPU clock moved 11.8% > 3%
- MetalTiled/f32/N=2048: thermal pressure Moderate, Nominal
- MetalTiled/f32/N=4096: CV 4.9% > 3%
- MetalTiled/f32/N=4096: GPU clock moved 13.0% > 3%
- MetalTiled/f32/N=4096: thermal pressure Moderate, Nominal
- MetalTiled/f32/N=8192: CV 4.6% > 3%
- MetalTiled/f32/N=8192: GPU clock moved 16.8% > 3%
- MetalTiled/f32/N=8192: thermal pressure Moderate, Nominal
