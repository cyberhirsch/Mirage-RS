| Scene | Config | Mirage to 1 % | Cycles to 1 % | Speed-up at 1 % | Mirage to 0.5 % | Cycles to 0.5 % | Speed-up at 0.5 % | Reference (samples, own noise) |
|---|---|---|---|---|---|---|---|---|
| cornell | plain | 0.53 s | 0.64 s | 1.2× | 0.90 s | 1.13 s | 1.3× | 65,536, 0.0006 % |
| cornell | adaptive | 0.84 s | 0.91 s | 1.1× | 1.53 s | 2.29 s | 1.5× | 65,536, 0.0006 % |
| cornell | denoised | ≤ 0.33 s | ≤ 0.12 s | ~0.4× (both bounds) | ≤ 0.33 s | ≤ 0.12 s | ~0.4× (both bounds) | 65,536, 0.0006 % |
| heavy | adaptive | 6.27 s | 8.82 s | 1.4× | 10.70 s | 18.39 s | 1.7× | 65,536, 0.0090 % |
| heavy | denoised | 0.30 s | 0.16 s | 0.5× | 0.36 s | 0.18 s | 0.5× | 65,536, 0.0090 % |
| instances | plain | 0.01 s | 0.05 s | 8.5× | 0.01 s | 0.06 s | 6.1× | 65,536, 0.0000 % |
| instances | adaptive | ≤ 0.03 s | ≤ 0.14 s | ~4.3× (both bounds) | ≤ 0.03 s | ≤ 0.14 s | ~4.3× (both bounds) | 65,536, 0.0000 % |
| instances | denoised | ≤ 0.05 s | ≤ 0.09 s | ~1.6× (both bounds) | ≤ 0.05 s | ≤ 0.09 s | ~1.6× (both bounds) | 65,536, 0.0000 % |
| lens | plain | 20.89 s | 21.10 s | 1.0× | 41.87 s | 42.32 s | 1.0× | 16,384, 0.2854 % |
| lens | adaptive | 25.45 s | 36.72 s | 1.4× | 56.74 s | 57.47 s | 1.0× | 16,384, 0.2854 % |
| lens | denoised | 0.06 s | 0.15 s | 2.5× | 0.21 s | 1.36 s | 6.5× | 16,384, 0.2854 % |
| materials | plain | 1.27 s | 1.29 s | 1.0× | 2.21 s | 2.27 s | 1.0× | 65,536, 0.0030 % |
| materials | adaptive | 1.98 s | 3.12 s | 1.6× | 3.72 s | 9.79 s | 2.6× | 65,536, 0.0030 % |
| materials | denoised | ≤ 0.16 s | ≤ 0.25 s | ~1.5× (both bounds) | 0.26 s | 0.31 s | 1.2× | 65,536, 0.0030 % |
| sky | plain | 6.26 s | 6.61 s | 1.1× | 11.98 s | 13.19 s | 1.1× | 65,536, 0.0269 % |
| sky | adaptive | 6.41 s | 10.64 s | 1.7× | 7.53 s | 21.24 s | 2.8× | 65,536, 0.0269 % |
| sky | denoised | ≤ 0.14 s | ≤ 0.19 s | ~1.3× (both bounds) | 0.14 s | 0.25 s | 1.8× | 65,536, 0.0269 % |
| veach | plain | 0.02 s | 0.20 s | 12.6× | 0.02 s | 0.37 s | 15.5× | 65,536, 0.0001 % |
| veach | adaptive | ≤ 0.02 s | ≤ 0.09 s | ~6.0× (both bounds) | 0.03 s | 0.16 s | 5.6× | 65,536, 0.0001 % |
| veach | denoised | 0.03 s | 0.23 s | 6.8× | 0.02 s | 0.09 s | 5.0× | 65,536, 0.0001 % |

| Scene | Mirage first render (export, compile, render) | Cycles first render (sync, kernels, render) |
|---|---|---|
| cornell | 0.78 s | 0.52 s |
| heavy | 7.98 s | 1.35 s |
| instances | 0.83 s | 0.61 s |
| lens | 0.85 s | 1.44 s |
| materials | 0.81 s | 0.50 s |
| sky | 0.78 s | 0.78 s |
| veach | 0.69 s | 0.49 s |

## Best mode against best mode (time to 0.5 % error, no denoiser)

Each renderer in its fastest mode for the scene. Cycles' adaptive mode is slower than its
plain sampling on most of these scenes, so adaptive-against-adaptive ratios (above) flatter Mirage.

| Scene | Mirage best | Cycles best | Speed-up |
|---|---|---|---|
| sky | 7.53 s (adaptive) | 13.19 s (plain) | 1.75× |
| cornell | 0.90 s (plain) | 1.13 s (plain) | 1.26× |
| heavy | 10.70 s (adaptive) | 12.71 s (plain, against the 4,096-sample reference) | about 1.2× |
| materials | 2.21 s (plain) | 2.27 s (plain) | 1.03× |
| lens | 41.87 s (plain) | 42.32 s (plain) | 1.0× |

Quick mode: one timed run per point; differences up to about 10 % are within noise.
The heavy plain curve (5.76 / 11.69 s Mirage, 6.42 / 12.71 s Cycles to 1 % / 0.5 %) was
measured against the 4,096-sample reference and is not in the table above.
