| Scene | Config | Mirage to 1 % | Cycles to 1 % | Speed-up at 1 % | Mirage to 0.5 % | Cycles to 0.5 % | Speed-up at 0.5 % | Reference (samples, own noise) |
|---|---|---|---|---|---|---|---|---|
| cornell | plain | 2.48 s | 0.71 s | 0.3× | 4.34 s | 1.15 s | 0.3× | 65,536, 0.0006 % |
| cornell | adaptive | ≤ 4.99 s | 0.85 s | ≥ 0.2× | ≤ 4.99 s | 2.49 s | ≥ 0.5× | 65,536, 0.0006 % |
| cornell | denoised | ≤ 0.36 s | ≤ 0.29 s | ~0.8× (both bounds) | ≤ 0.36 s | ≤ 0.29 s | ~0.8× (both bounds) | 65,536, 0.0006 % |
| heavy | plain | 14.19 s | 5.72 s | 0.4× | 27.93 s | 11.14 s | 0.4× | 65,536, 0.0090 % |
| heavy | adaptive | 7.40 s | 8.87 s | 1.2× | 14.03 s | 18.66 s | 1.3× | 65,536, 0.0090 % |
| heavy | denoised | ≤ 0.25 s | 0.10 s | ≥ 0.4× | 0.15 s | 0.12 s | 0.8× | 65,536, 0.0090 % |
| instances | plain | 0.05 s | 0.21 s | 4.0× | 0.05 s | 0.21 s | 4.5× | 65,536, 0.0000 % |
| instances | adaptive | ≤ 1.02 s | ≤ 0.42 s | ~0.4× (both bounds) | ≤ 1.02 s | ≤ 0.42 s | ~0.4× (both bounds) | 65,536, 0.0000 % |
| instances | denoised | ≤ 0.08 s | ≤ 0.17 s | ~2.1× (both bounds) | ≤ 0.08 s | ≤ 0.17 s | ~2.1× (both bounds) | 65,536, 0.0000 % |
| lens | plain | 30.48 s | 19.56 s | 0.6× | 62.49 s | 39.70 s | 0.6× | 16,384, 0.2854 % |
| lens | adaptive | 30.91 s | 36.06 s | 1.2× | 70.80 s | 54.97 s | 0.8× | 16,384, 0.2854 % |
| lens | denoised | 0.10 s | 0.24 s | 2.5× | 0.43 s | 1.46 s | 3.4× | 16,384, 0.2854 % |
| materials | plain | 3.68 s | 1.31 s | 0.4× | 7.19 s | 2.38 s | 0.3× | 65,536, 0.0030 % |
| materials | adaptive | 4.33 s | 3.28 s | 0.8× | 8.74 s | 10.12 s | 1.2× | 65,536, 0.0030 % |
| materials | denoised | ≤ 0.03 s | ≤ 0.22 s | ~8.7× (both bounds) | 0.04 s | 0.09 s | 2.2× | 65,536, 0.0030 % |
| sky | plain | 17.35 s | 6.59 s | 0.4× | 34.16 s | 13.48 s | 0.4× | 65,536, 0.0269 % |
| sky | adaptive | 10.71 s | 10.07 s | 0.9× | 17.73 s | 20.38 s | 1.1× | 65,536, 0.0269 % |
| sky | denoised | ≤ 0.18 s | ≤ 0.06 s | ~0.3× (both bounds) | 0.26 s | 0.16 s | 0.6× | 65,536, 0.0269 % |
| veach | plain | 0.04 s | 0.12 s | 2.6× | 0.17 s | 0.19 s | 1.1× | 65,536, 0.0001 % |
| veach | adaptive | ≤ 0.66 s | ≤ 0.34 s | ~0.5× (both bounds) | ≤ 0.66 s | 0.15 s | ≥ 0.2× | 65,536, 0.0001 % |
| veach | denoised | 0.13 s | 0.14 s | 1.1× | 0.18 s | 0.06 s | 0.3× | 65,536, 0.0001 % |

| Scene | Mirage first render (export, compile, render) | Cycles first render (sync, kernels, render) |
|---|---|---|
| cornell | 143.03 s | 0.53 s |
| heavy | 3.22 s | 1.20 s |
| instances | 0.86 s | 0.72 s |
| lens | 1.36 s | 1.92 s |
| materials | 0.77 s | 0.47 s |
| sky | 0.75 s | 0.70 s |
| veach | 0.71 s | 0.44 s |
