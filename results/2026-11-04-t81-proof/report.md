# T-81: strips show the render alone

Every comparison image now carries render time, graphics card, engine and commit, with kernel load
and compile left out for Cycles and Mirage alike. 2080 Ti, Cornell test scene, 256 x 256, 256 spp.

| Run | Compile before the render | Cycles strip | Mirage strip |
| --- | --- | --- | --- |
| Before this fix, cold | yes | 5.81 s | 18.92 s |
| Cold, empty OptiX cache | 89.86 + 15.48 s | 0.48 s | 1.19 s |
| Warm, same cache | 0.05 + 0.02 s | 0.48 s | 1.18 s |

Volume test, Mirage, cold and warm agree on all seven cases: 1.1, 0.5, 0.2, 1.6, 2.0, 0.3, 2.5 s.
They printed 17.3, 16.4, 0.2, 1.6, 18.2, 16.6, 2.5 s before.

How: Mirage leaves out the chunks up to the last one that held a compile and counts them at the later
chunks' rate. Cycles loads its kernels after "Sample 0/N", so timing starts at the first later count,
scaled the same way. `tlx_testing.render` now returns this time, so printed test times are render
only too. If Cycles reports no count between 0 and N, the strip says "incl load".

Job 1104-041206-64b6. The commit on the strips, 14abbb9+T-81, is the tree this report's commit holds.
[cornell_cold.png](cornell_cold.png), [cornell_warm.png](cornell_warm.png).

The F12 image in `results/2026-11-03-t80-switch` was re-rendered with the first form of this fix (job
1104-014400-db57): 81.67 s special throughout, 88.19 s mixed. The mixed render runs partly on the
generic kernel, which is why it takes longer; its wall time was 179.7 s.
