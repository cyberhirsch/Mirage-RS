# Speed bisect, v0.3 to master

RTX 2080 Ti, 256 spp, one run per commit (this card repeats to about 0.05 %). 58 commits;
`series.txt` has every line. Times only: quality per sample was not measured per commit.

| Commit | What | Cornell | Materials | Change |
|---|---|---|---|---|
| 253e2df v0.3 | baseline | 8.81 s | 3.74 s | |
| 1265a12 T-46 | node VM, per-point light selection, spherical-rectangle area lights, TLX_CALL helpers | 13.59 s | 5.94 s | +54 / +59 % |
| f0111c6 11a | node breadth, world nodes, coat, sheen, anisotropy, subsurface | 21.41 s | 8.95 s | +58 / +51 % |
| b661961 | heterogeneous volumes, camera in media | 22.12 s | 9.83 s | +7 / +14 % against 8c01326 |
| ed11f87 | rough glass as Cycles, VDB | 22.28 s | 10.40 s | +1 / +6 % |
| 90b1858 | object motion blur | 23.29 s | 10.76 s | +5 / +3 %, recovered by 8830738 |
| c12703a T-73 | Curves Info | 22.84 s | 10.58 s | +2 / +1 % |
| 03b406f | light shafts, equiangular sampling | 25.03 s | 11.17 s | +10 / +5 % |
| f0425bf | section boxes | 26.06 s | 11.60 s | +4 / +4 % |
| 2a116d1 | dispersion | 26.45 s | 11.78 s | +2 / +2 % |
| e4a86fe T-77 | Russian roulette as Cycles | 30.70 s | 12.64 s | +18 / +9 % against e0e193e |
| 3441e60 | 255 registers | 22.36 s | 9.73 s | -28 / -23 % against 9b566fa |
| e2856a1 | compile out unused features | 15.65 s | 6.93 s | -30 / -29 % |
| d68d3eb | compile out unused lobes | 12.96 s | 5.74 s | -17 / -17 % |
| 6ce1af4 | media and subsurface exit fold away | 11.65 s | 5.17 s | -10 / -10 % |
| a034c0e master | | 11.67 s | 5.17 s | +33 / +38 % against v0.3 |

T-46 and 11a are single commits of 3868 and 5311 inserted lines, so the bisect cannot split them.
Costs before 3441e60 include register pressure against the 128 cap (inferred from that commit's
28 %), so single features may read as dearer than they are.
