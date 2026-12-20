# The 0.7 speed gate: v0.3 against master

RTX 2080 Ti, 256 spp, median of 3. Master is a034c0e, v0.3 is 253e2df. Error is the relative MSE
against the Cycles reference. Time to equal error assumes error falls as 1 / time, so the ratio is
(time x error) master / (time x error) v0.3. The gate asks for 1.00 or less.

| Scene | v0.3 time | master time | v0.3 error | master error | Ratio | Gate |
|---|---|---|---|---|---|---|
| cornell | 8.81 s | 11.67 s | 0.1616 % | 0.1953 % | 1.60 | fail |
| instances | 1.70 s | 1.95 s | 0.0078 % | 0.0105 % | 1.55 | fail |
| veach | 0.67 s | 0.77 s | 0.0165 % | 0.0173 % | 1.21 | fail |
| materials | 3.74 s | 5.17 s | 0.9893 % | 0.8449 % | 1.18 | fail |
| heavy | 5.57 s | 6.86 s | 2.8713 % | 2.6144 % | 1.12 | fail |
| sky | 2.34 s | 2.76 s | 10.2179 % | 8.1428 % | 0.94 | pass |

Figures from job 1103-214756-cfe8. One sheet per scene (Cycles reference, v0.3, master), with
render time, graphics card, engine and commit burnt in, plus each panel alone. `lens` is left out:
its catalogue is not on the shuttle.

v0.3 is slightly biased on materials, heavy and sky: its means differ from master's by up to 0.7 %.

The bisect behind this table is in ../2026-11-03-bisect.
