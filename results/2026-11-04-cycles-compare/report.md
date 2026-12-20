# Cycles OptiX against Mirage, one card, one job

Job ff98, RTX 2080 Ti, Blender 5.2.0, 256 spp, warm, render only, median of 3. Plain configuration:
fixed samples, no denoiser, 12 bounces. Error is the mean over 8 seeds of relative MSE against the
T-12 references, their own noise taken off. No other process on the card at the checks at start, after
timing and at the end. Master is 531b961.

| Scene | Cycles s | v0.3 s | master s | Error Cycles % | Error v0.3 % | Error master % |
| --- | --- | --- | --- | --- | --- | --- |
| Cornell | 3.084 | 8.808 | 11.739 | 0.1768 | 0.1619 | 0.1840 |
| veach | 0.602 | 0.667 | 0.784 | 0.0336 | 0.0167 | 0.0177 |
| materials | 1.666 | 3.742 | 5.131 | 0.8104 | 1.0013 | 0.8383 |
| sky | 1.172 | 2.341 | 2.768 | 8.372 | 8.861 | 8.449 |
| instances | 0.798 | 1.694 | 1.949 | 0.0092 | 0.0080 | 0.0094 |
| heavy | 3.151 | 5.563 | 6.920 | 2.614 | 2.851 | 2.636 |

| Time x error | master / Cycles | master / v0.3 | v0.3 / Cycles |
| --- | --- | --- | --- |
| Cornell | 3.96 | 1.51 | 2.61 |
| veach | 0.69 | 1.25 | 0.55 |
| materials | 3.19 | 1.15 | 2.77 |
| sky | 2.38 | 1.13 | 2.11 |
| instances | 2.51 | 1.36 | 1.85 |
| heavy | 2.22 | 1.15 | 1.93 |
| geometric mean | 2.20 | 1.25 | 1.76 |

Time alone, master / Cycles: geometric mean 2.41; master / v0.3: 1.24.

Seed spread of the error, standard deviation in %, Cycles / v0.3 / master: Cornell 0.2 / 0.3 / 0.2,
veach 1.3 / 2.7 / 1.8, materials 1.5 / 1.7 / 0.9, sky 8.9 / 11.9 / 7.5, instances 2.7 / 2.8 / 3.7,
heavy 1.8 / 2.8 / 2.8.

the_shed, the file's own settings, 512 spp at 25 %, median of 3, render only: Cycles 6.217 s
(6.216-6.241), Mirage master 16.016 s (15.918-16.064): 2.58 times. v0.3 was not run on it.

## What is not settled

- One compile each. A harmless edit can move a compile by up to about 4 %.
- The two renderers' clocks differ: Cycles from its first Sample status to Finished, Mirage its own
  render time. A wall-clock check is job 77cd.
- Veach: Cycles' error is twice Mirage's, and its mean is 0.1 % lower (0.97041 against 0.97139). Not
  explained. It is the only scene where Mirage's time x error beats Cycles'.
- Reference card: the references' records name none, so the strips say "card unknown".

Sheets: `<scene>.png` holds Cycles, v0.3 and master at 256 spp; `<scene>_cycles_ref.png` is the
reference alone. `raw.txt` holds every line.
