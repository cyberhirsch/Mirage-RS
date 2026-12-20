# AO Only Local against Cycles, side by side (c39b7df)

2080 Ti, 256 spp, warm cache, job 1104-031230-03d1. Left to right: torus Only Local, sphere Only
Local, sphere without Only Local, torus Only Local and Inside. In the enlargement the rows are
Cycles, Mirage and the difference x 10.

- Mean ratio to Cycles 0.9968 / 0.9963 / 0.9970, within G1's 2 %.
- Block error 0.398 % against an expected 0.062 %.
- **Visible difference:** Mirage is grainier on the sphere without Only Local and in the torus's
  inner ring. The sphere does not use Only Local, so this predates c39b7df.
- Cycles shows faint rings on the black Inside torus and Mirage does not; the values are near zero.

Cycles draws AO rays from the path's stratified sequence, Mirage from a hashed PCG stream. That this
causes the grain is inference. T-65 keeps an open item to use the path's sequence and compare again.
