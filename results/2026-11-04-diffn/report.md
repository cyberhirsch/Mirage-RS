# Diffuse normal: rounding split a pixel's samples between two frames

`b.diffN.z < 1.0f` sent hits whose z rounded just below 1 through a tangent frame rotated against the
plain one, so a pixel's samples lost part of their stratification. 2080 Ti, 256 spp, 8 seeds, against
head a034c0e; the gate's 8-seed table comes from the same files.

| Form | Time, Cornell / materials / heavy | Error | Time x error |
| --- | --- | --- | --- |
| Threshold in the sampler (adopted) | -0.1 / +0.3 / +0.6 % | -6.1 / -0.7 / -0.7 % | 0.938 / 0.996 / 0.998 |
| Assignment, as the coat normal | +3.6 / +2.5 / +0.6 % | the same | 0.973 / 1.017 / 0.999 |

Head's error: 0.1960 / 0.8445 / 2.6549 %. Threshold: 0.1840 / 0.8383 / 2.6357 %, the Bsdf-size variant's
figures, so its error drop is entirely this branch and its time gain is not.

Mean over the Cycles reference, 8 seeds: Cornell 1.0000 / 1.0000 / 1.0000, materials 1.0007 / 1.0008 /
1.0009, heavy 1.0009 / 1.0008 / 1.0007.

A/B against c39b7df, median of 5: Cornell 11.739 -> 11.744 s (+0.04 %), materials 5.142 -> 5.131 s
(-0.21 %). All regressions pass, with the world smoke, normal map and bump tests. Job 1104-064617-1aa9.
