# Verification of lvlingam_hoyer2008.py against the original code

The original lvLiNGAM code of Hoyer et al. (`lvlingam_source/lvlingampack/paper-exp`) was run in
GNU Octave 8.4 (with its C/MEX EM algorithm compiled by `mkoctfile --mex`) and compared with the
Python port on identical data, initial values and bootstrap samples.

## Results (1-2 Dec 2026)
| Test | Max. absolute difference |
|---|---|
| EM (`learnIFModelMEX`) after 10 / 50 / 5000 iterations: A, weights, means, variances | 2.9e-14 to 1.6e-13 |
| EM with fixed densities (bootstrap mode), 500 iterations | 8.0e-14 |
| Full `estimateNetwork` pipeline (5 restarts x Nh 0..1, model selection, 10 bootstraps, zero pattern, basis2model, canonical) | same Nh (1), same number of models (2), P(zero pattern) 0.9236308803979547 vs ...9238, B and e within 3.5e-14 |

Data: test (a) of `tests.m` (3 observed, 1 hidden), generated with the original `generateData.m`, T = 4000.

## Changes needed to run the 2007 code in Octave on 64-bit Linux (none affects results)
1. `learnIFModelMEX_octave64.patch`: expressions like `(p++)->element[j*p->numberOfRows+i]` read `p`
   after the increment with modern gcc and run past the array (segmentation fault). All these
   matrices have `dimensions` rows, so `p->numberOfRows` is replaced by `dimensions`.
2. Octave's `fliplr` calls `flip`, which the package's own `flip.m` shadows; it was renamed to
   `flip_lv.m` (and the call in `inferenceModel.m`).
3. Octave does not allow adding fields to `candidate = 0`; `candidate = struct()` is set first.
4. `learnIFModelSet_inj.m` / `bootstrap_inj.m` read the random starts and bootstrap indices from
   `inj.mat` instead of drawing them (Matlab's legacy random generator cannot be reproduced in numpy).

The C code also crashes for fewer than 10 EM iterations (it stores the objective every 10 iterations),
and its NaN check (`A(0,0) - NAN < EPSILON`) is never true; both are irrelevant for 5000 iterations.

## Rerun
    cd hoyer2008_verification   # next to lvlingam_hoyer2008.py; copy paper-exp/*.m here
    octave gen.m && python em_py.py && octave em_test.m
    python make_injection.py && octave full_test.m && python full_py.py
