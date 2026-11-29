# Plan for curvature-weighted surface sampling

Generate one pool of ray hits with `SurfaceSampler.sample_surface_points`, then draw a fixed number of points from it with probability proportional to local curvature plus a positive baseline. This implements the two-stage idea in Ling et al. The curvature score, length scale, and choice to sample with replacement below are proposed for this repository. [Uniform Sampling of Surfaces by Casting Rays, §6.3](https://arxiv.org/html/2506.05268v1#S6.SS3)

## Distribution and geometry

For a regular, twice-differentiable implicit curve or surface, target a density proportional to $w(x)=1+\ell C(x)$ with respect to arc length in 2D or surface area in 3D. The caller chooses $\ell$ in world units. A patch with $C=1/\ell$ receives twice the expected draws per unit measure of a flat patch. Setting $\ell=0$ gives equal candidate weights.

Use the spatial gradient $g$ and Hessian $H$ of the scalar `surface.signed_value(params, x)` at each candidate. Let $n=g/\|g\|$ and $P=I-nn^T$. Compute $C=\|PHP\|_F/\|g\|$. At a regular level set this equals absolute curve curvature in 2D and $\sqrt{\kappa_1^2+\kappa_2^2}$ in 3D. Opposite principal curvatures both contribute at a saddle. The projection and gradient normalization allow smooth fields with non-unit gradient.

The traversal records approximate hits at finite tolerance. Curvature evaluated there describes a nearby level set. Thin or undersampled features may be absent from the candidate pool. Increasing the ray budget improves coverage, while tightening the hit tolerance addresses displacement. Extra draws from a fixed pool can repeat coordinates.

## Implementation order

1. **Resample candidate indices.** Add `resample_indices(key, weights, num_points)` in `surfaceSampler/resampling.py`. Draw with replacement, with conditional probability $p_i=w_i/\sum_jw_j$ on each draw. Return integer indices so callers can gather points and any aligned fields. Require a 1D vector of finite, nonnegative weights and a nonnegative integer count. Zero draws return an empty index array. Positive draws require positive mass. Scale weights by their maximum before normalization to avoid sum overflow.
2. **Compute curvature weights.** Add `curvature_weights(surface, params, points, length_scale)` in the same module. Use JAX spatial autodiff and evaluate in bounded batches so Hessian storage scales with batch size. Require a finite, nonnegative length scale and return ones directly for zero. For positive scale, report the offending candidate when the gradient norm vanishes or a derivative or weight is nonfinite. Document smoothness as a caller assumption, since autodiff can produce finite values at a crease.
3. **Exercise the public sampler.** In `docs/traversal.md`, show splitting a key for casting and selection, passing an explicit ray budget to the existing strict sampler, computing weights and gathering `points[indices]`. Keep every hit from each completed batch and normalize across the full pool. Equal draw quotas per batch would give low-weight batches too much probability. If using `return_details=True`, require all `samples.rays.complete` before scoring. The ray budget sets candidate coverage and `num_points` sets output size.
4. **Integrate the example when available.** The main worktree has an uncommitted `examples/sampling/common.py` shared by the 2D and 3D commands. Once it lands, add an opt-in curvature length scale and document an invocation with explicit `--rays` and `--points`. In that mode, exhaust the specified ray budget and pool its hits before selecting the requested output count. The example currently truncates the last batch and can stop upon collecting the requested point count. Use that behavior only for its existing uniform mode. The documented Python example in step 3 can ship independently.

## Acceptance checks

- Check analytic weights for a line or plane ($C=0$), a circle of radius $r$ ($C=1/r$), a sphere ($C=\sqrt{2}/r$), and the saddle $z=(x^2-y^2)/2$ at the origin ($C=\sqrt{2}$). Repeat with a rescaled defining field and a nonzero level-set parameter.
- On a fixed pool with weights [0, 1, 3], verify the zero-weight index is absent and the last index occurs with frequency consistent with 0.75 over seeded draws. Check reproducibility, zero draws, an empty pool, all-zero mass, negative or nonfinite weights, and an undefined normal.
- Cast rays through two disjoint circles of different radii fully inside the box. Under the target density each circle receives mass proportional to $2\pi(r+\ell)$. First compare uniform hit shares with the perimeter prediction. Then compare resampled shares with both the conditional weight sums and the analytic target. Use independent ray pools across seeds to estimate uncertainty because hits on one ray are correlated. Repeat at smaller hit tolerance to quantify traversal bias.
- Run the documented example through the public entry point. Confirm the requested output shape, verify that incomplete traversal surfaces its existing error before resampling, and run the existing traversal checks. For an example-sized pool, record candidate count, distinct selected indices, and scoring time to show the cost and coverage of the chosen ray budget.

## Implementation checks

The Python example in `docs/traversal.md` produced 1,934 candidates from 2,048
rays. Its 1,024 draws selected 783 distinct indices. On CPU, scoring the full
pool took 1.5 ms after JAX compilation, timed through device synchronization.

For two disjoint circles of radii 0.25 and 0.5 with a length scale of 0.5, the
small circle's predicted shares are 33.33% of candidates and 42.86% of draws.
Each row uses six independent pools (seeds 10–15), 2,048 rays per pool and
8,192 draws per pool. The same seeds pair the tolerance runs. Uncertainties are
one standard error across pools, in percentage points.

| Hit tolerance | Candidate share | Conditional share from weights | Draw share |
| --- | ---: | ---: | ---: |
| 0.001 | 33.56% ± 0.29 | 43.10% ± 0.32 | 43.10% ± 0.48 |
| 0.00025 | 33.56% ± 0.30 | 43.10% ± 0.33 | 43.26% ± 0.46 |

Tightening the hit tolerance by a factor of four changed the mean conditional
share by less than 0.01 percentage points in this experiment.
