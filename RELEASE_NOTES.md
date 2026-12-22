# Release notes

## Unreleased

- Legacy TRACE outlines each DBSCAN cluster with MATLAB's `boundary(P, 1)`
  rule: the one-region critical alpha of the cluster, with holes filled. It
  replaces a fixed alpha of 2.15 in inverse-circumradius units, which kept only
  triangles with circumradius below about 0.465 projected units regardless of
  the scale or spacing of the data (#374). On 240 point sets compared with
  MATLAB R2026b, boundary areas agree to 1e-9 relative in 239; the other is a
  lattice whose Delaunay triangulation is not unique. On the TRACE regression
  data, this and the sliver changes below reduce the largest good-footprint
  area difference from MATLAB `TRACE_legacy` from 30% to 0.01%.
- Legacy TRACE removes outline slivers as MATLAB `rmslivers` does, instead of
  applying Douglas-Peucker `simplify(0.05)` (#374). The new
  `trace.sliver_tolerance` option (`sliverTolerance` in JSON) sets the width;
  its default, 0.05, is the value in `TRACE_legacy.m`, and 0 disables the step.
  On 300 point sets, the resulting outline area equals MATLAB's in 296, against
  131 before; the largest remaining difference is 0.24%.
- Legacy TRACE cleans the joined footprint with the same sliver removal at
  0.01, as MATLAB does, instead of buffering it out and in by 0.01 (#374). The
  buffer moved the edges enough to exclude instances lying exactly on them,
  which biased element counts, density and purity. On the TRACE regression data
  the good-performance footprints now contain the same instances as MATLAB's.
  Best-algorithm footprints also match when `trace.contra` is false; with it
  enabled, some still differ because of the sequential contradiction trimming.
- Compatibility: Behavior-changing. Legacy footprints (the default TRACE
  method) become larger or smaller, which changes their area, density and
  purity and the footprints exported to MATILDA. TRACE3 is unchanged. Rebuild
  a model to obtain the new footprints; an archived model keeps its stored
  geometry.
- Require Pillow 13.0.0 or later and update the lockfile from 12.3.0 to
  13.0.0 to address image decoding, memory safety and Ghostscript advisories.
  This minimum also applies to fresh package installations.
- Compatibility: Additive. ISA algorithms, numerical dependency series,
  public interfaces and persisted schemas remain unchanged.

## 0.4.1 — release preparation

- Curated MATLAB-style reference pages cover metadata, workflows, stages,
  classifiers, tuning, exports, persistence and compatibility. Generated API
  signatures retain their URLs and member anchors within the shared layout.
- Every configuration field has source and website documentation. The builder
  checks schema coverage, defaults, JSON aliases and local links; tests execute
  the published workflows. PRs build documentation previews; main deploys Pages.
- A repository ISA skill supports Python analysis and interpretation. Maintainer
  guidance describes current contracts; superseded plans, audit logs and stale
  notebooks are removed. Fixture provenance and reproducible numerical evidence
  remain available.
- The controlled Bayesian SVM comparison uses shared folds and initial points,
  matched budgets and cross-scored parameters. Results include classifier and
  objective differences; retain 20 evaluations, four starts and plain EI.
- Numerical defaults, approved fixtures, runtime function bodies, calling
  arguments and serialization schemas remain unchanged. Python 3.12 is required.
  Runtime dependencies are unchanged; markdown2 is an explicit documentation
  dependency at its existing locked version.

See [release preparation](docs/release-0.4.1.md) for validation, upgrade guidance
and the publication procedure. A PR, merge or tag alone does not upload to PyPI.

## 0.4.0 — upgrade compatibility

- Observed-only evaluation, Oracle/selector statistics and regret weighting
  apply to algorithm-selection results. Retrain older cost-sensitive models to
  obtain the current weighting behavior.
- Training prunes never-good algorithms and refits preprocessing from retained
  raw data. Rebuild models whose training removed features to obtain the fitted
  retained-feature replay record; older persisted models retain compatibility
  fallbacks.
- Persisted PLS centering, constant-coordinate scales and stage options support
  fitted inference. TRACE uses closed-boundary membership and an explicit saved
  distance tolerance, default zero. Native 3D geometry and exports include holes,
  disconnected regions and coplanar CLOISTER boundaries.
- Direct `PythiaEvaluateInput` callers supply `observed`. `PrelimInput` requires
  `algo_labels`; `PrelimOutput` includes the retained algorithm labels.
- The validated dependency series remain NumPy 1.26, scikit-learn 1.5, pandas 2.2
  and PyGAD 3.7. Check `pyproject.toml` and the lockfile for exact requirements;
  broader migrations are tracked in GitHub Issues.
