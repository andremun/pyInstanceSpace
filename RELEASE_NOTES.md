# Release notes

## Unreleased

- Require Pillow 13.0.0 or later and update the lockfile from 12.3.0 to
  13.0.0 to address image decoding, memory safety and Ghostscript advisories.
  This minimum also applies to fresh package installations.
- **Behavior-changing:** negative algorithm performance raises `ValueError` in
  training and in exploration, naming the algorithms and instances. The relative
  threshold divides by the best value, so a negative best value could label the
  worst algorithm as good. MATLAB already rejects these values. Only data with
  negative performance is affected; correct placeholder values or use a
  nonnegative measure, then rebuild any model trained on such data. Algorithms excluded by
  `selvars.algos` are not checked in training (#377).
- **Behavior-changing:** `run_stage()` gives a rerun stage its original inputs.
  Previously, rerunning PRELIM or SIFTED processed that stage's own output, so a
  second PRELIM run normalized already normalized data and could change the
  good/bad labels. `build()`, `run_iter()` and `run_until_stage()` were not
  affected. Rebuild models finished after rerunning either stage (#377).
- Other changes in this release are additive: numerical dependency series,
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
