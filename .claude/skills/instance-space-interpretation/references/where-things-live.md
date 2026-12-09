# Where everything lives

Load this to find a quantity: its field in a built model, its file in an
export, or the figure that shows it. `SKILL.md` carries the rules for
reading them, under the same heading; this file only says where they are.

## In the model and in an export

| What you want | In the model | In an export |
|---|---|---|
| Settings actually used | `model.opts` | — (`options.json`, if the run kept it) |
| Instance / feature / algorithm names | `model.data.inst_labels` / `.feat_labels` / `.algo_labels` | the row and column headers of any export |
| Raw feature values | `model.data.x_raw` | `feature_raw.csv` |
| Feature values used by the pipeline | `model.data.x` (trimmed and rescaled, not raw) | `feature_process.csv` |
| Raw performance | `model.data.y_raw` | `algorithm_raw.csv` |
| Good/bad labels | `model.data.y_bin` | `algorithm_bin.csv` |
| Best algorithm per instance | `model.data.p` | `portfolio.csv` |
| How many algorithms are good per instance | `model.data.num_good_algos` | `good_algos.csv` |
| Instance source/class | `model.data.s` (only if the CSV had a `Source` column) | the metadata's `Source` column |
| Which features survived selection | `model.sifted.selvars` (0-based indices into `model.preprocessing_features`) | — (infer from `feature_process.csv` headers) |
| Clustering quality for each cluster count tried | `model.sifted.silhouette_scores` — entry `i` is for `i + 3` clusters; empty when the clustering stage was skipped | — |
| Axis definitions | `model.pilot.a` | `projection_matrix.csv` |
| Instance coordinates | `model.pilot.z` | `coordinates.csv` |
| Performance loadings | `model.pilot.c` | — |
| Outer boundary | `model.cloister.z_ecorr` (correlation-pruned, prefer it) or `.z_edge` (feature ranges alone, wider) | `bounds_prunned.csv` / `bounds.csv` |
| Per-algorithm and Selector/Oracle table | `model.pythia.summary` | `svm_table.csv` |
| Selector accuracy, precision, recall | `model.pythia.accuracy` / `.precision` / `.recall` | the `CV_model_*` columns of `svm_table.csv` |
| Per-algorithm predicted-good labels | `model.pythia.y_hat` | `algorithm_svm.csv` |
| Selector's pick per instance | `model.pythia.selection0` (-1 when unsure), `.selection1` (always picks), both counting algorithms from 0, from the final models. The cross-validated picks the training summary scores are not stored | `portfolio_svm.csv` gives `selection0`; rebuild `selection1` by replacing its -1s with the 0-based index of the highest-mean column of `algorithm_bin.csv`. These are final-model picks, so in a training export they cannot reproduce the summary's cross-validated Selector row |
| Footprint measurements | `model.trace.summary` | `footprint_performance.csv` |
| Footprints per algorithm | `model.trace.good[i]`, `.best[i]` | `footprint_<algo>_good.csv` / `_best.csv` |
| Region where few algorithms are good | `model.trace.hard` — at most `perf.beta_threshold` of the portfolio, 55% by default, so not the all-fail region | — (`beta_easy.csv` gives the easy/hard split per instance) |
| Every projection attempt, and its score | `model.pilot.alpha` / `.perf` | — |
| New instances projected into this space | `space.explore(metadata)` returns them — projecting does not alter `model` | — |

## Figures

Figures written by `model.save_graphs(directory)`:

| File | Shows |
|---|---|
| `distribution_feature_<name>.png` | One feature's values across the picture |
| `distribution_performance_global_normalized_<algo>.png` | Performance on one shared scale across algorithms |
| `distribution_performance_individual_normalized_<algo>.png` | Performance rescaled per algorithm |
| `binary_performance_<algo>.png` | Where that algorithm is good |
| `binary_svm_<algo>.png` | Where the selector *predicts* it is good |
| `footprint_<algo>.png` | Its footprint against its actual good instances |
| `distribution_number_good_algos.png` | How many algorithms succeed per instance — the hard/easy map |
| `distribution_beta_score.png` | Hard/easy as a yes/no split |
| `distribution_portfolio.png` | Which algorithm is actually best per instance |
| `distribution_svm_portfolio.png` | Which algorithm the selector picks — drawn from `selection0`, so blank where it abstained |
| `distribution_sources.png` | Instance sources |

Interactively, `instancespace.plotting` has `plot_sources(model)`,
`plot_portfolio(model)`, `plot_good(model, algo)` and
`plot_footprint(model, algo)`. `plot_good` colours instances by the
selector's *prediction*, not by the actual labels, so it matches
`binary_svm_<algo>.png` rather than `binary_performance_<algo>.png`.
There is no boundary plot; draw one from `bounds_prunned.csv`.
