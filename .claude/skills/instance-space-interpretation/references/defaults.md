# Pipeline defaults

Any option a run did not set takes its default, whether it was left
out of `options.json` deliberately or simply never thought about. If
you have the model, you do not need this table for that run:
`model.opts` records the value every option actually took, defaults
included. Without the model, `options.json` tells you only the options
it names, and everything it leaves out took its default. That is the
case this table is for.

**This table is a snapshot, checked against the package on
2026-11-25.** The source of truth is
`instancespace/data/default_options.py`, one line per option. If a
conclusion depends on a default, check the value there. The file can be
older or newer than the version the user ran, so if you still cannot
see what their run used, ask them.

| Option | Default |
|---|---|
| `perf.max_perf` | false (minimise) |
| `perf.abs_perf` | true (absolute) |
| `perf.epsilon` | 0.20 |
| `perf.beta_threshold` | 0.55 |
| `prelim.nan_threshold` | 0.20 |
| `prelim.iqr_multiplier` | 5 |
| `sifted.rho` | 0.10 |
| `sifted.pval` | 0.05 |
| `sifted.k` | 6 |
| `cloister.max_features` | 20 |
| `pythia.classifier` | `svm` |
| `trace.method` | `legacy` |
| `trace.purity` | 0.55 under `legacy`, 0.60 under `trace3` |
| `trace.min_instances` | 4 (TRACE3 only) |
| `trace.min_area_frac` | 0.01 (TRACE3 only) |

`options.json` accepts the camelCase spellings of these keys too
(`MaxPerf`, `AbsPerf`, `K`, `maxFeatures` and so on).

**The skills also quote some of these values where an argument depends
on the number**, usually as "N by default". If the file changes,
update this table and its date, then search the skills for "by
default" and fix each copy. Watch for numbers written as words, such
as "come out as six".
