# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Mario Andrés Muñoz
# ruff: noqa: INP001
"""Run the feature-proposal checks over a set of candidate features.

    python evaluate.py --features proposed.csv --performance perf.csv \
        [--existing current.csv] [--objective min] [--good rel:0.05] \
        [--rho 0.1] [--pval 0.05] [--K 6] [--seed 0] [--max-iter 1000] \
        [--replicates 100] [--no-preproc] [--no-bound] [--no-norm]

CSV shape: first column is the instance id; any further non-numeric column is
ignored; every numeric column is a feature (or, in the performance file, an
algorithm). Ids must match across files. A feature_ or algo_ prefix is dropped
from the names, as instancespace/data/metadata.py drops it.

The correlation check reproduces SIFTED's own filter, which is what decides
whether a candidate survives selection, so it runs Pearson on PRELIM-processed
values and takes its thresholds from the toolkit's own defaults. Against a built space,
read that space's sifted (rho, pval, k, seed, max_iter, replicates), auto.preproc,
bound.flag and norm.flag options and pass them here instead of trusting the
defaults -- the run may have set them differently.

To audit a feature set rather than screen candidates against one, pass the set
itself as --features and leave --existing off. The degeneracy, correlation and
clustering reports then describe that set.
"""

import argparse
import csv
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy import stats

NAN_THRESHOLD = (
    0.20  # prelim.nan_threshold; preprocessing drops a column at or above it
)
IQR_MULTIPLIER = 5.0  # prelim.iqr_multiplier
MAX_ITER = 1000  # sifted.max_iter
REPLICATES = 100  # sifted.replicates
SIFTED_MIN_FEATS = 3  # SiftedStage.MIN_FEAT_REQUIRED: at or below it, no filter
CV_FOLDS = 5  # folds for the incremental-value check

_LAMBDA_ZERO = 1e-10  # a Box-Cox lambda this small is the log transform
_MIN_ROWS = 3  # fewest observed rows a column needs to be transformed or correlated
_MIN_DISTINCT = 2  # fewest distinct values a column or label needs to correlate
_MIN_QUAD_ROWS = 10  # fewest rows, and distinct x values, for the quadratic fit
_MIN_QUAD_LEVELS = 3
_NEAR_CONSTANT = 0.90  # share of rows at the modal value that earns a WARN


def lab(name: str, w: int = 28) -> str:
    """Feature names run long; keep the tail, which is what distinguishes them."""
    return name if len(name) <= w else ".." + name[-(w - 2) :]


def drop_prefix(names: list[str], prefix: str) -> list[str]:
    """Drop a feature_ / algo_ prefix, ignoring case, as metadata.py does."""
    n = len(prefix)
    return [
        c[n:] if c.casefold().startswith(prefix) and len(c) > n else c for c in names
    ]


def read_csv(path: str) -> tuple[list[str], list[str], NDArray[np.float64]]:
    """Read an id column plus every numeric column, as an id list, names, matrix."""
    rows: list[dict[str, str]] = []
    empty: list[int] = []
    with Path(path).open() as fh:
        reader = csv.DictReader(fh)
        for r in reader:
            if any((v or "").strip() for k, v in r.items() if k is not None):
                rows.append(r)
            else:
                empty.append(reader.line_num)
    # A line of nothing but delimiters, as spreadsheets export below the data,
    # is read by the package as an instance with no name and every value
    # missing, so say so rather than skip it.
    if empty:
        sys.exit(
            f"{path}: line(s) {', '.join(map(str, empty[:5]))} have every cell "
            "empty. pyInstanceSpace reads such a line as an instance with no "
            "name and every value missing. Delete those lines.",
        )
    if not rows:
        sys.exit(f"{path}: empty")
    cols = list(rows[0])
    idcol = cols[0]
    num: list[str] = []
    for c in cols[1:]:
        try:
            [float(r[c] or "nan") for r in rows]
            num.append(c)
        except ValueError:
            pass
    ids = [r[idcol] for r in rows]
    x = np.array([[float(r[c] or "nan") for c in num] for r in rows], float)
    return ids, num, x


def align(
    ids_a: Sequence[str],
    ids_b: Sequence[str],
    x_b: NDArray[np.float64],
    what: str,
) -> NDArray[np.float64]:
    """Reorder the rows of x_b, keyed by ids_b, into the order of ids_a."""
    pos = {i: k for k, i in enumerate(ids_b)}
    missing = [i for i in ids_a if i not in pos]
    if missing:
        sys.exit(f"{what}: {len(missing)} ids absent, e.g. {missing[:3]}")
    return np.asarray(x_b[[pos[i] for i in ids_a]], dtype=float)


def boxcox(x: NDArray[np.float64], lam: float) -> NDArray[np.float64]:
    """PRELIM's Box-Cox application (stages/prelim.py, `apply_boxcox_zscore`)."""
    out = np.log(x) if abs(lam) < _LAMBDA_ZERO else np.expm1(lam * np.log(x)) / lam
    return np.asarray(out, dtype=float)


def boxcox_fit(x: NDArray[np.float64]) -> float:
    """Maximum-likelihood lambda on positive values; 1 for a constant sample."""
    if np.allclose(x, x[0]):
        return 1.0
    return float(stats.boxcox_normmax(x, method="mle"))


def zscore(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """Standardise with the sample standard deviation, as PRELIM does."""
    mu, sigma = np.mean(x), np.std(x, ddof=1)
    return np.asarray((x - mu) / (sigma if sigma else 1.0), dtype=float)


def prelim_features(
    x: NDArray[np.float64],
    *,
    bound: bool = True,
    norm: bool = True,
) -> NDArray[np.float64]:
    """Process feature columns the way PRELIM does.

    PRELIM's feature path: bound at median +/- 5*IQR, shift each column to a
    minimum of 1, Box-Cox, z-score. NaNs are left in place throughout. bound and
    norm are auto.preproc and bound.flag, and auto.preproc and norm.flag.
    """
    if bound:
        med = np.nanmedian(x, 0)
        iqr = stats.iqr(x, axis=0, interpolation="midpoint", nan_policy="omit")
        x = np.clip(x, med - IQR_MULTIPLIER * iqr, med + IQR_MULTIPLIER * iqr)
    if not norm:
        return x
    x = x - np.nanmin(x, 0) + 1.0
    out = np.full_like(x, np.nan)
    for j in range(x.shape[1]):
        ok = ~np.isnan(x[:, j])
        if ok.sum() < _MIN_ROWS:
            continue
        out[ok, j] = zscore(boxcox(x[ok, j], boxcox_fit(x[ok, j])))
    return out


def prelim_performance(
    y_perf: NDArray[np.float64],
    *,
    norm: bool = True,
) -> NDArray[np.float64]:
    """Process performance columns the way PRELIM does.

    PRELIM's performance path. The shift is one global minimum over the whole
    matrix, not one per algorithm, and it adds eps rather than 1. With norm off
    (auto.preproc or norm.flag false) PRELIM leaves performance as it is.
    """
    if not norm:
        return y_perf
    y_perf = (y_perf - np.nanmin(y_perf)) + np.finfo(float).eps
    out = np.full_like(y_perf, np.nan)
    for k in range(y_perf.shape[1]):
        ok = ~np.isnan(y_perf[:, k])
        if ok.sum() < _MIN_ROWS:
            continue
        out[ok, k] = zscore(boxcox(y_perf[ok, k], boxcox_fit(y_perf[ok, k])))
    return out


def quad_fit(x: NDArray[np.float64], y: NDArray[np.float64]) -> tuple[float, float]:
    """Multiple R for y ~ 1 + x + x^2 and its F-test p, pairwise-complete.

    Pearson scores a U-shape near zero, so a feature that predicts performance
    on both sides of a turning point fails the correlation check at nothing.
    This is what finds those before they are discarded in silence.
    """
    ok = ~np.isnan(x) & ~np.isnan(y)
    if ok.sum() < _MIN_QUAD_ROWS or len(np.unique(x[ok])) < _MIN_QUAD_LEVELS:
        return 0.0, 1.0
    xs, ys = x[ok], y[ok]
    if np.allclose(ys, ys[0]):
        return 0.0, 1.0
    design = np.column_stack([np.ones(xs.size), xs, xs**2])
    beta = np.linalg.lstsq(design, ys, rcond=None)[0]
    sstot = float(((ys - ys.mean()) ** 2).sum())
    if sstot <= 0:
        return 0.0, 1.0
    r2 = max(0.0, 1.0 - float(((ys - design @ beta) ** 2).sum()) / sstot)
    dfres = xs.size - 3
    if dfres <= 0:
        return 0.0, 1.0
    if r2 >= 1.0:
        return 1.0, 0.0
    f = (r2 / 2.0) / ((1.0 - r2) / dfres)
    return float(np.sqrt(r2)), float(stats.f.sf(f, 2, dfres))


def pearson_pairwise(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> tuple[float, float]:
    """Pearson over pairwise-complete rows: drop a row if either value is missing."""
    ok = ~np.isnan(x) & ~np.isnan(y)
    if (
        ok.sum() < _MIN_ROWS
        or np.allclose(x[ok], x[ok][0])
        or np.allclose(y[ok], y[ok][0])
    ):
        return 0.0, 1.0
    r, p = stats.pearsonr(x[ok], y[ok])
    return (0.0, 1.0) if np.isnan(r) else (float(r), float(p))


def sifted_filter(
    x: NDArray[np.float64],
    y: NDArray[np.float64],
    rho: float,
    pval: float,
) -> NDArray[np.intp]:
    """Columns of x that SIFTED's correlation filter keeps against y.

    stages/sifted.py, `SiftedStage.select_features_by_performance`: a
    correlation that is not significant counts as zero, and a column is kept if
    it clears rho for some algorithm or is the one most correlated with it. With
    3 or fewer columns SIFTED skips the filter and keeps them all.
    """
    nf = x.shape[1]
    if nf <= SIFTED_MIN_FEATS:
        return np.arange(nf)
    r = np.zeros((nf, y.shape[1]))
    for j in range(nf):
        for k in range(y.shape[1]):
            rr, pp = pearson_pairwise(x[:, j], y[:, k])
            r[j, k] = abs(rr) if pp <= pval else 0.0
    keep = (r >= rho).any(1)
    keep[np.argsort(-r, axis=0)[0]] = True
    return np.flatnonzero(keep)


def cv_gain(
    x_e: NDArray[np.float64],
    x_pool: NDArray[np.float64],
    y_proc: NDArray[np.float64],
    y: NDArray[np.float64],
    rho: float,
    pval: float,
) -> tuple[float, float]:
    """Mean CV ROC AUC for one algorithm's labels y, without and with candidates.

    An L2 logistic regression on the existing set, and on the existing set plus
    the candidates SIFTED's filter keeps. The filter runs inside each fold on the
    training instances only, so the held-out outcomes never take part in
    choosing the inputs. Folds are stratified and deterministic: each class's
    instances are dealt round-robin in file order.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    fold = np.zeros(y.size, int)
    for cls in (0, 1):
        idx = np.flatnonzero(y == cls)
        fold[idx] = np.arange(idx.size) % CV_FOLDS
    n_e = x_e.shape[1]
    auc_e: list[float] = []
    auc_c: list[float] = []
    for f in range(CV_FOLDS):
        tr, te = fold != f, fold == f
        sel = sifted_filter(np.hstack([x_e[tr], x_pool[tr]]), y_proc[tr], rho, pval)
        if sel.size <= 1:
            sel = sel[:0]  # SIFTED stops with one feature left; add nothing
        x_c = np.hstack([x_e, x_pool[:, sel[sel >= n_e] - n_e]])
        for x, out in ((x_e, auc_e), (x_c, auc_c)):
            model = LogisticRegression(max_iter=5000).fit(x[tr], y[tr])
            out.append(float(roc_auc_score(y[te], model.decision_function(x[te]))))
    return float(np.mean(auc_e)), float(np.mean(auc_c))


def sifted_clusters(
    mat: NDArray[np.float64],
    k: int,
    seed: int,
    max_iter: int = MAX_ITER,
    replicates: int = REPLICATES,
) -> NDArray[np.intp]:
    """Group the columns of mat the way SIFTED does.

    The same z-scored KMeans as select_features_by_clustering, with the same
    settings and the same random state. SIFTED's generator has already drawn
    once for each cluster count evaluate_cluster tries, 3 to n - 1, before it
    draws the one used here (stages/sifted.py, `SiftedStage._sifted`). Every
    column is complete by now: one with a missing value failed the degeneracy
    check.
    """
    from sklearn.cluster import KMeans

    std = mat.std(0, keepdims=True)
    z = ((mat - mat.mean(0, keepdims=True)) / np.where(std == 0, 1.0, std)).T
    rng = np.random.default_rng(seed)
    for _ in range(3, mat.shape[1]):
        rng.integers(1000)
    km = KMeans(
        n_clusters=k,
        max_iter=max_iter,
        n_init=replicates,
        random_state=rng.integers(1000),
    )
    return np.asarray(km.fit_predict(z))


def main() -> None:  # noqa: PLR0912
    """Run every check and print the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True, help="candidate features CSV")
    ap.add_argument("--performance", required=True)
    ap.add_argument(
        "--existing",
        help="feature set already in use (enables the overlap columns)",
    )
    ap.add_argument(
        "--objective",
        choices=["min", "max"],
        default="min",
        help="min = perf.max_perf false, the default",
    )
    ap.add_argument(
        "--good",
        default="abs:0.2",
        help="abs:<threshold> or rel:<epsilon>; mirrors perf.abs_perf + "
        "perf.epsilon, and defaults to pyInstanceSpace's abs:0.2",
    )
    ap.add_argument(
        "--rho",
        type=float,
        default=0.10,
        help="sifted.rho: minimum |correlation| to keep",
    )
    ap.add_argument(
        "--pval",
        type=float,
        default=0.05,
        help="sifted.pval: significance level for that correlation",
    )
    ap.add_argument(
        "--K",
        type=int,
        default=6,
        help="sifted.k: how many clusters SIFTED forms "
        "(default 6, from instancespace/data/default_options.py)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=0,
        help="sifted.seed, or general.seed where that is unset: the seed SIFTED "
        "clusters with",
    )
    ap.add_argument(
        "--max-iter",
        type=int,
        default=MAX_ITER,
        help=f"sifted.max_iter: k-means iterations (default {MAX_ITER})",
    )
    ap.add_argument(
        "--replicates",
        type=int,
        default=REPLICATES,
        help=f"sifted.replicates: k-means replicates (default {REPLICATES})",
    )
    for flag, what in (
        ("preproc", "auto.preproc: run PRELIM's feature processing at all"),
        ("bound", "bound.flag: clip features at median +/- 5*IQR"),
        ("norm", "norm.flag: Box-Cox and z-score features and performance"),
    ):
        ap.add_argument(
            f"--{flag}",
            action=argparse.BooleanOptionalAction,
            default=True,
            help=f"{what} (default on, from instancespace/data/default_options.py)",
        )
    a = ap.parse_args()
    # PRELIM bounds and normalises only when it pre-processes at all, so a zero
    # IQR is fatal only then
    # (stages/prelim.py, `prelim_opts.preproc and prelim_opts.bound`).
    bounding = a.preproc and a.bound
    normalising = a.preproc and a.norm

    ids, names, feat_raw = read_csv(a.features)
    pids, algos, perf_raw = read_csv(a.performance)
    names = drop_prefix(names, "feature_")
    algos = drop_prefix(algos, "algo_")
    perf_raw = align(ids, pids, perf_raw, a.performance)
    n, m = feat_raw.shape
    n_algos = len(algos)

    # ---- the good/bad rule, and the target SIFTED would correlate against ----
    try:
        kind, val_text = a.good.split(":")
        val = float(val_text)
        assert kind in ("abs", "rel")
    except (ValueError, AssertionError):
        sys.exit("--good must be abs:<threshold> or rel:<epsilon>")

    filler = np.inf if a.objective == "min" else -np.inf
    y_aux = np.where(np.isnan(perf_raw), filler, perf_raw)
    y_best = (y_aux.min(1) if a.objective == "min" else y_aux.max(1))[:, None]
    denom = np.where(y_best == 0, np.finfo(float).eps, y_best)
    y_nz = np.where(perf_raw == 0, np.finfo(float).eps, perf_raw)
    deficit = (y_nz / denom - 1.0) if a.objective == "min" else (1.0 - y_nz / denom)

    if kind == "abs":
        y_perf = perf_raw.copy()
        y_bin = (y_aux <= val) if a.objective == "min" else (y_aux >= val)
    else:
        y_perf = deficit
        y_bin = deficit <= val
    y_bin = y_bin.astype(float)

    print(f"n = {n} instances, {m} candidate features, {n_algos} algorithms")
    print(
        f"good rule: {kind} {val:g}, objective {a.objective}; "
        f"the correlation target is the "
        f"{'raw performance' if kind == 'abs' else 'deficit from the best'}",
    )
    print(
        f"preprocessing: auto {str(a.preproc).lower()}, bound "
        f"{str(a.bound).lower()}, norm {str(a.norm).lower()}",
    )
    print(
        "  good rate: "
        + ", ".join(f"{c} {y_bin[:, k].mean():.0%}" for k, c in enumerate(algos)),
    )
    dead = (y_bin.sum(1) == 0).mean()
    print(
        f"  instances no algorithm is good on: {dead:.0%}"
        + ("  <- these are ties in the deficit target" if kind == "rel" else "")
        + "\n",
    )

    # The build removes an algorithm that is good on no instance before PRELIM
    # normalises anything, so it is not in the matrix SIFTED correlates against.
    # Leave it out here too
    # (stages/prelim.py, "Removing algorithms with no good training instances").
    never = y_bin.sum(0) == 0
    if never.all():
        sys.exit(
            "no algorithm is good on any instance under this rule, so the build "
            "would have no portfolio left",
        )
    if never.any():
        gone = [c for c, k in zip(algos, never) if k]
        print(
            "  never good, so the build removes them before anything else runs: "
            + ", ".join(gone)
            + ". They are left out below.\n",
        )
        y_perf, y_bin = y_perf[:, ~never], y_bin[:, ~never]
        algos = [c for c, k in zip(algos, never) if not k]
        n_algos = len(algos)

    # ---- reject 1: degeneracy -----------------------------------------------
    print("== reject 1: degeneracy ==")
    print(
        f"{'feature':28s} {'distinct':>8s} {'mode':>6s} {'missing':>8s} "
        f"{'minority':>9s}",
    )
    alive = np.ones(m, bool)
    incomplete = np.zeros(m, bool)
    for j, f in enumerate(names):
        v = feat_raw[:, j]
        obs = v[~np.isnan(v)]
        k = len(np.unique(obs))
        _, counts = np.unique(obs, return_counts=True)
        mode = counts.max() / len(obs) if len(obs) else 1.0
        nan = np.isnan(v).mean()
        iqr0 = len(obs) and stats.iqr(obs, interpolation="midpoint") == 0
        note, minority = "", "        -"
        # In the order the package meets them: an infinite value refuses the
        # whole file on loading, then preprocessing drops a column at or above
        # the missing cut, and only then does a constant or a gap matter.
        if np.isinf(v).any():
            alive[j] = False
            incomplete[j] = True
            bad = np.flatnonzero(np.isinf(v))
            eg = ", ".join(ids[i] for i in bad[:3])
            note = (
                f"  FAIL {len(bad)} infinite, so the metadata will not load, e.g. {eg}"
            )
        elif nan >= NAN_THRESHOLD:
            alive[j] = False
            note = f"  FAIL missing >= {NAN_THRESHOLD:.0%}, preprocessing would drop it"
        elif k <= 1:
            alive[j] = False
            note = "  FAIL constant"
        elif np.isnan(v).any():
            # Below the cut preprocessing keeps the column, and the gap reaches
            # SIFTED: the build stops if the column gets past its filter.
            alive[j] = False
            incomplete[j] = True
            bad = np.flatnonzero(np.isnan(v))
            eg = ", ".join(ids[i] for i in bad[:3])
            note = f"  FAIL {len(bad)} missing, the build may stop, e.g. {eg}"
        elif iqr0 and bounding:
            alive[j] = False
            minority = f"{len(obs) - counts.max():9d}"
            note = "  FAIL zero IQR, PRELIM's bounding collapses it to a constant"
        elif mode >= _NEAR_CONSTANT:
            minority = f"{len(obs) - counts.max():9d}"
            note = (
                f"  WARN near-constant, {len(obs) - counts.max()} rows carry the signal"
            )
        print(f"{lab(f):28s} {k:8d} {mode:6.2f} {nan:8.2f} {minority}{note}")
    print(
        f"  {alive.sum()}/{m} pass. A WARN passes through to the next check; all it "
        "costs is\n  sample size, since the correlation rests on the minority rows "
        "alone.",
    )
    if incomplete.any():
        print(
            f"  A column missing on fewer rows than the {NAN_THRESHOLD:.0%} cut is "
            "worse off than one above it.\n"
            "  Preprocessing keeps it, but training features must be complete\n"
            "  (docs_site/src/metadata-format.md) and nothing checks it. If\n"
            "  SIFTED's correlation filter drops the column the gap never matters;\n"
            "  if not, the build stops at SIFTED's KMeans, in PILOT or in PYTHIA.\n"
            "  An infinite value is rejected on loading. Fill those values in, or\n"
            "  redefine the feature so every instance has one.",
        )
    if bounding:
        print(
            "  A zero IQR is different and is fatal as the pipeline is configured: "
            "the middle 50%\n  of the column is a single value, so median +/- 5*IQR "
            "has zero width and PRELIM's\n  bounding step (`PrelimStage._bound`) "
            "clips every row to that value. SIFTED then\n  sees a constant column, "
            "scores it 0 in its correlation filter\n"
            "  (`SiftedStage.select_features_by_performance`) and drops it. Any "
            "binary\n  column whose minority is under a quarter of the rows "
            "lands here. "
            "To keep\n  such a feature, set bound.flag false, or redefine it so "
            "the middle 50% is\n  not one value.\n",
        )
    else:
        print(
            "  Bounding is off, so a zero IQR is not fatal here: PRELIM leaves the "
            "column as it is.\n",
        )

    # ---- reject 2: SIFTED's correlation filter ------------------------------
    # A column that failed above for an infinite value is still shown below; as
    # a gap, not as inf, which the Box-Cox fit cannot take.
    feat_raw[np.isinf(feat_raw)] = np.nan
    feat = prelim_features(feat_raw, bound=bounding, norm=normalising)
    y_proc = prelim_performance(y_perf, norm=normalising)
    r_mat = np.zeros((m, n_algos))
    p_mat = np.ones((m, n_algos))
    for j in range(m):
        for k in range(n_algos):
            r_mat[j, k], p_mat[j, k] = pearson_pairwise(feat[:, j], y_proc[:, k])

    # The existing set is read here, before the correlation check, because SIFTED
    # ranks every feature in the build together (see below).
    exist: NDArray[np.float64] | None = None
    enames: list[str] = []
    if a.existing:
        eids, enames, exist_raw = read_csv(a.existing)
        enames = drop_prefix(enames, "feature_")
        exist_raw = align(ids, eids, exist_raw, a.existing)
        # Preprocessing drops an existing column at or above the cut, and the build
        # fails on one with any other gap, so neither reaches SIFTED. Leave both out.
        dropped = np.isnan(exist_raw).mean(0) >= NAN_THRESHOLD
        stops = ~dropped & ~np.isfinite(exist_raw).all(0)
        if dropped.any():
            print(
                f"  existing features preprocessing would drop (>= {NAN_THRESHOLD:.0%} "
                "missing), left out: "
                + ", ".join(e for e, k in zip(enames, dropped) if k),
            )
        if stops.any():
            print(
                "  existing features with missing or infinite values, left out. As "
                "they stand\n  the build may stop on them: "
                + ", ".join(e for e, k in zip(enames, stops) if k),
            )
        keep = ~(dropped | stops)
        if not keep.any():
            sys.exit(f"{a.existing}: no existing feature is complete enough to compare")
        enames = [e for e, k in zip(enames, keep) if k]
        exist = prelim_features(exist_raw[:, keep], bound=bounding, norm=normalising)
        r_e = np.zeros((exist.shape[1], n_algos))
        p_e = np.ones((exist.shape[1], n_algos))
        for k in range(exist.shape[1]):
            for col in range(n_algos):
                r_e[k, col], p_e[k, col] = pearson_pairwise(exist[:, k], y_proc[:, col])
    else:
        r_e = np.zeros((0, n_algos))
        p_e = np.ones((0, n_algos))

    # SIFTED keeps any feature that clears the floor for some algorithm, and also,
    # whatever its value, the one feature most correlated with each algorithm --
    # ranked across every feature in the build, the existing set first, then the
    # candidates. A correlation that is not significant counts as zero, and ties
    # are broken by the same argsort SIFTED uses (stages/sifted.py). A candidate
    # that failed the degeneracy check takes no part.
    r_cand = np.abs(r_mat)
    r_cand[p_mat > a.pval] = 0
    r_cand[~alive, :] = -np.inf
    r_exist = np.abs(r_e)
    r_exist[p_e > a.pval] = 0
    n_e = r_exist.shape[0]
    top_row = np.argsort(-np.vstack([r_exist, r_cand]), axis=0)[0]
    top_cand = np.zeros(m, bool)
    top_cand[top_row[top_row >= n_e] - n_e] = True
    top_exist = np.zeros(n_e, bool)
    top_exist[top_row[top_row < n_e]] = True
    # Preprocessing stops a build with fewer than 3 features
    # (stages/preprocessing.py, `validate_viable_dimensions`). With 3 SIFTED
    # skips the filter and keeps every one, and a filter that leaves 1 stops the
    # build (`SiftedStage._sifted`, `MIN_FEAT_REQUIRED`, `NotEnoughFeatureError`).
    n_tot = n_e + int(alive.sum())
    no_filter = n_tot <= SIFTED_MIN_FEATS

    print(
        f"== reject 2: Pearson on processed values, |rho| >= {a.rho} at p <= {a.pval} "
        "==",
    )
    print(
        "this is SIFTED's correlation filter "
        "(`SiftedStage.select_features_by_performance`) --\n"
        "same target, same transform, same thresholds, no correction",
    )
    print(
        f"{'feature':28s} "
        + " ".join(f"{c[:9]:>10s}" for c in algos)
        + f" {'spread':>7s}",
    )
    passes = np.zeros(m, bool)
    for j, f in enumerate(names):
        hits = [
            abs(r_mat[j, k]) >= a.rho and p_mat[j, k] <= a.pval for k in range(n_algos)
        ]
        passes[j] = alive[j] and (no_filter or any(hits) or top_cand[j])
        cells = [f"{r_mat[j,k]:+9.3f}{'*' if hits[k] else ' '}" for k in range(n_algos)]
        print(
            f"{lab(f):28s} "
            + " ".join(cells)
            + f" {r_mat[j].max() - r_mat[j].min():7.3f}"
            + (
                "  drop"
                if not passes[j]
                else "" if any(hits) else "  kept" if no_filter else "  top"
            ),
        )
    print(
        f"  {passes.sum()}/{m} pass. '*' marks an algorithm this feature clears the "
        "floor on;\n  spread is the range across the portfolio, high meaning the "
        "feature separates\n  algorithms rather than only tracking difficulty.",
    )
    if no_filter:
        print(
            "  With 3 or fewer features in all, SIFTED skips its correlation filter "
            "and\n  keeps every one; 'kept' marks a candidate that clears the floor "
            "nowhere.",
        )
    else:
        print(
            "  The floor is sufficient, not necessary. A candidate marked 'top' clears "
            "it\n  nowhere, but is the feature most correlated with some algorithm "
            "across the\n  whole set, existing features included, and SIFTED keeps "
            "that one whatever\n  its value.",
        )
    keep_exist = np.array(
        [
            no_filter
            or top_exist[k]
            or any(
                abs(r_e[k, c]) >= a.rho and p_e[k, c] <= a.pval for c in range(n_algos)
            )
            for k in range(n_e)
        ],
        dtype=bool,
    )
    if n_tot < SIFTED_MIN_FEATS:
        sys.exit(
            f"only {n_tot} usable feature(s) in all, and preprocessing stops a build "
            f"with fewer than {SIFTED_MIN_FEATS}",
        )
    if int(keep_exist.sum() + passes.sum()) <= 1:
        sys.exit(
            "SIFTED would be left with a single feature, and the build stops there "
            "(NotEnoughFeatureError)",
        )

    curved = []
    for j in range(m):
        if passes[j] or not alive[j]:
            continue
        for k in range(n_algos):
            if abs(r_mat[j, k]) >= a.rho and p_mat[j, k] <= a.pval:
                continue
            rq, pq = quad_fit(feat[:, j], y_proc[:, k])
            if rq >= a.rho and pq <= a.pval and rq > abs(r_mat[j, k]):
                curved.append((j, k, rq))
    if curved:
        print(
            "\n  NON-MONOTONE SIGNAL in candidates the check above drops. A quadratic "
            "reaches\n  the same floor where Pearson does not, so the relationship is "
            "real and runs\n  both ways around a turning point:",
        )
        for j, k, rq in sorted(curved, key=lambda t: -t[2]):
            print(
                f"    {lab(names[j]):28s} {lab(algos[k], 20):20s} "
                f"Pearson {r_mat[j, k]:+.3f}, quadratic R {rq:.3f}",
            )
        print(
            "  The pipeline is Pearson throughout, so it will not find these as they\n"
            "  stand. Redefine the feature so the relationship runs one way -- the "
            "distance\n  from the turning point rather than the raw value -- and run "
            "it "
            "again.",
        )
    print()
    if passes.sum() == 0:
        sys.exit("nothing survives the correlation check")

    survivors = [names[j] for j in np.where(passes)[0]]

    # ---- rank ---------------------------------------------------------------
    rb_mat = np.zeros((m, n_algos))
    for j in range(m):
        for k in range(n_algos):
            ok = ~np.isnan(feat_raw[:, j])
            if (
                ok.sum() < _MIN_ROWS
                or len(np.unique(y_bin[ok, k])) < _MIN_DISTINCT
                or len(np.unique(feat_raw[ok, j])) < _MIN_DISTINCT
            ):
                continue
            r = stats.pointbiserialr(y_bin[ok, k], feat_raw[ok, j])[0]
            rb_mat[j, k] = 0.0 if np.isnan(r) else r

    overlap: dict[str, tuple[float, str]] | None = None
    if exist is not None:
        overlap = {
            f: max(
                (
                    abs(pearson_pairwise(feat[:, names.index(f)], exist[:, k])[0]),
                    enames[k],
                )
                for k in range(exist.shape[1])
            )
            for f in survivors
        }

    print("== rank: point-biserial against the binary label, per algorithm ==")
    print("what PYTHIA predicts and TRACE draws footprints from, so it can order the")
    print("survivors differently from the check above")
    print(
        f"{'feature':28s} "
        + " ".join(f"{c[:9]:>10s}" for c in algos)
        + f" {'spread':>7s}",
    )
    for j in sorted(
        (names.index(f) for f in survivors),
        key=lambda j: -np.abs(rb_mat[j]).max(),
    ):
        print(
            f"{lab(names[j]):28s} "
            + " ".join(f"{rb_mat[j, k]:+10.3f}" for k in range(n_algos))
            + f" {rb_mat[j].max() - rb_mat[j].min():7.3f}",
        )
    print()

    if overlap is not None:
        print(f"== rank: overlap with {len(enames)} existing features ==")
        print(
            "whether the set already measures this. A duplicate does no harm, since "
            "SIFTED\nclusters the two and keeps one, but it buys nothing either",
        )
        print(f"{'feature':28s} {'max|r|':>7s}  {'nearest existing':28s}")
        for f in sorted(survivors, key=lambda f: -overlap[f][0]):
            r_near, c = overlap[f]
            print(f"{lab(f):28s} {r_near:7.3f}  {lab(c):28s}")
        print()

    pool = [(names[j], feat[:, j], "candidate") for j in np.where(passes)[0]]
    n_left_out = 0
    if exist is not None:
        # SIFTED clusters only what its correlation filter keeps, so an existing
        # feature that would not pass it is not in the pool either.
        for k in range(exist.shape[1]):
            if keep_exist[k]:
                pool.append((enames[k], exist[:, k], "existing"))
            else:
                n_left_out += 1
    print("== rank: the clusters SIFTED would form ==")
    if n_left_out:
        print(
            f"  {n_left_out} existing feature(s) left out: they would not pass "
            "SIFTED's correlation filter.",
        )
    if len(pool) <= max(a.K, 3):
        print(
            f"  {len(pool)} column{'s' if len(pool) != 1 else ''} is not more than "
            f"K = {a.K}, so SIFTED skips the clustering\n  and keeps all of them\n  "
            '(`SiftedStage._sifted`, "There are less features than clusters").\n',
        )
    else:

        def tag(t: str) -> str:
            return "" if t == "candidate" or not a.existing else " (existing)"

        try:
            grp = sifted_clusters(
                np.column_stack([c[1] for c in pool]),
                a.K,
                a.seed,
                a.max_iter,
                a.replicates,
            )
        except ImportError:
            print("  (scikit-learn absent; skipping the clustering)\n")
        else:
            print(
                "  k-means on correlation distance into sifted.k clusters, the way "
                "SIFTED\n  groups features "
                "(`SiftedStage.select_features_by_clustering`). It then keeps\n  "
                "exactly one column from each "
                "(`SiftedStage._find_best_combination`), so columns\n  "
                "sharing a cluster are competing and all but one of them will be "
                "dropped\n  whatever you "
                "add to the set.",
            )
            for g in range(a.K):
                members = [pool[i] for i in np.where(grp == g)[0]]
                if not members:
                    continue
                print(
                    f"    cluster {g + 1}: "
                    + ", ".join(lab(nm, 24) + tag(kind) for nm, _, kind in members),
                )
            print(
                f"  {len(pool)} columns in {len(set(grp))} clusters, so the set comes "
                "out "
                f"of selection\n  at {len(set(grp))} columns however many go in.\n",
            )

    if exist is not None:
        try:
            import sklearn  # noqa: F401
        except ImportError:
            print("  (scikit-learn absent; skipping incremental value)\n")
            return
        x_pool = feat[:, alive]
        print(
            f"== rank: incremental value, {CV_FOLDS}-fold CV AUC, existing vs "
            "existing + survivors ==",
        )
        print(
            "SIFTED's filter picks the survivors again inside each fold, from the "
            "training\ninstances only, so the held-out outcomes never choose the "
            "inputs they are\nscored on. PRELIM's processing is fitted once on all "
            "the instances; it uses no\ngood/bad labels.",
        )
        print(
            f"{'algorithm':16s} {'existing':>9s} {'+survivors':>11s} {'gain':>8s} "
            f"{'headroom':>9s}",
        )
        for k, c in enumerate(algos):
            y = y_bin[:, k]
            n_minority = int(min(y.sum(), len(y) - y.sum()))
            if len(np.unique(y)) < _MIN_DISTINCT:
                print(f"{lab(c, 16):16s}  single class, skipped")
                continue
            if n_minority < CV_FOLDS:
                print(
                    f"{lab(c, 16):16s}  {n_minority} in the smaller class, too few for "
                    f"{CV_FOLDS}-fold, skipped",
                )
                continue
            s1, s2 = cv_gain(exist, x_pool, y_proc, y.astype(float), a.rho, a.pval)
            print(
                f"{lab(c, 16):16s} {s1:9.3f} {s2:11.3f} {s2 - s1:+8.3f} "
                f"{1.0 - s1:9.3f}",
            )
        print(
            "  read the gain against the headroom beside it: a small gain on an "
            "already-high\n  baseline is a ceiling effect, not evidence the candidates "
            "add nothing\n",
        )

    print("== rank: ordered ==")
    print(
        "on |rho| against the performance values, because that is what decides whether",
    )
    print(
        "SIFTED keeps the feature. 'on' names the algorithm each figure belongs to; "
        "the",
    )
    print(
        "two can be different algorithms, and either column can order the set its own",
    )
    print(
        "way. Discount a candidate whose overlap above is near 1 however high its rho "
        "--",
    )
    print("the order below does not apply that discount for you.")
    print(
        f"{'feature':28s} {'|rho| Y':>8s} {'on':11s} {'|r| y_bin':>9s} {'on':11s} "
        f"{'spread':>7s}",
    )
    for j in sorted(
        (names.index(f) for f in survivors),
        key=lambda j: -np.abs(r_mat[j]).max(),
    ):
        ky, kb = int(np.argmax(np.abs(r_mat[j]))), int(np.argmax(np.abs(rb_mat[j])))
        print(
            f"{lab(names[j]):28s} {np.abs(r_mat[j]).max():8.3f} "
            f"{lab(algos[ky], 11):11s} "
            f"{np.abs(rb_mat[j]).max():9.3f} {lab(algos[kb], 11):11s} "
            f"{r_mat[j].max() - r_mat[j].min():7.3f}",
        )

    # ---- yield --------------------------------------------------------------
    print("\n== yield ==")
    print(
        f"  {len(survivors)} of {m} candidates evaluated in this run survive both "
        "checks.",
    )
    print("  Report that against every candidate ever evaluated, not just this run's.")


if __name__ == "__main__":
    main()
