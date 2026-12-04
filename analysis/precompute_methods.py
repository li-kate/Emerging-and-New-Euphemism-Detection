"""Precompute change-point / flagging method scores for the analysis notebook.

This script does the slow part of the emerging-euphemism analysis so that
``emerging_analysis.ipynb`` can stay read-only and open quickly. It runs every
flagging method on every per-word time series and writes one tidy table,
``method_scores.parquet``, that the notebook consumes.

See ``ANALYSIS_PLAN.md`` for the design. Two properties matter most here:

1. **Incremental writing.** Each (granularity, signal, method) unit is written
   to the parquet and recorded in ``_done.json`` the moment it finishes. A run
   that is killed or times out leaves every finished unit on disk.

2. **Priority order.** The half-year pass is computed in full before the month
   pass starts, and the month pass is restricted to the hit signals (only the
   hit shards carry month labels). So a month pass that runs out of wall-clock
   time never costs the half-year results.

Source matrices (frequency, the three hit matrices, the cosine matrices) are
assumed to exist already; this script only reads them.

Methods
-------
Batch (need the whole series):   ``ols``, ``glm``, ``pelt_batch``
Streaming (observations arrive): ``cusum``, ``bocpd``, ``pelt_stream``

``pelt`` is the same ruptures L2 segmentation in both modes; ``pelt_stream``
re-fits as each observation is appended, mirroring ``cpd_cosine_stream.py``.

Output schema (``method_scores.parquet``), one row per scored word per unit:

  granularity  half_year | month
  signal       e.g. frequency, hit_logrank_bert, hit_rate_bert_k10, cosine_bert
  method       ols | glm | cusum | bocpd | pelt_batch | pelt_stream
  word         target word
  score        higher = more emerging (sign already oriented per signal)
  onset        detected onset period label, or "" if none
  flagged      bool, per the method's own threshold

Example
-------
    python analysis/precompute_methods.py --config analysis/precompute_config.json
    python analysis/precompute_methods.py            # uses built-in defaults
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import hashlib
import json
import logging
import math
import os
import re
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("precompute_methods")

# Flat/constant series make OLS and GLM divide by a zero variance, producing a
# NaN statistic that the methods already guard against (they return score 0).
# The underlying numpy/scipy RuntimeWarnings are expected and only spam the
# log over millions of words. We suppress them with a SCOPED context manager
# (``_quiet_numeric`` below) around the method bodies, NOT globally: a global
# seterr/filterwarnings would also hide warnings that signal real bugs (e.g. a
# NaN noise estimate silently dropping a word).


@contextlib.contextmanager
def _quiet_numeric():
    """Locally silence the expected divide/invalid warnings from flat series.

    Scoped so that warnings outside the numeric kernels (which may indicate
    genuine problems) are still raised/printed.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        old = np.seterr(divide="ignore", invalid="ignore")
        try:
            yield
        finally:
            np.seterr(**old)

# ---------------------------------------------------------------------------
# Optional heavy dependencies. Imported lazily so a missing one only disables
# the method that needs it, instead of aborting the whole run.
# ---------------------------------------------------------------------------
try:
    import ruptures as rpt
except Exception:  # pragma: no cover - environment dependent
    rpt = None

try:
    import statsmodels.api as sm
except Exception:  # pragma: no cover - environment dependent
    sm = None

try:
    from scipy import stats
    from scipy.stats import betabinom
except Exception:  # pragma: no cover - environment dependent
    stats = None
    betabinom = None


# Additive smoothing before the log rate, matching change_point_detection.py.
COUNT_PSEUDOCOUNT = 0.5
# k values stored in the hit shards (hit_matrix_core.KS).
HIT_KS = [5, 10, 15, 20, 50]
SHARD_SUFFIX = ".part.json"
_SHARD_MONTH = re.compile(r"RC_(\d{4})-(\d{2})$")


# ===========================================================================
# CONFIG
# ===========================================================================


@dataclass
class Config:
    """Paths and parameters. Override any field from a JSON config file."""

    # Where to write method_scores.parquet and _done.json. Defaults to a "runs"
    # folder next to this script, so it works regardless of the working dir.
    out_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")

    # Source matrices. Fill these with the real paths (see data_filepaths.txt).
    freq_dir: str = ""
    freq_stem: str = "freq"
    cosine_dir: str = ""  # holds cosine_similarity.npy + cosine_meta.json
    # signal name -> hit shard directory (the folder of *.part.json shards).
    # Only HIT-MATRIX shards (with a "cells" dict) belong here.
    hit_shard_dirs: dict = field(default_factory=dict)
    # Zhu temporal-detection shards are a DIFFERENT artifact (per-half-year
    # token MLM_score, no per-word cells), so they get their own loader.
    zhu_shard_dir: str = ""
    # Normalize each half-year's Zhu score_sum by its n_informative count, to
    # match the old notebook's "share" signal. False = raw score_sum ("score").
    zhu_normalize: bool = True

    # Which hit-rate k becomes the primary hit_rate signal.
    primary_k: int = 10

    # Array parallelization: words per shard. Each (granularity, signal,
    # method, word-shard) is one SLURM array task. Smaller -> more tasks, each
    # faster and finer-grained for resume. The frequency signal (~5M words) at
    # 10k/shard is ~540 shards per method.
    word_shard_size: int = 10000

    # SAMPLE run: restrict every signal to the union of words in these files
    # (a quick, targeted end-to-end test before the full ~5.4M-word run). Each
    # file is one word per line (lowercase; '#' comments and blanks ignored) OR
    # a UD-style JSON list of objects with a "word" field. When the list is
    # empty, the full vocabulary is used. A signal keeps only its own columns
    # that are in this set, so sharding/enumeration still work unchanged.
    # Duplicate words across files are unioned (scored once).
    sample_words_files: list = field(default_factory=list)
    # Optional: the negative-control file among sample_words_files. If set, a
    # word in it that also appears in any OTHER sample file (a positive) is
    # logged as a contradiction, since a "negative" that is really a euphemism
    # would poison the notebook's precision/recall.
    sample_negative_file: str = ""

    # Eligibility.
    # There is NO count-based or history-length eligibility filter in
    # precompute:
    #   * The artifacts already bake in a frequency floor (hit_matrix's
    #     cumulative-causal --min-freq), so we add no second count filter.
    #   * A "must appear in >= N half-years" rule would be look-ahead bias: it
    #     discards words that only just appeared, which are exactly the new
    #     euphemisms we want to catch. So each method self-limits instead
    #     (PELT returns None when the series is too short for a before/after).
    # A per-word count FILTER (max/mean/total count) is applied later in the
    # notebook, where it is instant and tunable; it never changes the scores.
    min_size: int = 3            # PELT minimum segment length (>=3 => 1.5 yr)
    pen_mult: float = 3.0        # PELT penalty = pen_mult * log(n)
    n_perm: int = 199            # permutation test iterations
    alpha: float = 0.05          # p-value cutoff for the PELT permutation test
    seed: int = 0

    # ---- Per-method flag thresholds (all configurable) ----------------
    # A word is "flagged" by a method when its statistic crosses the method's
    # threshold below. Change these in the config to tune sensitivity without
    # touching the code. The raw score is always stored regardless of the flag,
    # so the notebook can re-threshold afterwards too.
    flags: dict = field(default_factory=lambda: {
        "ols": {"p_value": None},        # one-sided t p-value cut (None => alpha)
        "glm": {"p_value": None},        # binomial trend one-sided t p-value cut
        "cusum": {"stat": 4.0},          # max CUSUM statistic cutoff
        "bocpd": {"prob": 0.5},          # P(change, run mean > pre mean) cutoff
        "pelt_batch": {"p_value": None,  # defaults to alpha when None
                       "min_shift": 0.0},
        "pelt_stream": {"p_value": None, "min_shift": 0.0},
        "novelty": {"min_count": 10.0},  # debut count to call a born word new
    })

    def flag(self, method: str, name: str, default):
        """Look up a flag threshold for ``method``; fall back to ``default``."""
        value = self.flags.get(method, {}).get(name, default)
        return default if value is None else value

    # Limit the vocabulary for a quick test run (None = all words).
    max_words: int | None = None
    # Recompute units even if their part file already exists (ignore resume).
    overwrite: bool = False

    @classmethod
    def load(cls, path: str | None) -> "Config":
        cfg = cls()
        if path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            for key, value in data.items():
                if key.startswith("_"):
                    continue  # doc/comment fields like _comment, _flags_comment
                if not hasattr(cfg, key):
                    logger.warning("Ignoring unknown config key %r", key)
                    continue
                # Merge flags per method so a partial override keeps the other
                # methods' defaults instead of replacing the whole dict.
                if key == "flags" and isinstance(value, dict):
                    for method, thresholds in value.items():
                        cfg.flags.setdefault(method, {}).update(thresholds)
                else:
                    setattr(cfg, key, value)
        return cfg


# ===========================================================================
# SIGNALS
# ===========================================================================
#
# A Signal is a [periods x words] matrix plus a per-cell count matrix (used for
# masking and for the binomial GLM denominator) and a direction. ``decreasing``
# means emergence is a DOWNWARD shift (mean log rank), so scores are oriented so
# that higher always means "more emerging".


@dataclass
class Signal:
    name: str
    periods: list[str]          # period labels in time order
    words: list[str]            # column labels
    values: np.ndarray          # [periods x words], NaN where unusable
    counts: np.ndarray          # [periods x words], contexts behind each cell
    decreasing: bool            # True if a drop is the emergence direction
    is_rate: bool = False       # True for hit-rate signals (GLM uses counts)


def _read_word_file(path: str) -> set:
    """Words from one file (plain word-per-line or UD-style JSON list)."""
    words = set()
    if not path or not os.path.exists(path):
        logger.warning("Sample word file not found, skipped: %s", path)
        return words
    with open(path, encoding="utf-8") as f:
        text = f.read()
    stripped = text.lstrip()
    if stripped.startswith("[") or stripped.startswith("{"):
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            logger.warning("Could not parse %s as JSON (%s); skipped.", path, exc)
            return words
        for entry in (data if isinstance(data, list) else data.get("words", [])):
            w = entry.get("word") if isinstance(entry, dict) else entry
            if w:
                words.add(str(w).strip().lower())
    else:
        for line in text.splitlines():
            s = line.strip().lower()
            if s and not s.startswith("#"):
                words.add(s)
    return words


def load_sample_words(files: list, negative_file: str = "") -> set:
    """Union of words from the sample files (plain word-per-line or UD JSON).

    Used for the targeted SAMPLE run: positives (UD words, DEA terms) plus
    negative controls. Words are lowercased/stripped and DEDUPLICATED across
    files (a word in two files is scored once). Returns an empty set when no
    files are given (meaning: use the full vocabulary).

    If ``negative_file`` is one of the files, any word in it that also appears
    in another file is logged as a contradiction (a "negative" that is really a
    positive would poison the notebook's precision/recall).
    """
    per_file = {path: _read_word_file(path) for path in (files or [])}
    words = set().union(*per_file.values()) if per_file else set()

    # Scoring is label-agnostic (every sample word is scored once regardless of
    # which file it came from). The positive/negative label is decided in the
    # notebook, where the rule is: a word is a negative ONLY if it is in the
    # negatives file AND not in UD (UD membership always wins). Here we just
    # note any such overlap for visibility.
    if negative_file and negative_file in per_file and len(per_file) > 1:
        neg = per_file[negative_file]
        positives = set().union(*(w for p, w in per_file.items() if p != negative_file))
        clash = neg & positives
        if clash:
            logger.info(
                "%d negative word(s) also appear in a positive list; they will "
                "count as positives (UD wins), not negatives: %s",
                len(clash), ", ".join(sorted(clash)[:20]))

    logger.debug("Sample word set: %d unique words from %d file(s).",
                 len(words), len([p for p in per_file if os.path.exists(p)]))
    return words


def subset_signal_to_words(signal: Signal, keep_words: set) -> Signal:
    """Return a Signal with only the columns whose word is in ``keep_words``."""
    if not keep_words:
        return signal
    cols = [j for j, w in enumerate(signal.words) if w.lower() in keep_words]
    if not cols:
        logger.warning("Signal %s has none of the sample words; it will be empty.",
                       signal.name)
    cols = np.array(cols, dtype=int)
    return Signal(
        signal.name, signal.periods,
        [signal.words[j] for j in cols],
        signal.values[:, cols] if len(cols) else signal.values[:, :0],
        signal.counts[:, cols] if len(cols) else signal.counts[:, :0],
        signal.decreasing, signal.is_rate,
    )


def _half_year_of_month(year: int, month: int) -> str:
    return f"{year}H{1 if month <= 6 else 2}"


def _half_year_key(label: str) -> int:
    m = re.fullmatch(r"(\d{4})H([12])", label)
    if not m:
        raise ValueError(f"Bad half-year label {label!r}")
    return int(m.group(1)) * 2 + int(m.group(2))


def _month_key(label: str) -> int:
    year, month = label.split("-")
    return int(year) * 12 + int(month)


# ---- frequency -----------------------------------------------------------


def load_frequency(cfg: Config) -> Signal:
    d, stem = cfg.freq_dir, cfg.freq_stem
    freq = np.load(os.path.join(d, f"{stem}.npy"))
    half_years = pd.read_csv(os.path.join(d, f"{stem}_half_years.csv"))["half_year"].astype(str).tolist()
    words = pd.read_csv(os.path.join(d, f"{stem}_words.csv"), keep_default_na=False)["word"].astype(str).tolist()
    totals = pd.read_csv(os.path.join(d, f"{stem}_totals.csv"))
    totals["half_year"] = totals["half_year"].astype(str)
    total_tokens = totals.set_index("half_year").reindex(half_years)["total_tokens"].to_numpy(np.float64)

    counts = freq.astype(np.float64)
    rate = (counts + COUNT_PSEUDOCOUNT) / total_tokens[:, None] * 1e6
    values = np.log(rate)
    # A cell is only usable where the word actually occurs enough.
    values[counts < 1] = np.nan
    return Signal("frequency", half_years, words, values, counts, decreasing=False)


# ---- cosine --------------------------------------------------------------


def _read_cosine_meta(cosine_dir: str) -> dict:
    """Tolerate both the merge_similarity_matrix schema and the cpd schema."""
    for name in ("cosine_meta.json", "metadata.json"):
        path = os.path.join(cosine_dir, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(f"No cosine_meta.json / metadata.json in {cosine_dir}")


def load_cosine(cfg: Config, words_fallback: list[str]) -> Signal:
    meta = _read_cosine_meta(cfg.cosine_dir)
    half_years = [str(h) for h in meta["half_years"]]

    # Score matrix: merge writes cosine_similarity.npy; the cpd schema names it
    # under matrix_files["cosine_mean_embedding"].
    score_name = "cosine_similarity.npy"
    if "matrix_files" in meta:
        score_name = meta["matrix_files"].get("cosine_mean_embedding", score_name)
    values = np.load(os.path.join(cfg.cosine_dir, score_name)).astype(np.float64)

    occ_name = meta.get("occurrence_counts_file") or meta.get("occurrence_count_file") \
        or "cosine_occurrence_counts.npy"
    occ_name = os.path.basename(occ_name)
    occ_path = os.path.join(cfg.cosine_dir, occ_name)
    counts = np.load(occ_path).astype(np.float64) if os.path.exists(occ_path) \
        else np.zeros(values.shape, dtype=np.float64)

    # Column labels: the cosine matrices follow the frequency vocabulary.
    words = words_fallback
    if len(words) != values.shape[1]:
        raise ValueError(
            f"Cosine matrix has {values.shape[1]} columns but the frequency "
            f"vocabulary has {len(words)}. Pass the matching freq_words.csv."
        )
    # No count mask: the merge already wrote NaN where a word had too few
    # occurrences, and precompute adds no second count filter.
    return Signal("cosine_bert", half_years, words, values, counts, decreasing=False)


# ---- hit shards ----------------------------------------------------------


def _iter_shard_cells(shard_dir: str):
    """Yield (month_label, half_year_label, word, n_scored, log_rank_sum, hits)."""
    paths = sorted(glob.glob(os.path.join(shard_dir, f"*{SHARD_SUFFIX}")))
    if not paths:
        raise FileNotFoundError(f"No *{SHARD_SUFFIX} shards in {shard_dir}")
    n_used = 0
    for path in paths:
        stem = os.path.basename(path)[: -len(SHARD_SUFFIX)]
        m = _SHARD_MONTH.fullmatch(stem)
        month = f"{int(m.group(1)):04d}-{int(m.group(2)):02d}" if m else None
        with open(path, encoding="utf-8") as f:
            shard = json.load(f)
        # Not every *.part.json is a matrix shard: the pilot/sample experiments
        # and meta files use the same suffix but have no "cells". Skip those
        # instead of crashing, and skip a cell that lacks the fields we need.
        cells = shard.get("cells")
        if not isinstance(cells, dict):
            logger.warning("Skipping %s: no 'cells' dict (keys: %s).",
                           os.path.basename(path), list(shard.keys())[:8])
            continue
        n_used += 1
        for key, cell in cells.items():
            if "\t" not in key or not isinstance(cell, dict):
                continue
            hy, word = key.split("\t", 1)
            if "n_scored" not in cell or "log_rank_sum" not in cell:
                continue
            n = int(cell["n_scored"])
            if n <= 0:
                continue
            hits = {k: int(cell.get(f"hits_{k}", 0)) for k in HIT_KS}
            yield month, hy, word, n, float(cell["log_rank_sum"]), hits
    if n_used == 0:
        raise ValueError(
            f"No usable matrix shards (with a 'cells' dict) found in {shard_dir}. "
            f"Are these the hit-matrix shards (not pilot/sample experiment shards)?"
        )


def _aggregate_hits(shard_dir: str, granularity: str):
    """Sum shard cells into (period, word) -> (n_scored, log_rank_sum, hits_k)."""
    agg: dict[tuple[str, str], dict] = defaultdict(
        lambda: {"n": 0, "lrs": 0.0, **{f"hits_{k}": 0 for k in HIT_KS}}
    )
    for month, hy, word, n, lrs, hits in _iter_shard_cells(shard_dir):
        if granularity == "month":
            if month is None:
                continue
            period = month
        else:
            period = hy
        cell = agg[(period, word)]
        cell["n"] += n
        cell["lrs"] += lrs
        for k in HIT_KS:
            cell[f"hits_{k}"] += hits[k]
    return agg


def _hit_matrices(agg, cfg: Config, granularity: str):
    """Build aligned [periods x words] arrays from the aggregated cells."""
    periods = sorted({p for p, _ in agg}, key=_month_key if granularity == "month" else _half_year_key)
    words = sorted({w for _, w in agg})
    pidx = {p: i for i, p in enumerate(periods)}
    widx = {w: j for j, w in enumerate(words)}

    shape = (len(periods), len(words))
    n_scored = np.zeros(shape, dtype=np.float64)
    log_rank = np.full(shape, np.nan, dtype=np.float64)
    hits_primary = np.zeros(shape, dtype=np.float64)
    k = cfg.primary_k
    for (p, w), cell in agg.items():
        i, j = pidx[p], widx[w]
        n = cell["n"]
        n_scored[i, j] = n
        if n > 0:
            log_rank[i, j] = cell["lrs"] / n
            hits_primary[i, j] = cell[f"hits_{k}"]
    return periods, words, n_scored, log_rank, hits_primary


def _merged_dir(shard_dir: str) -> str:
    """The merge output dir is the parent of the shards/ dir."""
    base = os.path.dirname(os.path.normpath(shard_dir))
    return base or shard_dir


def _find_merged_summary(shard_dir: str):
    """Path to the merged hit <stem>_summary.csv next to the shards, or None.

    Stem-agnostic: globs for *_summary.csv in the parent of shards/.
    """
    base = _merged_dir(shard_dir)
    hits = sorted(glob.glob(os.path.join(base, "*_summary.csv")))
    return hits[0] if hits else None


def _hit_matrices_from_summary(summary_path: str, cfg: Config):
    """Build the half-year [periods x words] arrays from <stem>_summary.csv.

    The summary has one row per (half_year, word) with n_scored, mean_log_rank,
    and hits_k. This is the merge's own half-year aggregation, so reading it is
    much cheaper than re-summing every shard in each task. Month granularity is
    NOT available here (the merge collapses months into half-years) -- callers
    use the shard path for month.
    """
    df = pd.read_csv(summary_path, keep_default_na=False)
    df = df[df["n_scored"].astype(float) > 0]
    periods = sorted(df["half_year"].astype(str).unique(), key=_half_year_key)
    words = sorted(df["word"].astype(str).unique())
    pidx = {p: i for i, p in enumerate(periods)}
    widx = {w: j for j, w in enumerate(words)}
    shape = (len(periods), len(words))
    n_scored = np.zeros(shape, dtype=np.float64)
    log_rank = np.full(shape, np.nan, dtype=np.float64)
    hits_primary = np.zeros(shape, dtype=np.float64)
    kcol = f"hits_{cfg.primary_k}"
    for r in df.itertuples(index=False):
        i, j = pidx[str(r.half_year)], widx[str(r.word)]
        n = float(r.n_scored)
        n_scored[i, j] = n
        log_rank[i, j] = float(getattr(r, "mean_log_rank"))
        hits_primary[i, j] = float(getattr(r, kcol))
    return periods, words, n_scored, log_rank, hits_primary


def load_hit_signals(cfg: Config, signal_key: str, shard_dir: str, granularity: str):
    """Return the two hit signals (mean log rank, hit rate@k) for one model.

    Half-year reads the merged <stem>_summary.csv when present (fast; it is the
    merge's own aggregation), else falls back to summing the raw shards. Month
    always reads the shards, since the merge keeps no month resolution.
    """
    summary = _find_merged_summary(shard_dir) if granularity == "half_year" else None
    if summary:
        periods, words, n_scored, log_rank, hits_primary = _hit_matrices_from_summary(summary, cfg)
    else:
        agg = _aggregate_hits(shard_dir, granularity)
        periods, words, n_scored, log_rank, hits_primary = _hit_matrices(agg, cfg, granularity)

    # No count mask in precompute: a cell is usable wherever it was scored
    # (n_scored > 0). log_rank is already NaN where n_scored == 0, and rate is
    # NaN there too. The per-word count filter lives in the notebook.
    rate = np.divide(hits_primary, n_scored, out=np.full_like(hits_primary, np.nan),
                     where=n_scored > 0)

    logrank_signal = Signal(
        f"hit_logrank_{signal_key}", periods, words, log_rank, n_scored, decreasing=True
    )
    rate_signal = Signal(
        f"hit_rate_{signal_key}_k{cfg.primary_k}", periods, words, rate, n_scored,
        decreasing=False, is_rate=True,
    )
    return [logrank_signal, rate_signal]


# ---- zhu temporal detection ---------------------------------------------


def load_zhu_signal(cfg: Config) -> Signal:
    """Build the Zhu MLM-score signal from zhu_detection_month shards.

    Each shard is ``{"half_years": {hy: {"score_sum": {token: float},
    "n_informative": int, ...}}}``. Emergence = an upward shift in a token's
    per-half-year MLM score. With ``zhu_normalize`` the score is divided by the
    half-year's ``n_informative`` (a rate, like the old "share"); otherwise the
    raw ``score_sum`` is used ("score"). There is no per-token count, so a cell
    is "usable" wherever the token appears that half-year.
    """
    shard_dir = cfg.zhu_shard_dir

    # Prefer the merged <stem>_ranked.csv (half_year, rank, word, score) next to
    # the shards: it is the merge's own per-half-year ranking, far cheaper than
    # scanning every shard. Its `score` is the final ranked score, so it is
    # used directly (zhu_normalize is a shard-path-only knob).
    ranked = sorted(glob.glob(os.path.join(_merged_dir(shard_dir), "*_ranked.csv")))
    if ranked:
        df = pd.read_csv(ranked[0], keep_default_na=False)
        periods = sorted(df["half_year"].astype(str).unique(), key=_half_year_key)
        words = sorted(df["word"].astype(str).unique())
        pidx = {p: i for i, p in enumerate(periods)}
        widx = {w: j for j, w in enumerate(words)}
        shape = (len(periods), len(words))
        values = np.full(shape, np.nan, dtype=np.float64)
        counts = np.zeros(shape, dtype=np.float64)
        for r in df.itertuples(index=False):
            i, j = pidx[str(r.half_year)], widx[str(r.word)]
            values[i, j] = float(r.score)
            counts[i, j] = 1.0  # presence; Zhu has no per-token count
        logger.info("Zhu signal zhu_share: %d tokens x %d half-years from %s.",
                    len(words), len(periods), os.path.basename(ranked[0]))
        return Signal("zhu_share", periods, words, values, counts, decreasing=False)

    paths = sorted(glob.glob(os.path.join(shard_dir, f"*{SHARD_SUFFIX}")))
    if not paths:
        raise FileNotFoundError(f"No *{SHARD_SUFFIX} shards in {shard_dir}")

    # token -> {half_year -> summed score}, plus per-half-year informative count.
    token_hy: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    hy_informative: dict[str, float] = defaultdict(float)
    used = 0
    for path in paths:
        with open(path, encoding="utf-8") as f:
            shard = json.load(f)
        half_years = shard.get("half_years")
        if not isinstance(half_years, dict):
            logger.warning("Skipping %s: no 'half_years' dict (keys: %s).",
                           os.path.basename(path), list(shard.keys())[:8])
            continue
        used += 1
        for hy, d in half_years.items():
            hy_informative[hy] += float(d.get("n_informative", 0) or 0)
            for token, score in d.get("score_sum", {}).items():
                token_hy[token][hy] += float(score)
    if used == 0:
        raise ValueError(
            f"No usable Zhu shards (with a 'half_years' dict) in {shard_dir}."
        )

    periods = sorted({hy for t in token_hy.values() for hy in t}, key=_half_year_key)
    words = sorted(token_hy)
    pidx = {p: i for i, p in enumerate(periods)}
    shape = (len(periods), len(words))
    values = np.full(shape, np.nan, dtype=np.float64)
    counts = np.zeros(shape, dtype=np.float64)  # informative-count proxy
    for j, token in enumerate(words):
        for hy, score in token_hy[token].items():
            i = pidx[hy]
            denom = hy_informative.get(hy, 0.0)
            if cfg.zhu_normalize and denom > 0:
                values[i, j] = score / denom
            else:
                values[i, j] = score
            counts[i, j] = denom
    name = "zhu_share" if cfg.zhu_normalize else "zhu_score"
    logger.info("Zhu signal %s: %d tokens x %d half-years from %d shards.",
                name, len(words), len(periods), used)
    return Signal(name, periods, words, values, counts, decreasing=False)


# ===========================================================================
# METHODS
# ===========================================================================
#
# Every method takes ``(x, n, rate_counts, cfg, rng, ctx)`` and returns
# ``(score, onset_index, extra)``. ``x`` is the usable series oriented so that
# higher = more emerging; ``onset_index`` indexes into the word's own usable
# periods (or the FULL period axis for novelty), or None.
#
# ``ctx`` carries, for every method:
#   word         the target word (used to seed a per-word RNG)
#   period_idx   int positions of the usable periods on the signal's OWN time
#                axis (so regressions see real gaps, not a compressed 0..k-1)
#   full_counts  per-period counts over ALL periods (novelty needs the zeros)
#   full_periods all period labels
#   valid_mask   boolean mask of usable periods
#   signal       the Signal object
#
# A method RAISES when a hard dependency it needs is unavailable, so the unit
# is never silently recorded as "done" with no rows. It returns None only to
# mean "not applicable to this signal" (handled by the caller as a skip).


def _robust_noise(series: np.ndarray) -> float:
    """Robust 1-step noise scale (MAD of first differences).

    Returns NaN when it cannot be estimated (series too short) and 0.0 for a
    perfectly flat/step series where every usable diff is identical. Callers
    must NOT use the raw result as a divisor; use ``_sigma`` which applies a
    fallback chain and a positive floor.
    """
    diffs = np.diff(series)
    if len(diffs) == 0:
        return np.nan
    return 1.4826 * np.median(np.abs(diffs - np.median(diffs))) / np.sqrt(2)


def _sigma(x: np.ndarray) -> float:
    """A strictly positive noise scale for standardizing a BATCH series ``x``.

    Fallback chain: robust 1-step noise -> std -> series spread -> tiny floor,
    accepting the first finite positive candidate. Fixes two failures:

    * ``_robust_noise`` returns NaN for a length-1 series; ``max(nan, 1e-6)``
      would propagate NaN (Python ``max`` returns its first arg when the
      comparison is False), dropping the word.
    * For sparse series the MAD of the diffs is exactly 0, so a tiny absolute
      floor (1e-6) makes every deviation a huge z and PELT over-segment. We
      floor relative to the series' own spread instead.

    Used by PELT on the full series (a batch method, so using all of ``x`` is
    legitimate). The ONLINE methods use ``_causal_scale`` instead, which never
    sees the future.
    """
    scale = next((c for c in (_robust_noise(x), float(np.std(x)))
                  if np.isfinite(c) and c > 0), None)
    ref = np.asarray(x, dtype=float)
    ref = ref[np.isfinite(ref)]
    spread = float(ref.max() - ref.min()) if ref.size else 0.0
    rel_floor = 1e-6 * spread if spread > 0 else 1e-6
    if scale is None:
        scale = spread if spread > 0 else 1e-6
    return max(scale, rel_floor)


def _word_rng(word: str, cfg: Config) -> np.random.Generator:
    """Deterministic per-word RNG, independent of shard size and word order.

    Seeding once per shard made the permutation p-values depend on how the
    vocabulary was sharded (``word_shard_size``) and on column order. Deriving
    the seed from the word plus ``cfg.seed`` makes a word's p-value reproducible
    no matter which shard scores it.
    """
    digest = hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest()
    return np.random.default_rng((int.from_bytes(digest, "big") ^ (cfg.seed & 0xFFFFFFFF)))


def _max_upward_stat(x: np.ndarray, min_size: int) -> np.ndarray:
    x = np.atleast_2d(x)
    n = x.shape[1]
    csum = np.cumsum(x, axis=1)
    total = csum[:, -1:]
    t = np.arange(min_size, n - min_size + 1)
    if len(t) == 0:
        return np.zeros(x.shape[0])
    before = csum[:, t - 1] / t
    after = (total - csum[:, t - 1]) / (n - t)
    stat = (after - before) * np.sqrt(t * (n - t) / n)
    return stat.max(axis=1)


# Fixed causal baseline length for the online methods. The pre-change
# statistics (mean, scale) are estimated from ONLY the first ``BASELINE_WINDOW``
# usable periods, never the whole series, so the methods are truly online: the
# statistic at time i depends only on observations up to i.
BASELINE_WINDOW = 4
# BOCPD scores the probability of a change in the last BOCPD_RECENT periods whose
# run mean is at least BOCPD_DELTA baseline-sd above the baseline. These make the
# score a recent-material-change probability instead of ~0.5 under noise.
BOCPD_RECENT = 4
BOCPD_DELTA = 1.0
# Cap for the OLS/GLM t-stat when the fit is perfect (stderr == 0). A huge
# sentinel (e.g. 1e9) would tie across every perfect-fit word and dominate the
# score histograms; a finite cap keeps the value above any realistic short-
# series t-stat while staying plottable. Flagging/ranking use the p-value.
T_STAT_CAP = 50.0


def method_ols(x, n, rate_counts, cfg, rng, ctx):
    if stats is None:
        raise RuntimeError("scipy is required for the 'ols' method but is not installed")
    if len(x) < 3:
        return 0.0, None, {}
    # Use the ACTUAL period indices as the time axis so dropped (zero-count)
    # periods leave real gaps instead of being compressed to 0..k-1.
    t = np.asarray(ctx["period_idx"], dtype=float)
    with _quiet_numeric():
        lr = stats.linregress(t, x)
    # Student-t significance on n-2 df is already baked into lr.pvalue; store it
    # so short series are judged with the right (finite-sample) null, not a
    # 1.96 normal cutoff. One-sided up: significant only when the slope is > 0.
    slope = float(lr.slope)
    pval = float(lr.pvalue) / 2.0 if slope > 0 else 1.0 - float(lr.pvalue) / 2.0
    if lr.stderr and lr.stderr > 0:
        score = slope / lr.stderr
    else:
        # A perfect fit (stderr == 0) is maximally significant; keep the sign
        # of the slope so direction-aware flagging still works (score 0 would
        # wrongly read as "no trend"). Cap at T_STAT_CAP (finite, plottable) so
        # perfect-fit words do not all tie at a huge sentinel and swamp the
        # histogram. The p-value (near 0 here) drives flagging and tie-breaks.
        score = math.copysign(T_STAT_CAP, slope) if slope != 0 else 0.0
    # No onset: a straight line crosses its own mean at the MIDDLE of the time
    # axis, so any "onset" from the fit is ~constant and useless for lead/lag
    # against UD dates. OLS is a ranking/flagging method only; onset is left
    # empty and the notebook judges it by score ranking, not by onset timing.
    return float(score), None, {"p_value": pval}


def method_glm(x, n, rate_counts, cfg, rng, ctx):
    if sm is None:
        raise RuntimeError("statsmodels is required for the 'glm' method but is not installed")
    hits, denom = rate_counts
    # GLM is a binomial trend test on hits/denom; it is only meaningful for rate
    # signals that carry real counts. For frequency/logrank/cosine/zhu there is
    # no denominator, so skip the unit entirely (None) rather than writing fake
    # zero rows, exactly as novelty is skipped for non-count signals.
    if hits is None or denom is None:
        return None
    if np.nansum(hits) == 0:
        return 0.0, None, {}
    t = np.asarray(ctx["period_idx"], dtype=float)
    try:
        with _quiet_numeric():
            model = sm.GLM(
                np.column_stack([hits, np.clip(denom - hits, 0, None)]),
                sm.add_constant(t),
                family=sm.families.Binomial(),
            ).fit(scale="X2", use_t=True)  # use_t: t-null on short series
        slope = float(model.params[1])
        if model.bse[1] and model.bse[1] > 0:
            # Cap the t-stat so a near-separated fit (tiny bse) does not emit a
            # giant score that swamps the histogram; p-value still drives flags.
            score = max(-T_STAT_CAP, min(T_STAT_CAP, slope / float(model.bse[1])))
        else:
            score = 0.0
        # pvalues[1] is the two-sided t p-value (use_t=True); halve for one-sided
        # up, flip for a downward slope so only rises are significant.
        two_sided = float(model.pvalues[1])
        pval = two_sided / 2.0 if slope > 0 else 1.0 - two_sided / 2.0
    except Exception:
        return 0.0, None, {}
    # No onset for the same reason as OLS: a monotone linear predictor gives a
    # midpoint-ish crossing, uninformative for lead/lag. GLM is ranking-only.
    return float(score), None, {"p_value": pval}


def _causal_scale(baseline_x, rate_counts, k_ref):
    """A strictly positive standardization scale that uses NO future data.

    This is the online-method counterpart of ``_sigma``. Crucially it never
    borrows the full series' spread (the old ``scale_hint=x``), because on an
    emerging word that spread comes from the very rise we are trying to detect
    -- feeding it back in is look-ahead and dirties the streaming-vs-batch
    comparison. Scale sources, in order:

    * RATE signals: a binomial sd from the BASELINE counts only,
      sqrt(p(1-p)/n_bar) with a Jeffreys pseudocount, where p is the baseline
      hit rate. This is the natural noise scale of a proportion and is well
      defined even when the baseline rate is exactly 0.
    * Otherwise: the baseline's own robust/plain spread (``_sigma`` on the
      baseline alone). When the baseline is perfectly flat this falls back to a
      small prior constant, NOT the future.
    """
    hits, denom = rate_counts if rate_counts is not None else (None, None)
    if hits is not None and denom is not None:
        hb = np.asarray(hits, dtype=float)[:k_ref]
        db = np.asarray(denom, dtype=float)[:k_ref]
        n_bar = float(np.nanmean(db)) if db.size else 0.0
        # Jeffreys-smoothed baseline rate so p is never exactly 0 or 1.
        p = (np.nansum(hb) + 0.5) / (np.nansum(db) + 1.0) if db.size else 0.5
        if n_bar > 0:
            return math.sqrt(max(p * (1.0 - p) / n_bar, 1e-12))
    # Non-rate (or no usable baseline counts): baseline-only spread.
    return _sigma(np.asarray(baseline_x, dtype=float))


def method_cusum(x, n, rate_counts, cfg, rng, ctx, drift=0.5):
    # Truly online: the baseline mean and scale come ONLY from the first
    # BASELINE_WINDOW usable periods (a fixed window), never from the full
    # series. So the statistic at i uses no future data.
    if len(x) < 2:
        return 0.0, None, {}
    k_ref = min(BASELINE_WINDOW, max(2, len(x) - 1))
    baseline = x[:k_ref]
    # Causal scale only: a binomial sd from baseline counts for rates, else the
    # baseline's own spread. Never the full-series spread (that would leak the
    # future rise into the scale -- see _causal_scale).
    sd = _causal_scale(baseline, rate_counts, k_ref)
    mu0 = float(baseline.mean())
    z = (x - mu0) / sd
    S = best = 0.0
    # Track the last index at which S was 0 before the running peak. The
    # excursion that produced the peak BEGINS at the NEXT step, so the onset is
    # last_zero + 1 (argmax of S is the later peak). Update on EVERY return to
    # 0, including a fall from a positive value.
    last_zero = k_ref - 1
    onset = None
    for i in range(k_ref, len(x)):
        S = max(0.0, S + z[i] - drift)
        if S == 0.0:
            last_zero = i
        elif S > best:
            best, onset = S, min(last_zero + 1, len(x) - 1)
    return float(best), onset, {}


def method_bocpd(x, n, rate_counts, cfg, rng, ctx, hazard=1 / 20):
    if stats is None:
        raise RuntimeError("scipy is required for the 'bocpd' method but is not installed")
    # Gaussian BOCPD on a CAUSALLY standardized series: the centering mean and
    # scale come from the fixed baseline window only, so no future data leaks
    # into the z-scores. score = P(a change occurred with the current run's mean
    # above the pre-change mean).
    if len(x) < 2:
        return 0.0, None, {}
    k_ref = min(BASELINE_WINDOW, max(2, len(x) - 1))
    baseline = x[:k_ref]
    sd = _causal_scale(baseline, rate_counts, k_ref)  # causal, no future leak
    mu0 = float(baseline.mean())
    z = (x - mu0) / sd
    T = len(z)
    R = np.array([1.0])
    mu = np.array([0.0])
    ss = np.array([0.0])
    counts = np.array([0.0])
    run_means = []
    with _quiet_numeric():
        for i in range(T):
            var = 1.0
            # log-domain predictive to avoid underflow: a smooth-ramp baseline
            # can make sigma tiny and |z| huge, so exp(-z^2/2) underflows to 0
            # for every hypothesis and R.sum() becomes 0 -> 0/0 NaN. Subtracting
            # the max before exp keeps the weights finite and correctly scaled.
            log_pred = -0.5 * (z[i] - mu) ** 2 / var - 0.5 * np.log(2 * np.pi * var)
            log_pred -= log_pred.max()
            pred = np.exp(log_pred)
            cp = float((R * pred * hazard).sum())
            grow = R * pred * (1 - hazard)
            R = np.concatenate([[cp], grow])
            total = R.sum()
            # If every weight still underflowed, keep the prior run-length
            # distribution (pad with a 0 for the new changepoint hypothesis)
            # rather than dividing by zero.
            if not np.isfinite(total) or total <= 0:
                R = np.concatenate([[0.0], R[1:]])
                R[0] = 1.0 if R.sum() == 0 else R[0]
                R = R / R.sum()
            else:
                R = R / total
            counts = np.concatenate([[0.0], counts + 1])
            ss = np.concatenate([[0.0], ss + z[i]])
            mu = np.where(counts > 0, ss / np.maximum(counts, 1), 0.0)
            run_means.append(mu)
    # Score the probability of a RECENT and MATERIAL change, not the old
    # sum over ALL run lengths of (run mean > 0). Under pure noise most of R's
    # mass sits on long runs whose mean ~ the overall mean, whose sign vs the
    # baseline is a coin flip, so the old score hovered near 0.5 and flagged
    # about half of all words with the 0.5 cutoff -- it was not a change prob.
    #
    # Instead: mass on SHORT runs (a changepoint within the last BOCPD_RECENT
    # periods) whose current run mean sits at least BOCPD_DELTA sd above the
    # baseline (z is baseline-centred, so "above baseline" is run mean > delta).
    rm = run_means[-1]
    m = min(BOCPD_RECENT, T - 1)
    recent = range(1, m + 1)
    score = float(sum(R[r] for r in recent if r < len(rm) and rm[r] > BOCPD_DELTA))
    # Onset = start of the most probable qualifying recent run.
    qualifying = [r for r in recent if r < len(rm) and rm[r] > BOCPD_DELTA]
    onset = None
    if qualifying:
        best_r = max(qualifying, key=lambda r: R[r])
        onset = T - best_r
    return float(score), onset, {}


def _pelt_segment(z, min_size, penalty):
    algo = rpt.Pelt(model="l2", min_size=min_size, jump=1).fit(z.reshape(-1, 1))
    return algo.predict(pen=penalty)[:-1]


def _pelt_core(x, cfg, rng):
    """Shared PELT scoring: returns (shift, onset_index, p_value, observed).

    ``observed`` is the max upward CUSUM statistic actually tested by the
    permutation null. It is returned (and stored) so the notebook can rank by a
    scale-comparable statistic and apply FDR, instead of ranking by ``shift``
    (which is signal-unit dependent) at the permutation p-value floor
    (1/(n_perm+1)), where many words tie.
    """
    n = len(x)
    sigma = _sigma(x)  # positive, NaN-safe; no more max(nan, 1e-6)
    with _quiet_numeric():
        z = (x - x.mean()) / sigma
        cps = _pelt_segment(z, cfg.min_size, cfg.pen_mult * np.log(n))
    bounds = [0, *cps, n]
    means = [float(x[a:b].mean()) for a, b in zip(bounds[:-1], bounds[1:])]
    jumps = np.diff(means) if len(means) > 1 else np.array([])
    onset = None
    shift = 0.0
    if len(jumps) and jumps.max() > 0:
        j = int(np.argmax(jumps))
        onset = cps[j]
        shift = float(jumps[j])
    observed = float(_max_upward_stat(z, cfg.min_size)[0])
    perms = rng.permuted(np.tile(z, (cfg.n_perm, 1)), axis=1)
    null = _max_upward_stat(perms, cfg.min_size)
    p_value = float((1 + np.sum(null >= observed)) / (cfg.n_perm + 1))
    return shift, onset, p_value, observed


def method_pelt_batch(x, n, rate_counts, cfg, rng, ctx):
    if rpt is None:
        raise RuntimeError("ruptures is required for the 'pelt_batch' method but is not installed")
    if len(x) < 2 * cfg.min_size:
        return 0.0, None, {"p_value": 1.0, "observed_stat": 0.0}
    shift, onset, p_value, observed = _pelt_core(x, cfg, _word_rng(ctx["word"], cfg))
    return shift, onset, {"p_value": p_value, "observed_stat": observed}


def method_pelt_stream(x, n, rate_counts, cfg, rng, ctx):
    """Streaming PELT: refit as each observation is appended (mirrors
    cpd_cosine_stream), reporting the BEST evidence seen while streaming.

    It stores two prefixes with different jobs:

    * ``p_value`` = the SMALLEST p-value over all prefixes, and
      ``detect_prefix`` = the prefix at which that minimum occurred. The min-p
      is threshold-INDEPENDENT, which is what makes ``--reflag`` exact: the flag
      is recomputed from the stored min-p alone (min-p < cutoff), and any
      cutoff can be reapplied. ``detect_prefix`` is the prefix of that minimum,
      NOT a first-crossing latency.
    * ``first_sig_prefix`` = the FIRST prefix at which p < cfg.alpha (0 if it
      never crossed). THIS is detection latency -- how early the change became
      significant at the run's alpha. It is computed at the run's alpha and is
      not re-thresholdable, so it is stored only for latency analysis, never
      used for flagging.

    Honest multiplicity: testing every prefix is MANY looks, so pelt_stream
    dips below alpha more often than the single-look pelt_batch. Its flag RATE
    is therefore NOT directly comparable to batch; compare by ranking on
    ``observed_stat`` (stored), or apply a multiplicity correction.

    ``onset`` / ``shift`` are taken from the best-evidence (min-p) prefix.
    """
    if rpt is None:
        raise RuntimeError("ruptures is required for the 'pelt_stream' method but is not installed")
    if len(x) < 2 * cfg.min_size:
        return 0.0, None, {"p_value": 1.0, "observed_stat": 0.0,
                           "detect_prefix": 0, "first_sig_prefix": 0}
    word_rng = _word_rng(ctx["word"], cfg)
    best = None  # (p_value, shift, onset, observed, prefix)
    first_sig = 0  # first prefix with p < alpha (latency); 0 = never
    for end in range(2 * cfg.min_size, len(x) + 1):
        shift, onset, p_value, observed = _pelt_core(x[:end], cfg, word_rng)
        if best is None or p_value < best[0]:
            best = (p_value, shift, onset, observed, end)
        if first_sig == 0 and p_value < cfg.alpha:
            first_sig = end
    p_value, shift, onset, observed, prefix = best
    return shift, onset, {"p_value": p_value, "observed_stat": observed,
                          "detect_prefix": prefix, "first_sig_prefix": first_sig}


def method_novelty(x, n, rate_counts, cfg, rng, ctx):  # noqa: ARG001  (uniform signature)
    """Flag a NEW euphemism: a word absent early that appears (high) later.

    Change-point methods miss a word that is born rather than drifting: it has
    no before-vs-after contrast inside its usable series because the early
    zero periods were dropped. This detector uses the FULL count history
    (``ctx['full_counts']`` over ``ctx['full_periods']``) and flags a word that
    is count==0 in every period before some period p, then "shows up" at p with
    count >= novelty_min_count.

    score   = arrival count at the onset period (how big the debut was)
    onset   = first period the word appears at/above the threshold
    extra   = {"novelty_arrival": arrival_count, "is_born": bool}

    Only meaningful for signals with a real count (frequency, hit). A word
    present in the signal's very first covered period is NOT new (the data just
    begins there), so it is not flagged.
    """
    counts = np.asarray(ctx["full_counts"], dtype=np.float64)
    counts = np.where(np.isfinite(counts), counts, 0.0)
    n_periods = len(counts)
    if n_periods == 0:
        return 0.0, None, {"novelty_arrival": 0.0, "is_born": False}

    nonzero = np.flatnonzero(counts > 0)
    if nonzero.size == 0:
        return 0.0, None, {"novelty_arrival": 0.0, "is_born": False}

    first = int(nonzero[0])
    arrival = float(counts[first])
    # Born = absent in every period before `first` (true by construction) AND
    # `first` is not the signal's very first period (otherwise the series just
    # starts there; cannot call it new).
    is_born = first > 0
    # score ranks candidates; the flag threshold (novelty_min_count) decides
    # "high" and is tunable/reflaggable like the other methods.
    score = arrival if is_born else 0.0
    onset = first if is_born else None
    return float(score), onset, {"novelty_arrival": arrival, "is_born": bool(is_born)}


BATCH_METHODS = {"ols": method_ols, "glm": method_glm, "pelt_batch": method_pelt_batch}
STREAM_METHODS = {"cusum": method_cusum, "bocpd": method_bocpd, "pelt_stream": method_pelt_stream}
# Novelty is its own family: born-from-zero, for count signals (freq + hit).
NOVELTY_METHODS = {"novelty": method_novelty}
ALL_METHODS = {**BATCH_METHODS, **STREAM_METHODS, **NOVELTY_METHODS}

# Signals the novelty method applies to (needs a real count; skip zhu/cosine).
def _novelty_applies(signal_name: str) -> bool:
    return signal_name == "frequency" or signal_name.startswith("hit_")


# GLM is a binomial trend test on hits/denominator, so it only applies to the
# hit-RATE signals (the only ones that carry both). Gating it here (and in
# enumeration) means no array task is spent producing an empty GLM part for
# frequency/logrank/cosine/zhu, the same way novelty is gated.
def _glm_applies(signal_name: str) -> bool:
    return signal_name.startswith("hit_rate_")


def _method_applies(method: str, signal_name: str) -> bool:
    if method == "novelty":
        return _novelty_applies(signal_name)
    if method == "glm":
        return _glm_applies(signal_name)
    return True


# ===========================================================================
# FLAG DECISION (shared by scoring and --reflag)
# ===========================================================================
#
# Flags are computed in ONE place, from stored row fields only (score, and for
# PELT, p_value). So re-thresholding a finished table with --reflag gives
# exactly what a fresh run with the same thresholds would, and the notebook can
# reproduce it too. Adding a method's flag rule here is all it takes.


def compute_flag(method: str, row: dict, cfg: Config) -> bool:
    """Decide ``flagged`` for one row of method_scores using the config.

    ``row`` needs ``score`` for every method and ``p_value`` for the PELT
    methods. Nothing else from the original series is required, which is what
    makes --reflag cheap and exact.
    """
    score = float(row["score"])
    if method in ("ols", "glm"):
        # Flag on the stored one-sided t-based p-value, NOT a fixed 1.96 z-cut:
        # with 4-10 points the normal cutoff is wildly anti-conservative. score
        # (the t-stat) must still be positive so only upward trends flag.
        p = row.get("p_value")
        p_cut = cfg.flag(method, "p_value", cfg.alpha)
        if p is None or (isinstance(p, float) and math.isnan(p)):
            return False
        return bool(float(p) < p_cut and score > 0)
    if method == "cusum":
        return bool(score > cfg.flag("cusum", "stat", 4.0))
    if method == "bocpd":
        return bool(score > cfg.flag("bocpd", "prob", 0.5))
    if method in ("pelt_batch", "pelt_stream"):
        p_value = row.get("p_value")
        p_cut = cfg.flag(method, "p_value", cfg.alpha)
        min_shift = cfg.flag(method, "min_shift", 0.0)
        if p_value is None or (isinstance(p_value, float) and math.isnan(p_value)):
            return False
        return bool(float(p_value) < p_cut and score > min_shift)
    if method == "novelty":
        # Born word whose debut count is at least novelty_min_count. score is
        # the arrival count and is 0 when not born, so the threshold handles
        # both conditions.
        return bool(score >= cfg.flag("novelty", "min_count", 10.0))
    raise ValueError(f"No flag rule for method {method!r}")


# ===========================================================================
# SCORING ONE (signal, method)
# ===========================================================================


def word_shard_bounds(n_words: int, shard_index: int, shard_count: int):
    """Contiguous [lo, hi) word range for one shard of a signal's vocabulary.

    Words are split into ``shard_count`` near-equal contiguous blocks; a SLURM
    array task scores block ``shard_index``. Column order is the signal's own
    (stable), so shards never overlap and together cover every word.
    """
    if shard_count <= 1:
        return 0, n_words
    per = -(-n_words // shard_count)  # ceil
    lo = shard_index * per
    hi = min(lo + per, n_words)
    return max(lo, 0), max(hi, 0)


def score_signal_method(signal: Signal, method_name: str, cfg: Config,
                        shard_index: int = 0, shard_count: int = 1) -> pd.DataFrame:
    """Run one method over one word-shard of one signal.

    ``shard_index`` / ``shard_count`` select a contiguous slice of the signal's
    words so the work can be parallelized across SLURM array tasks. The default
    (0, 1) scores every word (serial mode).
    """
    func = ALL_METHODS[method_name]
    rng = np.random.default_rng(cfg.seed)

    # Fail the WHOLE unit up front if the method's hard dependency is missing,
    # BEFORE the per-word loop. The loop's broad `except` would otherwise
    # swallow the per-word RuntimeError, count it as a word failure, and let the
    # unit finish empty, which resume would record as "done" forever (the bug
    # this guard prevents). This raises past the loop so the unit errors loudly.
    _DEP = {
        "ols": (stats, "scipy"), "bocpd": (stats, "scipy"),
        "glm": (sm, "statsmodels"),
        "pelt_batch": (rpt, "ruptures"), "pelt_stream": (rpt, "ruptures"),
    }
    if method_name in _DEP:
        mod, dep_name = _DEP[method_name]
        if mod is None:
            raise RuntimeError(
                f"{dep_name} is required for the '{method_name}' method but is "
                f"not installed; refusing to record an empty unit.")

    # Hit-rate signals need raw hits + denominator for the GLM.
    hits_matrix = None
    if signal.is_rate:
        # Reconstruct hits from rate * counts (rate = hits / n_scored).
        hits_matrix = np.rint(signal.values * signal.counts)

    n_words = signal.values.shape[1]
    if cfg.max_words is not None:
        n_words = min(cfg.max_words, n_words)
    lo, hi = word_shard_bounds(n_words, shard_index, shard_count)
    word_iter = range(lo, hi)

    rows = []
    is_novelty = method_name == "novelty"
    n_word_failures = 0

    for j in word_iter:
        column = signal.values[:, j]
        valid = np.isfinite(column)
        # No min_valid_periods gate: requiring a long history is look-ahead
        # bias (it discards words that only just appeared, i.e. exactly the new
        # euphemisms we want). Each method self-limits: PELT returns None when
        # the series is too short; novelty and the online methods run on what
        # exists. A word with nothing usable is still skipped.
        if valid.sum() == 0:
            continue
        series = column[valid]
        n_valid = signal.counts[valid, j]
        periods_valid = [signal.periods[i] for i in np.flatnonzero(valid)]

        # Orient so higher = more emerging.
        x = -series if signal.decreasing else series

        rate_counts = (None, None)
        if signal.is_rate and hits_matrix is not None:
            rate_counts = (hits_matrix[valid, j], n_valid)

        # ctx is passed to EVERY method (uniform signature). It carries the
        # word (for a per-word RNG), the ACTUAL period indices of the usable
        # periods (so regressions see real gaps, not a compressed 0..k-1 axis),
        # and the full count history novelty needs (including leading zeros the
        # masked `x` dropped).
        valid_idx = np.flatnonzero(valid)
        ctx = {
            "word": signal.words[j],
            "period_idx": valid_idx.astype(float),
            "full_counts": signal.counts[:, j],
            "full_periods": signal.periods,
            "valid_mask": valid,
            "signal": signal,
        }

        try:
            result = func(x, n_valid, rate_counts, cfg, rng, ctx)
        except Exception as exc:  # keep one bad word from killing the run
            n_word_failures += 1
            if n_word_failures <= 5:
                logger.debug("word %s failed in %s/%s: %s",
                             signal.words[j], signal.name, method_name, exc)
            continue
        if result is None:
            # "Not applicable to this signal" (e.g. GLM on a non-rate signal).
            # It is uniform across the shard, so skip this word and let the
            # unit finish empty, exactly like novelty on a non-count signal.
            # A MISSING DEPENDENCY does NOT come here: those methods raise, so
            # the unit fails loudly instead of being recorded as done empty.
            continue
        score, onset_idx, extra = result
        # Novelty indexes the FULL period array (it sees leading zeros); every
        # other method indexes its valid-only series.
        onset_periods = signal.periods if is_novelty else periods_valid
        onset = onset_periods[onset_idx] if onset_idx is not None and 0 <= onset_idx < len(onset_periods) else ""
        # Per-word count summaries for the notebook's live min-count FILTER.
        # Stored, not applied here: precompute does no count masking, so you can
        # threshold on max/mean/total count in the notebook instantly (it just
        # subsets rows) without rescoring. Computed over the usable periods.
        counts_full = signal.counts[:, j]
        usable_counts = counts_full[valid]
        row = {
            "signal": signal.name,
            "method": method_name,
            "word": signal.words[j],
            "score": float(score),
            "onset": onset,
            "p_value": float(extra["p_value"]) if "p_value" in extra else np.nan,
            # Scale-comparable PELT statistic for ranking / FDR in the notebook
            # (ranking by raw `shift` at the p-value floor ties many words).
            "observed_stat": float(extra["observed_stat"]) if "observed_stat" in extra else np.nan,
            # Streaming PELT: prefix of the MINIMUM p-value (not a latency),
            # used for the min-p that --reflag re-thresholds.
            "detect_prefix": int(extra["detect_prefix"]) if "detect_prefix" in extra else 0,
            # Streaming PELT detection LATENCY: first prefix with p < alpha at
            # the run's alpha (0 = never crossed). For latency analysis only.
            "first_sig_prefix": int(extra["first_sig_prefix"]) if "first_sig_prefix" in extra else 0,
            "novelty_arrival": float(extra["novelty_arrival"]) if "novelty_arrival" in extra else np.nan,
            "max_count": float(np.nanmax(usable_counts)) if usable_counts.size else 0.0,
            "mean_count": float(np.nanmean(usable_counts)) if usable_counts.size else 0.0,
            "total_count": float(np.nansum(usable_counts)) if usable_counts.size else 0.0,
        }
        row["flagged"] = compute_flag(method_name, row, cfg)
        rows.append(row)
    if n_word_failures:
        logger.warning("%s/%s: %d word(s) failed and were skipped (first few at "
                       "DEBUG).", signal.name, method_name, n_word_failures)
    return pd.DataFrame(rows)


# ===========================================================================
# INCREMENTAL WRITER + CHECKPOINT
# ===========================================================================


def _parquet_available() -> bool:
    for engine in ("pyarrow", "fastparquet"):
        try:
            __import__(engine)
            return True
        except Exception:
            continue
    return False


class Writer:
    """Append finished units to method_scores; checkpoint in _done.json.

    The store is ``method_scores.parquet`` when a parquet engine (pyarrow or
    fastparquet) is available, otherwise it falls back to
    ``method_scores.csv.gz`` so the script still runs in a bare environment.
    Either way the whole table is rewritten with the finished unit's rows
    concatenated (parquet/csv are not appendable in place). ``_done.json``
    records every finished unit so a restart skips it. Both files are flushed
    per unit, so a kill loses at most the in-progress unit.
    """

    def __init__(self, out_dir: str):
        self.out_dir = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.use_parquet = _parquet_available()
        name = "method_scores.parquet" if self.use_parquet else "method_scores.csv.gz"
        self.scores_path = os.path.join(out_dir, name)
        if not self.use_parquet:
            logger.warning("No parquet engine found; writing %s instead.", name)
        self.done_path = os.path.join(out_dir, "_done.json")
        self.done = self._load_done()
        self.coverage_path = os.path.join(out_dir, "signal_coverage.json")
        self.coverage = self._load_coverage()

    def _load_coverage(self) -> dict:
        if os.path.exists(self.coverage_path):
            with open(self.coverage_path, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def record_coverage(self, granularity: str, signal: str, first: str, last: str):
        """Persist the period span [first, last] covered by one signal.

        The notebook uses this to window the UD evaluation per signal, so a
        signal that only starts in 2019 is not judged on UD words that emerged
        before it began.
        """
        self.coverage.setdefault(granularity, {})[signal] = {"first": first, "last": last}
        tmp = self.coverage_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.coverage, f, indent=2)
        os.replace(tmp, self.coverage_path)

    def read_scores(self) -> pd.DataFrame:
        if not os.path.exists(self.scores_path):
            return pd.DataFrame()
        return (pd.read_parquet(self.scores_path) if self.use_parquet
                else pd.read_csv(self.scores_path))

    def save_scores(self, df: pd.DataFrame):
        if self.use_parquet:
            df.to_parquet(self.scores_path, index=False)
        else:
            df.to_csv(self.scores_path, index=False)

    # Backwards-compatible private aliases.
    _read_scores = read_scores
    _save_scores = save_scores

    def _load_done(self) -> set[str]:
        if os.path.exists(self.done_path):
            with open(self.done_path, encoding="utf-8") as f:
                return set(json.load(f).get("done", []))
        return set()

    @staticmethod
    def key(granularity: str, signal: str, method: str) -> str:
        return f"{granularity}|{signal}|{method}"

    def is_done(self, granularity: str, signal: str, method: str) -> bool:
        return self.key(granularity, signal, method) in self.done

    def write_unit(self, granularity: str, signal: str, method: str, df: pd.DataFrame):
        if df is None or df.empty:
            logger.info("  %s/%s/%s produced no rows (skipped or unavailable)",
                        granularity, signal, method)
        else:
            df = df.copy()
            df.insert(0, "granularity", granularity)
            existing = self._read_scores()
            if not existing.empty:
                # Replace any stale rows for this exact unit, then append.
                mask = ~(
                    (existing["granularity"] == granularity)
                    & (existing["signal"] == signal)
                    & (existing["method"] == method)
                )
                combined = pd.concat([existing[mask], df], ignore_index=True)
            else:
                combined = df
            self._save_scores(combined)
            logger.info("  wrote %d rows for %s/%s/%s",
                        len(df), granularity, signal, method)
        self.done.add(self.key(granularity, signal, method))
        self._flush_done()

    def _flush_done(self):
        payload = {
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "done": sorted(self.done),
        }
        tmp = self.done_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        os.replace(tmp, self.done_path)


# ===========================================================================
# MAIN DRIVER
# ===========================================================================


def run_pass(writer: Writer, cfg: Config, granularity: str, signals: list[Signal]):
    for signal in signals:
        # Record the period span this signal actually covers. Signals start on
        # different dates (e.g. the hit matrices begin ~2019 while frequency and
        # cosine start ~2015), so the UD evaluation must be windowed to each
        # signal's span: a UD date outside it cannot be detected and must not
        # count for or against that signal.
        if signal.periods:
            writer.record_coverage(granularity, signal.name,
                                   signal.periods[0], signal.periods[-1])
        for method in ALL_METHODS:
            # Novelty only applies to count signals (frequency + hit); GLM only
            # to hit-rate signals. Skipping keeps empty units out of the table.
            if not _method_applies(method, signal.name):
                continue
            if writer.is_done(granularity, signal.name, method):
                logger.info("skip (done): %s/%s/%s", granularity, signal.name, method)
                continue
            logger.info("run: %s/%s/%s (%d words, %d periods: %s..%s)",
                        granularity, signal.name, method,
                        signal.values.shape[1], len(signal.periods),
                        signal.periods[0] if signal.periods else "-",
                        signal.periods[-1] if signal.periods else "-")
            df = score_signal_method(signal, method, cfg)
            writer.write_unit(granularity, signal.name, method, df)


def build_half_year_signals(cfg: Config) -> list[Signal]:
    signals: list[Signal] = []
    freq = None
    if cfg.freq_dir:
        freq = load_frequency(cfg)
        signals.append(freq)
    else:
        logger.warning("freq_dir not set; skipping the frequency signal.")

    for key, shard_dir in cfg.hit_shard_dirs.items():
        if not shard_dir or not os.path.isdir(shard_dir):
            logger.warning("hit shard dir for %r missing (%s); skipping.", key, shard_dir)
            continue
        signals.extend(load_hit_signals(cfg, key, shard_dir, "half_year"))

    if cfg.cosine_dir and os.path.isdir(cfg.cosine_dir):
        if freq is not None:
            signals.append(load_cosine(cfg, freq.words))
        else:
            logger.warning("cosine needs the frequency vocabulary; skipping cosine.")

    if cfg.zhu_shard_dir and os.path.isdir(cfg.zhu_shard_dir):
        try:
            signals.append(load_zhu_signal(cfg))
        except (FileNotFoundError, ValueError) as exc:
            logger.warning("Skipping Zhu signal: %s", exc)
    return signals


def build_month_signals(cfg: Config) -> list[Signal]:
    # Month granularity is hit signals only.
    signals: list[Signal] = []
    for key, shard_dir in cfg.hit_shard_dirs.items():
        if not shard_dir or not os.path.isdir(shard_dir):
            continue
        signals.extend(load_hit_signals(cfg, key, shard_dir, "month"))
    return signals


def build_signals(cfg: Config, granularity: str) -> list[Signal]:
    """Signals for a granularity (half_year = all; month = hit signals only).

    When ``sample_words_files`` is set, every signal is restricted to the union
    of those words (the targeted SAMPLE run). This is applied centrally so the
    unit enumeration and the per-task scoring see the identical vocabulary.
    """
    signals = build_month_signals(cfg) if granularity == "month" else build_half_year_signals(cfg)
    if cfg.sample_words_files:
        keep = load_sample_words(cfg.sample_words_files, cfg.sample_negative_file)
        signals = [subset_signal_to_words(s, keep) for s in signals]
        signals = [s for s in signals if s.values.shape[1] > 0]
    return signals


def _hit_key_for_signal(cfg: Config, signal_name: str):
    """(model_key, which) for a hit signal name, or None if it isn't one.

    which is "logrank" or "rate". Matches the names load_hit_signals emits:
    ``hit_logrank_<key>`` and ``hit_rate_<key>_k<primary_k>``.
    """
    for key in cfg.hit_shard_dirs:
        if signal_name == f"hit_logrank_{key}":
            return key, "logrank"
        if signal_name == f"hit_rate_{key}_k{cfg.primary_k}":
            return key, "rate"
    return None


def build_one_signal(cfg: Config, granularity: str, signal_name: str) -> Signal | None:
    """Build ONLY ``signal_name`` for ``granularity``, skipping every other.

    An array task scores one (granularity, signal, method, shard); building the
    whole signal list for it reloads the ~5M-word frequency .npy and re-parses
    every hit shard in EACH task. This loads just the one signal the task needs.
    Falls back to None if the name is unknown for this granularity. The
    sample-word restriction is applied identically to build_signals.
    """
    sig = None
    if granularity == "month":
        # Month = hit signals only.
        hk = _hit_key_for_signal(cfg, signal_name)
        if hk is not None:
            key, which = hk
            shard_dir = cfg.hit_shard_dirs.get(key)
            if shard_dir and os.path.isdir(shard_dir):
                logrank_sig, rate_sig = load_hit_signals(cfg, key, shard_dir, "month")
                sig = logrank_sig if which == "logrank" else rate_sig
    else:  # half_year
        if signal_name == "frequency":
            if cfg.freq_dir:
                sig = load_frequency(cfg)
        elif signal_name == "cosine_bert":
            if cfg.cosine_dir and os.path.isdir(cfg.cosine_dir) and cfg.freq_dir:
                # cosine follows the frequency vocabulary; load just the words.
                sig = load_cosine(cfg, _freq_vocab(cfg))
        elif signal_name in ("zhu_share", "zhu_score"):
            if cfg.zhu_shard_dir and os.path.isdir(cfg.zhu_shard_dir):
                sig = load_zhu_signal(cfg)
        else:
            hk = _hit_key_for_signal(cfg, signal_name)
            if hk is not None:
                key, which = hk
                shard_dir = cfg.hit_shard_dirs.get(key)
                if shard_dir and os.path.isdir(shard_dir):
                    logrank_sig, rate_sig = load_hit_signals(cfg, key, shard_dir, "half_year")
                    sig = logrank_sig if which == "logrank" else rate_sig

    if sig is None:
        return None
    if cfg.sample_words_files:
        keep = load_sample_words(cfg.sample_words_files, cfg.sample_negative_file)
        sig = subset_signal_to_words(sig, keep)
        if sig.values.shape[1] == 0:
            return None
    return sig


# ===========================================================================
# ARRAY PARALLELIZATION
# ===========================================================================
#
# One SLURM array task scores ONE unit = (granularity, signal, method,
# word-shard). Each task writes its own parquet under out_dir/parts/, so there
# is no write contention and a task resumes by skipping an existing part. A
# final --merge concatenates the parts into method_scores.parquet.
#
# Enumeration must agree between --list-units (to size the array) and the
# per-task run, so it is deterministic: signals in load order, methods in
# ALL_METHODS order, shards 0..k-1. novelty is enumerated only for the signals
# it applies to, exactly as run_pass filters it.


def _unit_id(granularity, signal, method, shard_index, shard_count):
    return f"{granularity}__{signal}__{method}__{shard_index:04d}of{shard_count:04d}"


def _freq_vocab(cfg: Config) -> list:
    """Frequency vocabulary (just the words) from freq_words.csv -- no .npy."""
    path = os.path.join(cfg.freq_dir, f"{cfg.freq_stem}_words.csv")
    return pd.read_csv(path, keep_default_na=False)["word"].astype(str).tolist()


def _hit_vocab(shard_dir: str) -> set:
    """Distinct hit-matrix words. Reads the merged <stem>_summary.csv when
    present (cheap); else scans the JSON shards."""
    summary = _find_merged_summary(shard_dir)
    if summary:
        return set(pd.read_csv(summary, keep_default_na=False,
                               usecols=["word"])["word"].astype(str))
    words = set()
    for _m, _hy, word, _n, _lrs, _hits in _iter_shard_cells(shard_dir):
        words.add(word)
    return words


def _zhu_vocab(shard_dir: str) -> set:
    """Distinct Zhu tokens. Merged <stem>_ranked.csv when present, else shards."""
    ranked = sorted(glob.glob(os.path.join(_merged_dir(shard_dir), "*_ranked.csv")))
    if ranked:
        return set(pd.read_csv(ranked[0], keep_default_na=False,
                               usecols=["word"])["word"].astype(str))
    tokens = set()
    for path in sorted(glob.glob(os.path.join(shard_dir, f"*{SHARD_SUFFIX}"))):
        with open(path, encoding="utf-8") as f:
            shard = json.load(f)
        for d in (shard.get("half_years") or {}).values():
            tokens.update(d.get("score_sum", {}).keys())
    return tokens


def signal_specs(cfg: Config, granularity: str):
    """(signal_name, n_words) per signal, computed CHEAPLY (no value matrices).

    Used by --list-units so the array size can be counted on a login node
    without loading the ~5.4M-row frequency .npy. The word counts must match
    what build_signals would produce, including the sample-word restriction,
    so the shard_count (and thus unit ids) are identical to the per-task runs.
    """
    sample = load_sample_words(cfg.sample_words_files, cfg.sample_negative_file) \
        if cfg.sample_words_files else None

    def capped(words_iterable):
        ws = {w.lower() for w in words_iterable}
        n = len(ws & sample) if sample is not None else len(ws)
        if cfg.max_words is not None:
            n = min(cfg.max_words, n)
        return n

    specs = []
    if granularity == "half_year":
        if cfg.freq_dir:
            specs.append(("frequency", capped(_freq_vocab(cfg))))
        for key, shard_dir in cfg.hit_shard_dirs.items():
            if shard_dir and os.path.isdir(shard_dir):
                hv = _hit_vocab(shard_dir)
                specs.append((f"hit_logrank_{key}", capped(hv)))
                specs.append((f"hit_rate_{key}_k{cfg.primary_k}", capped(hv)))
        if cfg.cosine_dir and os.path.isdir(cfg.cosine_dir):
            # cosine follows the frequency vocabulary
            if cfg.freq_dir:
                specs.append(("cosine_bert", capped(_freq_vocab(cfg))))
        if cfg.zhu_shard_dir and os.path.isdir(cfg.zhu_shard_dir):
            # merged ranked.csv names the signal zhu_share (score used directly)
            specs.append(("zhu_share", capped(_zhu_vocab(cfg.zhu_shard_dir))))
    else:  # month: hit signals only
        for key, shard_dir in cfg.hit_shard_dirs.items():
            if shard_dir and os.path.isdir(shard_dir):
                hv = _hit_vocab(shard_dir)
                specs.append((f"hit_logrank_{key}", capped(hv)))
                specs.append((f"hit_rate_{key}_k{cfg.primary_k}", capped(hv)))
    return specs


def enumerate_units(cfg: Config, granularities=("half_year", "month")):
    """Ordered list of units across the given granularities.

    Uses the cheap ``signal_specs`` (word counts only, no value matrices) so
    the same enumeration can be produced on a login node. Shard counts and unit
    ids match what the per-task runs compute, because both derive the word
    count the same way (including the sample-word restriction).
    """
    units = []
    for granularity in granularities:
        for signal_name, n_words in signal_specs(cfg, granularity):
            if n_words <= 0:
                continue
            shard_count = max(1, -(-n_words // cfg.word_shard_size))  # ceil
            for method in ALL_METHODS:
                if not _method_applies(method, signal_name):
                    continue
                for s in range(shard_count):
                    units.append({
                        "granularity": granularity,
                        "signal": signal_name,
                        "method": method,
                        "shard_index": s,
                        "shard_count": shard_count,
                        "id": _unit_id(granularity, signal_name, method, s, shard_count),
                    })
    return units


def run_one_unit(cfg: Config, unit: dict) -> str:
    """Score a single unit and write out_dir/parts/<id>.parquet (or .csv.gz).

    Resumes by skipping if the part already exists. Returns the part path.
    """
    parts_dir = os.path.join(cfg.out_dir, "parts")
    # Fail loudly and clearly if out_dir is not writable (a common mistake is
    # pointing out_dir at a dir owned by another user). Otherwise a permission
    # error would surface as an opaque traceback deep in the write.
    try:
        os.makedirs(parts_dir, exist_ok=True)
        probe = os.path.join(parts_dir, ".write_test")
        with open(probe, "w") as _f:
            _f.write("ok")
        os.remove(probe)
    except OSError as exc:
        raise SystemExit(
            f"Cannot write to out_dir/parts ({parts_dir}): {exc}. "
            f"Set out_dir in the config to a directory you own and can write to."
        )
    logger.info("out_dir=%s  unit=%s", cfg.out_dir, unit["id"])
    use_parquet = _parquet_available()
    ext = "parquet" if use_parquet else "csv.gz"
    part_path = os.path.join(parts_dir, f"{unit['id']}.{ext}")
    cov_path = os.path.join(parts_dir, f"{unit['id']}.coverage.json")
    if os.path.exists(part_path) and not cfg.overwrite:
        logger.info("skip (part exists): %s", unit["id"])
        return part_path

    # Load ONLY this unit's signal (not every signal for the granularity): a
    # task that rebuilt the whole list would reload the ~5M-word frequency .npy
    # and re-parse every hit shard even though it scores one signal.
    target = build_one_signal(cfg, unit["granularity"], unit["signal"])
    if target is None:
        raise ValueError(f"Signal {unit['signal']!r} not found for {unit['granularity']}.")

    df = score_signal_method(target, unit["method"], cfg,
                             shard_index=unit["shard_index"],
                             shard_count=unit["shard_count"])
    # Write ATOMICALLY: a task killed mid-write must never leave a truncated
    # part that os.path.exists() would then treat as "done" on resume. Write a
    # temp file, fsync-less os.replace (atomic on POSIX), so the part appears
    # only once it is complete.
    tmp_path = part_path + ".tmp"
    if not df.empty:
        df = df.copy()
        df.insert(0, "granularity", unit["granularity"])
        if use_parquet:
            df.to_parquet(tmp_path, index=False)
        else:
            df.to_csv(tmp_path, index=False)
    else:
        # Empty marker so the unit is treated as done on resume (0-byte file).
        open(tmp_path, "w").close()
    os.replace(tmp_path, part_path)
    # Record this signal's coverage span (shard 0 only, to avoid duplicates).
    if unit["shard_index"] == 0 and target.periods:
        cov_tmp = cov_path + ".tmp"
        with open(cov_tmp, "w", encoding="utf-8") as f:
            json.dump({"granularity": unit["granularity"], "signal": target.name,
                       "first": target.periods[0], "last": target.periods[-1]}, f)
        os.replace(cov_tmp, cov_path)
    logger.info("wrote %s (%d rows)", unit["id"], len(df))
    return part_path


def merge_parts(cfg: Config):
    """Concatenate out_dir/parts/*.parquet into out_dir/method_scores.* and
    assemble signal_coverage.json from the per-unit coverage files."""
    parts_dir = os.path.join(cfg.out_dir, "parts")
    if not os.path.isdir(parts_dir):
        raise SystemExit(f"No parts dir at {parts_dir}; run the array first.")
    use_parquet = _parquet_available()
    ext = "parquet" if use_parquet else "csv.gz"
    frames = []
    skipped = []
    for name in sorted(os.listdir(parts_dir)):
        if not name.endswith(ext):
            continue
        path = os.path.join(parts_dir, name)
        if os.path.getsize(path) == 0:
            continue  # empty marker (unit produced no rows)
        try:
            frames.append(pd.read_parquet(path) if use_parquet else pd.read_csv(path))
        except Exception as exc:
            # A task killed mid-write can leave a truncated/corrupt part. Skip
            # it (and delete it) rather than aborting the whole merge; the unit
            # is then not "done", so re-running the array regenerates it.
            skipped.append(name)
            logger.warning("Corrupt/unreadable part %s skipped (%s). Deleting so "
                           "a rerun regenerates it.", name, exc)
            try:
                os.remove(path)
            except OSError:
                pass
    if skipped:
        logger.warning("Skipped %d corrupt part file(s): %s",
                       len(skipped), ", ".join(skipped[:10]))
    if not frames:
        raise SystemExit(f"No readable non-empty part files in {parts_dir}.")
    merged = pd.concat(frames, ignore_index=True)

    # Completeness check: compare the part files on disk against the full unit
    # enumeration, so a partial run cannot quietly pass for a full table. A unit
    # is "present" if its part exists (0-byte markers count: the unit ran and
    # legitimately produced no rows). Missing and empty units are reported.
    expected = enumerate_units(cfg)
    present_ids, empty_ids = set(), set()
    for name in os.listdir(parts_dir):
        if name.endswith(ext):
            uid = name[: -(len(ext) + 1)]  # strip ".<ext>"
            present_ids.add(uid)
            if os.path.getsize(os.path.join(parts_dir, name)) == 0:
                empty_ids.add(uid)
    expected_ids = {u["id"] for u in expected}
    missing = sorted(expected_ids - present_ids)
    if missing:
        logger.warning("INCOMPLETE merge: %d of %d units have no part file. "
                       "First missing: %s", len(missing), len(expected_ids),
                       ", ".join(missing[:10]))
    if empty_ids:
        logger.info("%d unit(s) produced zero rows (empty markers): %s",
                    len(empty_ids), ", ".join(sorted(empty_ids)[:10]))
    logger.info("Completeness: %d/%d expected units present.",
                len(present_ids & expected_ids), len(expected_ids))

    # Reapply the CURRENT flag thresholds to the merged table. The parts were
    # flagged at score time; if cfg.flags changed since (or a prior --reflag
    # tuned them), merging would otherwise revert to the parts' stale flags.
    # Recomputing here keeps --merge consistent with --reflag.
    if "p_value" not in merged.columns:
        merged["p_value"] = np.nan
    merged["flagged"] = [
        compute_flag(r.method, {"score": r.score, "p_value": r.p_value}, cfg)
        for r in merged.itertuples(index=False)
    ]

    writer = Writer(cfg.out_dir)
    writer.save_scores(merged)

    # Coverage from the per-unit coverage files.
    coverage = {}
    for name in sorted(os.listdir(parts_dir)):
        if name.endswith(".coverage.json"):
            with open(os.path.join(parts_dir, name), encoding="utf-8") as f:
                c = json.load(f)
            coverage.setdefault(c["granularity"], {})[c["signal"]] = {
                "first": c["first"], "last": c["last"]}
    with open(os.path.join(cfg.out_dir, "signal_coverage.json"), "w", encoding="utf-8") as f:
        json.dump(coverage, f, indent=2)

    logger.info("Merged %d part files -> %s (%d rows). Coverage for %d signals.",
                len(frames), writer.scores_path, len(merged),
                sum(len(v) for v in coverage.values()))


def reflag(cfg: Config) -> int:
    """Recompute only the ``flagged`` column from stored scores + current flags.

    Cheap: no series are reloaded and no method is re-run. Scores, onsets and
    p-values are untouched; only the flag thresholds in ``cfg.flags`` are
    reapplied. Returns the number of rows whose flag changed.
    """
    writer = Writer(cfg.out_dir)
    df = writer.read_scores()
    if df.empty:
        logger.warning("No method_scores to reflag in %s.", cfg.out_dir)
        return 0
    if "p_value" not in df.columns:
        df["p_value"] = np.nan  # older tables without the PELT p-value column
    old = df["flagged"].to_numpy(bool) if "flagged" in df.columns else None
    df["flagged"] = [
        compute_flag(r.method, {"score": r.score, "p_value": r.p_value}, cfg)
        for r in df.itertuples(index=False)
    ]
    changed = int((old != df["flagged"].to_numpy(bool)).sum()) if old is not None else len(df)
    writer.save_scores(df)
    logger.info("Reflagged %s: %d rows, %d flags changed. (_done.json untouched.)",
                cfg.out_dir, len(df), changed)
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    # Prefer a user-made precompute_config.json; otherwise use the checked-in
    # example, whose paths are already the real cluster paths.
    default_config = os.path.join(here, "precompute_config.json")
    if not os.path.exists(default_config):
        default_config = os.path.join(here, "precompute_config.example.json")
    parser.add_argument("--config", default=default_config,
                        help="JSON config of paths/params. Defaults to "
                        "precompute_config.json, falling back to "
                        "precompute_config.example.json.")
    parser.add_argument("--out-dir", default=None, help="Override out_dir.")
    parser.add_argument("--max-words", type=int, default=None,
                        help="Limit vocabulary for a quick test run.")
    parser.add_argument("--skip-month", action="store_true",
                        help="Only run the half-year pass.")
    parser.add_argument("--reflag", action="store_true",
                        help="Recompute the flagged column from the existing "
                        "method_scores using the current flag thresholds, then "
                        "exit. Does not re-run any method or reload any series.")
    # ---- array parallelization ----
    parser.add_argument("--list-units", action="store_true",
                        help="Print every unit id (stdout) plus a summary count "
                        "(stderr), then exit.")
    parser.add_argument("--count-units", action="store_true",
                        help="Print ONLY the number of units to stdout, then "
                        "exit. Used by the submit script to size the array.")
    parser.add_argument("--granularity", choices=["half_year", "month"], default=None,
                        help="Scope enumeration / this task to one granularity. "
                        "Lets the submit script run half-year as its own array "
                        "(priority) and month as a separate one, so each stays "
                        "under a per-user job-count limit.")
    parser.add_argument("--unit-index", type=int, default=None,
                        help="Run exactly one unit by index within the chosen "
                        "--granularity (SLURM_ARRAY_TASK_ID). Writes "
                        "out_dir/parts/<id>. Enables array mode.")
    parser.add_argument("--global-unit-index", type=int, default=None,
                        help="Run one unit by GLOBAL index across both "
                        "granularities (half_year units first, then month). The "
                        "controller uses this so a batch can straddle the "
                        "half_year/month boundary. Needs --hy-count.")
    parser.add_argument("--hy-count", type=int, default=None,
                        help="Number of half_year units (the global-index split "
                        "point). Required with --global-unit-index.")
    parser.add_argument("--merge", action="store_true",
                        help="Concatenate out_dir/parts/* into method_scores and "
                        "assemble signal_coverage.json, then exit.")
    parser.add_argument("--word-shard-size", type=int, default=None,
                        help="Override Config.word_shard_size (words per task).")
    parser.add_argument("--overwrite", action="store_true",
                        help="Recompute each unit even if its part file already "
                        "exists (ignore resume). Use for a fresh run after code "
                        "or config changes made old parts stale.")
    parser.add_argument("--sample", action="store_true",
                        help="SAMPLE run: restrict every signal to the words in "
                        "sample_words_files (UD + DEA + negatives).")
    parser.add_argument("--no-sample", action="store_true",
                        help="Force the FULL vocabulary even if sample_words_files "
                        "is set in the config.")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.max_words is not None:
        cfg.max_words = args.max_words
    if args.word_shard_size is not None:
        cfg.word_shard_size = args.word_shard_size
    cfg.overwrite = args.overwrite
    # Sample toggle: --sample uses the configured word list; --no-sample forces
    # the full vocab by clearing it. Without either flag, the config decides.
    if args.no_sample:
        cfg.sample_words_files = []
    elif args.sample and not cfg.sample_words_files:
        logger.warning("--sample given but sample_words_files is empty in the config.")

    if args.reflag:
        reflag(cfg)
        return

    if args.merge:
        merge_parts(cfg)
        return

    grans = (args.granularity,) if args.granularity else ("half_year", "month")

    if args.count_units:
        # Print ONLY the integer count to stdout, so a shell can capture it
        # cleanly (the human-readable list/summary go to --list-units / stderr).
        print(len(enumerate_units(cfg, grans)))
        return

    if args.list_units:
        units = enumerate_units(cfg, grans)
        for u in units:
            print(u["id"])
        logger.info("Total units: %d  (set #SBATCH --array=0-%d)", len(units), len(units) - 1)
        return

    # Array mode: run exactly one unit (resolved from --unit-index or
    # SLURM_ARRAY_TASK_ID) and exit. The sbatch sets --unit-index per task.
    unit_index = args.unit_index
    if unit_index is None and "SLURM_ARRAY_TASK_ID" in os.environ:
        unit_index = int(os.environ["SLURM_ARRAY_TASK_ID"])
    # Global index across both granularities (half_year units first, then
    # month), used by the batch controller so one batch can span the boundary.
    gidx = args.global_unit_index
    if gidx is None and "SLURM_ARRAY_TASK_ID" in os.environ and args.hy_count is not None:
        gidx = int(os.environ["SLURM_ARRAY_TASK_ID"])
    if gidx is not None:
        if args.hy_count is None:
            raise SystemExit("--global-unit-index requires --hy-count.")
        if gidx < args.hy_count:
            gran, local = "half_year", gidx
        else:
            gran, local = "month", gidx - args.hy_count
        units = enumerate_units(cfg, (gran,))
        if not 0 <= local < len(units):
            raise SystemExit(
                f"global index {gidx} -> {gran} local {local} out of range "
                f"0..{len(units)-1}")
        run_one_unit(cfg, units[local])
        return

    if unit_index is not None:
        # Enumerate within the SAME granularity scope the submit script used to
        # size this array, so the index lines up with that array's units.
        units = enumerate_units(cfg, grans)
        if not 0 <= unit_index < len(units):
            raise SystemExit(f"unit-index {unit_index} out of range 0..{len(units)-1}")
        run_one_unit(cfg, units[unit_index])
        return

    missing = [name for name, mod in (("ruptures", rpt), ("statsmodels", sm), ("scipy", stats))
               if mod is None]
    if missing:
        # These are NOT skipped: a unit for a method needing a missing dep now
        # RAISES (so it is never recorded as done empty). Warn that such units
        # will fail until the dependency is installed.
        logger.warning("Missing deps %s; units for the methods that need them "
                       "(ols/bocpd->scipy, glm->statsmodels, pelt->ruptures) "
                       "will FAIL rather than be skipped. Install them to run "
                       "those methods.", missing)

    writer = Writer(cfg.out_dir)

    # 1) Half-year pass, in full, persisted before the month pass starts.
    logger.info("=== HALF-YEAR PASS ===")
    hy_signals = build_signals(cfg, "half_year")
    if not hy_signals:
        logger.error("No signals could be loaded. Check the paths in the config.")
        return
    run_pass(writer, cfg, "half_year", hy_signals)
    logger.info("Half-year pass complete.")

    # 2) Month pass (hit signals only) — the sacrificial pass.
    if args.skip_month:
        logger.info("Skipping month pass (--skip-month).")
        return
    logger.info("=== MONTH PASS (hit signals only) ===")
    month_signals = build_signals(cfg, "month")
    if not month_signals:
        logger.info("No hit shard dirs for a month pass; done.")
        return
    run_pass(writer, cfg, "month", month_signals)
    logger.info("Month pass complete. All done.")


if __name__ == "__main__":
    main()
