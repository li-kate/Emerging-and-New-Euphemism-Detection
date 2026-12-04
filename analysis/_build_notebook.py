"""Generate emerging_analysis.ipynb from source cells (keeps the JSON valid).

Run:  python analysis/_build_notebook.py
Writes analysis/emerging_analysis.ipynb. This builder is the editable source of
the notebook; regenerate after changing a cell here.
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))


_UID = [0]


def _next_id():
    _UID[0] += 1
    return f"cell{_UID[0]:02d}"


def md(text):
    return {"id": _next_id(), "cell_type": "markdown", "metadata": {},
            "source": text.strip("\n").splitlines(keepends=True)}


def code(text):
    return {"id": _next_id(), "cell_type": "code", "metadata": {},
            "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(keepends=True)}


CELLS = []
CELLS.append(md(r"""
# Emerging-euphemism analysis

Read-only analysis of precomputed change-point / flagging method scores,
validated against Urban Dictionary (UD) earliest-date lists.

This notebook **recomputes nothing heavy**. It reads:

- `method_scores` (parquet or csv.gz) written by `precompute_methods.py`
  (one row per word per `granularity x signal x method`);
- the source matrices (frequency, hit shards, cosine) for trajectory plots and
  the data-exploration section;
- the two UD JSON lists for the ground-truth evaluation.

Sections: **A** data exploration, **B** method testing, **C** UD-date
evaluation, **D** cross-method / cross-signal agreement.
"""))

CELLS.append(md("## Config and helpers\nEdit `P` to point at the artifacts. Paths mirror `precompute_config.example.json`."))

CELLS.append(code(r'''
import json, gzip, os, re
from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

# ---- CONFIG: where the precompute output and source artifacts live ----
# Defaults follow precompute_config(.example).json. On the cluster these are the
# absolute /storage paths; locally, point them at a synced copy.
def _load_cfg():
    # Search the notebook's dir (CWD) and, if resolvable, the notebook file's
    # own folder. Try the user config first, then the checked-in example.
    search = [Path.cwd()]
    try:
        search.append(Path(__file__).resolve().parent)
    except NameError:
        pass  # __file__ is undefined inside a notebook kernel
    for base in search:
        for name in ("precompute_config.json", "precompute_config.example.json"):
            p = base / name
            if p.exists():
                with open(p) as f:
                    cfg = {k: v for k, v in json.load(f).items() if not k.startswith("_")}
                print(f"Loaded config: {p}")
                return cfg
    print("WARNING: no precompute_config(.example).json found near the notebook; "
          "paths will use defaults and files may not be found.")
    return {}

CFG = _load_cfg()
RUNS_DIR   = Path(CFG.get("out_dir", "runs"))
FREQ_DIR   = Path(CFG.get("freq_dir", ""))
FREQ_STEM  = CFG.get("freq_stem", "freq")
COSINE_DIR = Path(CFG.get("cosine_dir", ""))
HIT_DIRS   = {k: Path(v) for k, v in CFG.get("hit_shard_dirs", {}).items()}
PRIMARY_K  = CFG.get("primary_k", 10)

# UD lists + eval groups. Set these to wherever the analysis folder can see them.
# UD lists: explicit keys if set, else any *.json in sample_words_files (the
# config already lists the UD JSONs there), else bare filenames.
def _default_ud_files():
    explicit = [CFG.get("ud_before_2015"), CFG.get("ud_2015_and_after")]
    explicit = [p for p in explicit if p]
    if explicit:
        return explicit
    from_sample = [p for p in CFG.get("sample_words_files", [])
                   if str(p).lower().endswith(".json")]
    if from_sample:
        return from_sample
    return ["drug_terms_before_2015.json", "drug_terms_2015_and_after.json"]

UD_FILES = _default_ud_files()
EVAL_WORDS = CFG.get("eval_words", "../change_point_detection/eval_words.json")
# Negative-control words (sample run). A word is a NEGATIVE only if it is in
# this file AND not in UD -- UD membership always wins.
NEGATIVE_FILE = CFG.get("sample_negative_file", "")

KS_PRECISION = [5, 10, 25, 50, 100, 250, 500]
print("runs dir:", RUNS_DIR)
'''))

CELLS.append(code(r'''
def load_method_scores(runs_dir: Path) -> pd.DataFrame:
    """Load the merged method_scores, or the array parts if not merged yet.

    Prefers the merged method_scores.parquet / .csv.gz. If that is absent but
    the array wrote out_dir/parts/*, concatenate those directly so the notebook
    works before the merge job has run.
    """
    runs_dir = Path(runs_dir)
    for name in ("method_scores.parquet", "method_scores.csv.gz"):
        path = runs_dir / name
        if path.exists():
            df = pd.read_parquet(path) if name.endswith("parquet") else pd.read_csv(path)
            print(f"Loaded {len(df):,} rows from {path.name}")
            return df
    parts = runs_dir / "parts"
    if parts.is_dir():
        frames, bad = [], 0
        for p in sorted(parts.iterdir()):
            if not p.stat().st_size:
                continue
            try:
                if p.suffix == ".parquet":
                    frames.append(pd.read_parquet(p))
                elif p.name.endswith(".csv.gz"):
                    frames.append(pd.read_csv(p))
            except Exception as e:
                # Skip a part a task left truncated/corrupt mid-write.
                bad += 1
                print(f"  skipping corrupt part {p.name}: {e}")
        if frames:
            df = pd.concat(frames, ignore_index=True)
            print(f"Loaded {len(df):,} rows from {len(frames)} unmerged part files"
                  + (f" ({bad} corrupt skipped)" if bad else ""))
            return df
    raise FileNotFoundError(
        f"No method_scores.* or parts/ in {runs_dir}. Run precompute_methods.py first."
    )

def load_done(runs_dir: Path) -> set:
    p = Path(runs_dir) / "_done.json"
    if p.exists():
        return set(json.load(open(p)).get("done", []))
    return set()

def load_coverage(runs_dir: Path) -> dict:
    """Per-signal period span {granularity: {signal: {first, last}}}.

    Reads the merged signal_coverage.json, or assembles it from the per-unit
    coverage files in parts/ when the merge has not run yet.
    """
    runs_dir = Path(runs_dir)
    p = runs_dir / "signal_coverage.json"
    if p.exists():
        return json.load(open(p))
    cov = {}
    parts = runs_dir / "parts"
    if parts.is_dir():
        for f in sorted(parts.glob("*.coverage.json")):
            try:
                c = json.load(open(f))
            except Exception:
                continue  # skip a truncated coverage file
            cov.setdefault(c["granularity"], {})[c["signal"]] = {
                "first": c["first"], "last": c["last"]}
    return cov

try:
    SCORES = load_method_scores(RUNS_DIR)
    DONE = load_done(RUNS_DIR)
    COVERAGE = load_coverage(RUNS_DIR)
    print("completed units:", len(DONE))
    print("coverage:", {g: {s: f"{v['first']}..{v['last']}" for s, v in sv.items()}
                        for g, sv in COVERAGE.items()})
    print("granularities:", sorted(SCORES.granularity.unique()))
    print("signals:", sorted(SCORES.signal.unique()))
    print("methods:", sorted(SCORES.method.unique()))
except FileNotFoundError as e:
    SCORES, DONE, COVERAGE = pd.DataFrame(), set(), {}
    print("WARNING:", e)
'''))

CELLS.append(md(r"""
### Re-flagging helper (live threshold tuning)

`flagged` in `method_scores` was computed with the thresholds from the
precompute config. Changing a threshold does **not** need a precompute rerun:
the raw `score` (and `p_value` for PELT) is stored, so the flag can be
recomputed in-memory here. This mirrors `compute_flag` in `precompute_methods.py`.
"""))

CELLS.append(code(r'''
DEFAULT_FLAGS = {
    # ols/glm flag on the stored one-sided t-based p-value (NOT a 1.96 z-cut:
    # with 4-10 points the normal cutoff is anti-conservative), with score > 0
    # enforcing the upward direction. Mirrors compute_flag in precompute.
    "ols": {"p_value": 0.05},
    "glm": {"p_value": 0.05},
    "cusum": {"stat": 4.0},
    "bocpd": {"prob": 0.5},
    "pelt_batch": {"p_value": 0.05, "min_shift": 0.0},
    "pelt_stream": {"p_value": 0.05, "min_shift": 0.0},
    "novelty": {"min_count": 10.0},
}

def merge_flags(*layers):
    """Deep-merge flag layers per method, later layers winning, None = default.

    A plain {**a, **b} REPLACES a whole method's dict, dropping the keys b did
    not set. This merges key by key so a partial override keeps the rest, and
    treats an explicit None as "use the default". Layer order below is:
    DEFAULT_FLAGS -> the precompute config's flags (CFG['flags']) -> MY_FLAGS,
    so the notebook no longer silently discards the thresholds the precompute
    run actually used.
    """
    # Track whether any layer set an EXPLICIT numeric p_value for the p-value
    # methods. If none did (or they passed None), the cut falls back to the
    # config's alpha, exactly like compute_flag in precompute.
    PVAL_METHODS = ("ols", "glm", "pelt_batch", "pelt_stream")
    explicit_p = {m: False for m in PVAL_METHODS}
    out = {m: dict(th) for m, th in DEFAULT_FLAGS.items()}
    for layer in layers:
        for method, thresholds in (layer or {}).items():
            dst = out.setdefault(method, {})
            for k, v in (thresholds or {}).items():
                if v is None:              # None => keep the default / alpha
                    continue
                dst[k] = v
                if method in PVAL_METHODS and k == "p_value":
                    explicit_p[method] = True
    alpha = CFG.get("alpha", 0.05)
    for m in PVAL_METHODS:
        if not explicit_p[m]:
            out.setdefault(m, {})["p_value"] = alpha
    return out

def recompute_flags(df: pd.DataFrame, flags: dict = None) -> pd.Series:
    """Return a boolean Series re-flagging every row under `flags`.

    Fast and live: works from the stored `score` (and `p_value` for PELT), so
    tuning thresholds here never needs a precompute rerun. Mirrors
    compute_flag() in precompute_methods.py. `flags` (usually MY_FLAGS) is
    merged on top of DEFAULT_FLAGS and the precompute config's flags.
    """
    flags = merge_flags(CFG.get("flags", {}), flags)
    score = df["score"].to_numpy(float)
    pval = df["p_value"].to_numpy(float) if "p_value" in df else np.full(len(df), np.nan)
    method = df["method"].to_numpy()
    out = np.zeros(len(df), bool)
    for m, f in flags.items():
        sel = method == m
        if not sel.any():
            continue
        if m in ("ols", "glm"):
            p = pval[sel]
            out[sel] = (p < f["p_value"]) & (score[sel] > 0) & np.isfinite(p)
        elif m == "cusum":
            out[sel] = score[sel] > f["stat"]
        elif m == "bocpd":
            out[sel] = score[sel] > f["prob"]
        elif m in ("pelt_batch", "pelt_stream"):
            p = pval[sel]
            out[sel] = (p < f["p_value"]) & (score[sel] > f["min_shift"]) & np.isfinite(p)
        elif m == "novelty":
            out[sel] = score[sel] >= f["min_count"]
    return pd.Series(out, index=df.index)

# ---- Live min-count FILTER (fast; just subsets rows, never rescoring) ----
# precompute applies NO count filter, so you choose one here and it applies
# instantly to every downstream metric. Pick the column and threshold:
#   count_col in {"max_count", "mean_count", "total_count"}; MIN_COUNT = 0 off.
COUNT_COL = "max_count"
MIN_COUNT = 0.0

def apply_count_filter(df: pd.DataFrame, count_col: str = None, min_count: float = None):
    """Return df with words whose count_col >= min_count (0 = keep all)."""
    count_col = count_col or COUNT_COL
    min_count = MIN_COUNT if min_count is None else min_count
    if not min_count or count_col not in df:
        return df
    return df[df[count_col] >= min_count].copy()

# ---- LIVE TUNING CELL: edit MY_FLAGS / COUNT_COL / MIN_COUNT and re-run ----
# Everything downstream reads VIEW (flags recomputed + count-filtered). No
# precompute rerun needed: flag thresholds and the count filter are both live.
MY_FLAGS = {}            # e.g. {"cusum": {"stat": 6.0}, "novelty": {"min_count": 25}}
COUNT_COL = "max_count"  # or "mean_count" / "total_count"
MIN_COUNT = 0.0          # 0 = keep all words

if len(SCORES):
    SCORES["flagged"] = recompute_flags(SCORES, MY_FLAGS)
    VIEW = apply_count_filter(SCORES, COUNT_COL, MIN_COUNT)
    print(f"flags recomputed: {int(SCORES['flagged'].sum()):,} flagged")
    print(f"count filter {COUNT_COL} >= {MIN_COUNT}: "
          f"{len(VIEW):,}/{len(SCORES):,} rows kept")
    print("flagged by method:")
    display(VIEW[VIEW.flagged].groupby(["method"]).word.nunique().to_frame("flagged_words"))
else:
    VIEW = SCORES
'''))

# ---- Source-matrix loaders (for exploration + trajectories) ----
CELLS.append(md("## Source-matrix loaders\nUsed only for Section A exploration and trajectory plots; the method scores drive everything else."))

CELLS.append(code(r'''
def load_frequency_matrix(freq_dir: Path, stem="freq"):
    freq = np.load(Path(freq_dir) / f"{stem}.npy")
    hy = pd.read_csv(Path(freq_dir) / f"{stem}_half_years.csv")["half_year"].astype(str).tolist()
    words = pd.read_csv(Path(freq_dir) / f"{stem}_words.csv", keep_default_na=False)["word"].astype(str).tolist()
    totals = pd.read_csv(Path(freq_dir) / f"{stem}_totals.csv")
    totals["half_year"] = totals["half_year"].astype(str)
    tok = totals.set_index("half_year").reindex(hy)["total_tokens"].to_numpy(float)
    return freq, hy, words, tok

FREQ = HY = WORDS = TOK = None
if FREQ_DIR and (FREQ_DIR / f"{FREQ_STEM}.npy").exists():
    FREQ, HY, WORDS, TOK = load_frequency_matrix(FREQ_DIR, FREQ_STEM)
    print("frequency matrix:", FREQ.shape, "| half-years:", len(HY), "| words:", len(WORDS))
else:
    print("frequency matrix not reachable; Section A corpus plots will be skipped.")
'''))

CELLS.append(md("## Section A — Data exploration"))
CELLS.append(code(r'''
# A1. Corpus growth per half-year.
if TOK is not None:
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.bar(range(len(HY)), TOK / 1e9)
    ax.set_xticks(range(len(HY))); ax.set_xticklabels(HY, rotation=45)
    ax.set_ylabel("tokens (billions)"); ax.set_title("Corpus size per half-year")
    plt.tight_layout(); plt.show()
else:
    print("skipped (no frequency matrix)")
'''))

CELLS.append(code(r'''
# A2. Coverage: how many words each (granularity, signal) analyzed, from scores.
if len(SCORES):
    cov = (SCORES.groupby(["granularity", "signal", "method"])
                 .agg(words=("word", "nunique"), flagged=("flagged", "sum"))
                 .reset_index())
    display(cov.pivot_table(index=["granularity", "signal"], columns="method",
                            values="words", fill_value=0))
    print("\nFlagged counts:")
    display(cov.pivot_table(index=["granularity", "signal"], columns="method",
                            values="flagged", fill_value=0))
else:
    print("no scores loaded")
'''))

CELLS.append(code(r'''
# A3. Vocabulary overlap across signals (half-year), after the count filter.
if len(VIEW):
    hy = VIEW[VIEW.granularity == "half_year"]
    sig_words = {s: set(g.word) for s, g in hy.groupby("signal")}
    sigs = sorted(sig_words)
    M = pd.DataFrame(index=sigs, columns=sigs, dtype=float)
    for a in sigs:
        for b in sigs:
            inter = len(sig_words[a] & sig_words[b])
            M.loc[a, b] = inter / max(1, len(sig_words[a] | sig_words[b]))
    display(M.round(2))
'''))

CELLS.append(md("## Section B — Method testing"))
CELLS.append(code(r'''
# B1. Score distribution per method (half-year), log-scaled count.
if len(VIEW):
    hy = VIEW[VIEW.granularity == "half_year"]
    methods = sorted(hy.method.unique())
    fig, axs = plt.subplots(1, len(methods), figsize=(3.2*len(methods), 3), squeeze=False)
    for ax, m in zip(axs[0], methods):
        s = hy[hy.method == m]["score"].replace([np.inf, -np.inf], np.nan).dropna()
        ax.hist(s, bins=40); ax.set_title(m, fontsize=9); ax.set_yscale("log")
    fig.suptitle("Score distributions by method (half-year)")
    plt.tight_layout(); plt.show()
'''))

CELLS.append(code(r'''
# B2. Agreement between methods within a signal: Spearman of scores.
from scipy import stats as _st
def method_score_corr(signal, granularity="half_year"):
    sub = VIEW[(VIEW.signal == signal) & (VIEW.granularity == granularity)]
    wide = sub.pivot_table(index="word", columns="method", values="score")
    return wide.corr(method="spearman")

if len(VIEW):
    for sig in sorted(VIEW[VIEW.granularity=="half_year"].signal.unique())[:3]:
        print(f"\nSpearman between methods — {sig}")
        display(method_score_corr(sig).round(2))
'''))

CELLS.append(md("## Section C — Evaluation against Urban Dictionary dates"))
CELLS.append(code(r'''
# C1. Build UD ground truth: earliest definition date per word -> half-year.
def parse_ud_date(s):
    for fmt in ("%B %d, %Y", "%b %d, %Y", "%B %d %Y"):
        try:
            return datetime.strptime(s.strip(), fmt)
        except (ValueError, AttributeError):
            continue
    return None

def date_to_half_year(dt):
    return f"{dt.year}H{1 if dt.month <= 6 else 2}" if dt else None

def load_ud(files):
    rows = []
    for path in files:
        if not os.path.exists(path):
            print("UD file not found:", path); continue
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        for entry in data:
            word = str(entry.get("word", "")).strip().lower()
            dates = [parse_ud_date(d.get("date")) for d in entry.get("definitions", [])]
            dates = [d for d in dates if d]
            if not word or not dates:
                continue
            earliest = min(dates)
            rows.append({"word": word, "ud_date": earliest,
                         "ud_half_year": date_to_half_year(earliest),
                         "matched_drugs": ",".join(entry.get("matched_drugs", []))})
    cols = ["word", "ud_date", "ud_half_year", "matched_drugs"]
    ud = pd.DataFrame(rows, columns=cols)
    if len(ud):
        ud = ud.drop_duplicates("word")
    print(f"UD positives: {len(ud):,}")
    if not len(ud):
        print("WARNING: no UD words loaded. Check the UD paths in the config "
              "(ud_before_2015 / ud_2015_and_after, or the *.json entries in "
              "sample_words_files). Section C evaluation will be empty.")
    return ud

UD = load_ud(UD_FILES)
if len(UD):
    display(UD.head())

# Negative controls: words that are NOT euphemisms. Rule: a word counts as a
# negative only if it is in NEGATIVE_FILE AND not in UD (UD wins).
def load_negatives(path, ud_words):
    if not path or not os.path.exists(path):
        return set()
    neg = set()
    for line in open(path, encoding="utf-8"):
        s = line.strip().lower()
        if s and not s.startswith("#"):
            neg.add(s)
    dropped = neg & ud_words
    if dropped:
        print(f"{len(dropped)} negative word(s) are in UD -> kept as positives, "
              f"not negatives: {sorted(dropped)[:10]}")
    return neg - ud_words

NEGATIVES = load_negatives(NEGATIVE_FILE, set(UD.word) if len(UD) else set())
print(f"negative controls (after removing UD words): {len(NEGATIVES)}")
'''))

CELLS.append(code(r'''
# C2. Helpers: half-year distance, UD membership, and merge with scores.
def hy_index(label):
    m = re.fullmatch(r"(\d{4})H([12])", str(label))
    return int(m.group(1))*2 + int(m.group(2)) if m else np.nan

def period_index(label):
    """Monotone index in MONTHS for either a half-year (YYYYH1/H2) or a month
    (YYYY-MM) label, so onsets and UD dates are comparable across granularities.

    Half-year Hn maps to its FIRST month ((n-1)*6 + 1), so a month onset and a
    half-year UD date live on one axis and lead/lag is in months. Returns NaN
    for an unrecognized label.
    """
    s = str(label)
    m = re.fullmatch(r"(\d{4})H([12])", s)
    if m:
        year, half = int(m.group(1)), int(m.group(2))
        return year * 12 + (0 if half == 1 else 6)
    m = re.fullmatch(r"(\d{4})-(\d{2})", s)
    if m:
        return int(m.group(1)) * 12 + (int(m.group(2)) - 1)
    return np.nan

def signal_span_idx(signal, granularity="half_year"):
    """(first_idx, last_idx) in MONTHS this signal covers, or (-inf,+inf).

    Signals start on different dates (hit matrices ~2019; frequency/cosine
    ~2015). A UD word that emerged outside a signal's span cannot be detected
    by it, so it must be excluded from that signal's evaluation. Uses
    period_index so the half-year and month passes share one month axis.
    """
    cov = COVERAGE.get(granularity, {}).get(signal)
    if not cov:
        return (-np.inf, np.inf)
    return (period_index(cov["first"]), period_index(cov["last"]))

def _ud_date_month_index(dt):
    """Month-axis index (year*12 + month-1) from a UD datetime, matching
    period_index of a month label. NaT -> NaN."""
    if dt is None or pd.isna(dt):
        return np.nan
    return int(dt.year) * 12 + (int(dt.month) - 1)

def eval_frame(signal, method, granularity="half_year"):
    sub = VIEW[(VIEW.signal==signal) & (VIEW.method==method)
                 & (VIEW.granularity==granularity)].copy()
    sub["word_lc"] = sub.word.str.lower()
    ud_cols = ["word", "ud_half_year"] + (["ud_date"] if "ud_date" in UD.columns else [])
    merged = sub.merge(UD[ud_cols], left_on="word_lc",
                       right_on="word", how="left", suffixes=("", "_ud"))
    # Month axis for both onset and UD so the MONTH pass evaluates too (the old
    # hy_index returned NaN for "2019-03" labels, leaving Section C half-year
    # only). lead_lag is then in months (+: flagged after UD).
    merged["onset_idx"] = merged["onset"].map(period_index)
    if granularity == "month" and "ud_date" in merged.columns:
        # Month pass: use the UD definition's ACTUAL month, not the half-year
        # anchor (Jan/Jul). Otherwise a June 2019 UD date vs a 2019-06 onset
        # would show a 5-month lag purely from snapping UD to 2019H1 = January.
        merged["ud_idx"] = merged["ud_date"].map(_ud_date_month_index)
    else:
        merged["ud_idx"] = merged["ud_half_year"].map(period_index)
    merged["lead_lag"] = merged["onset_idx"] - merged["ud_idx"]
    # Window UD positives to this signal's covered span. is_ud (used by all the
    # metrics) means "a UD positive this signal could actually have detected".
    lo, hi = signal_span_idx(signal, granularity)
    in_window = merged["ud_idx"].between(lo, hi)
    merged["is_ud_any"] = merged["ud_half_year"].notna()        # UD at all
    merged["is_ud"] = merged["is_ud_any"] & in_window           # UD within span
    # Negative control: in the negatives file AND not in UD (UD wins).
    merged["is_negative"] = merged["word_lc"].isin(NEGATIVES) & ~merged["is_ud_any"]
    return merged
'''))

CELLS.append(code(r'''
# C3. Partial-credit curve: precision/recall vs onset window w (in MONTHS).
# Windows default to whole half-years (0, 6, 12 months); the old (0,1,2) meant
# "exact half-year match" three times over, since lead_lag is in months.
ONSET_LESS_METHODS = {"ols", "glm"}  # no onset -> judge these by ranking only

def partial_credit(signal, method, granularity="half_year", windows=(0, 6, 12)):
    if method in ONSET_LESS_METHODS:
        # OLS/GLM store no onset (a monotone fit crosses its mean at the axis
        # midpoint, uninformative). lead_lag would be all-NaN here, giving a
        # spurious zero precision/recall. Skip: judge them by precision_at_k.
        return pd.DataFrame()
    m = eval_frame(signal, method, granularity)
    # Restrict the precision denominator to EVALUABLE flags: a UD positive this
    # signal could detect (in-window) or a known negative control. A flagged UD
    # word that emerged OUTSIDE the signal's span is neither right nor a true
    # false positive (the signal literally could not date it), so counting it
    # as an FP would understate precision. Flags on unlabeled words are left out
    # of precision (we don't know their truth), matching precision@k semantics.
    #
    # NOTE lead_lag and the window w are in MONTHS (period_index). For the
    # half-year pass a window of w months rounds to floor(w/6) half-years; use
    # multiples of 6 for whole-half-year tolerance.
    flagged = m[m.flagged]
    evaluable = flagged[flagged.is_ud | flagged.is_negative]
    pos = m[m.is_ud]
    rows = []
    for w in windows:
        fl_ud = flagged[flagged.is_ud]
        correct = (fl_ud["lead_lag"].abs() <= w).sum()
        precision = correct / max(1, len(evaluable))   # of evaluable flags
        recall = correct / max(1, len(pos))            # of in-window UD positives
        rows.append({"signal": signal, "method": method, "w": w,
                     "flagged": len(flagged), "evaluable": len(evaluable),
                     "ud_pos": len(pos), "correct": int(correct),
                     "precision": round(precision, 3), "recall": round(recall, 3)})
    return pd.DataFrame(rows)

if len(VIEW) and len(UD):
    sig = "hit_logrank_bert" if "hit_logrank_bert" in VIEW.signal.values else sorted(VIEW.signal.unique())[0]
    parts = [partial_credit(sig, mth)
             for mth in sorted(VIEW[VIEW.signal==sig].method.unique())]
    parts = [p for p in parts if len(p)]  # drop onset-less methods (ols/glm)
    if parts:
        display(pd.concat(parts, ignore_index=True))
    print("onset-less methods (ols/glm) are judged by ranking in C4, not here.")
'''))

CELLS.append(code(r'''
# C4. Precision@k against UD membership, plus average precision.
def rank_column(method, df):
    """The column to RANK by for a method.

    PELT's `score` is the raw shift, whose units depend on the signal, and many
    words tie at the permutation p-value floor; rank by `observed_stat` (the
    scale-comparable max-upward CUSUM statistic) when present. Every other
    method ranks by `score` (t-stat, CUSUM stat, BOCPD prob, debut count).
    """
    if method in ("pelt_batch", "pelt_stream") and "observed_stat" in df and df["observed_stat"].notna().any():
        return "observed_stat"
    return "score"

def precision_at_k(signal, method, granularity="half_year", ks=KS_PRECISION,
                   labeled_only=False):
    """Precision@k and AP ranking by the method's statistic.

    Two corrections over a naive version:
    * DROP out-of-window UD words. A UD word that emerged outside this signal's
      span cannot be detected by it, so leaving it in the ranking as a
      non-positive would unfairly penalize the signal (a 2019-start signal
      judged on a 2016 UD word). We remove `is_ud_any & ~is_ud` entirely.
    * labeled_only (optional): rank ONLY labeled words (in-window UD positives
      or known negatives). On sample-run data the unlabeled pool is a mix whose
      base rate is arbitrary, so P@k over everything just reflects that pool.
      With a real frequency-matched negative set this gives a meaningful number.
    """
    m = eval_frame(signal, method, granularity)
    m = m[~(m.is_ud_any & ~m.is_ud)]            # drop out-of-window UD words
    if labeled_only:
        m = m[m.is_ud | m.is_negative]
    m = m.sort_values(rank_column(method, m), ascending=False)
    pos = m["is_ud"].to_numpy()
    rows = [{"k": k, "precision@k": pos[:k].mean() if len(pos) else np.nan,
             "hits@k": int(pos[:k].sum())} for k in ks]
    ap = (np.cumsum(pos) / np.arange(1, len(pos)+1))[pos].mean() if pos.sum() else np.nan
    return pd.DataFrame(rows), ap

if len(VIEW) and len(UD):
    tbl, ap = precision_at_k(sig, sorted(VIEW[VIEW.signal==sig].method.unique())[0])
    print("signal:", sig, "| AP:", round(ap, 3) if ap==ap else "n/a")
    display(tbl)
'''))

CELLS.append(code(r'''
# C5. Recall split by UD era, anchored at the SIGNAL's own start period.
# The split point is read from signal_coverage.json, not hardcoded: a hit
# signal that begins 2019H1 is split pre-2019 vs 2019+, while frequency/cosine
# (starting ~2015) split pre-2015 vs 2015+. The "pre" bucket here is UD words
# that emerged before the signal began but are still in its vocabulary; a
# detector cannot date an onset before its first period, so "pre" recall shows
# how often such words are nonetheless flagged (late) rather than missed.
def recall_by_era(signal, method, granularity="half_year"):
    m = eval_frame(signal, method, granularity)
    lo, _hi = signal_span_idx(signal, granularity)
    cov = COVERAGE.get(granularity, {}).get(signal, {})
    start = cov.get("first", "signal start")
    pos = m[m.is_ud_any].copy()          # use all UD words, then bucket by era
    pos["era"] = np.where(pos["ud_idx"] < lo, f"pre-{start}", f"{start}+")
    g = pos.groupby("era").agg(ud_pos=("word", "size"),
                               flagged=("flagged", "sum"))
    g["recall"] = (g["flagged"] / g["ud_pos"]).round(3)
    return g

if len(VIEW) and len(UD):
    display(recall_by_era(sig, sorted(VIEW[VIEW.signal==sig].method.unique())[0]))
'''))

CELLS.append(code(r'''
# C6. Summary table: one row per (signal, method) with AP, P@k, recall, median lead/lag.
def summary_table(granularity="half_year"):
    rows = []
    sub = VIEW[VIEW.granularity == granularity]
    for (s, mth), _ in sub.groupby(["signal", "method"]):
        m = eval_frame(s, mth, granularity)
        flagged_ud = m[m.flagged & m.is_ud]
        _, ap = precision_at_k(s, mth, granularity, ks=[50])
        pk, _ = precision_at_k(s, mth, granularity, ks=[10, 50])
        rows.append({
            "signal": s, "method": mth,
            "AP": round(ap, 3) if ap == ap else np.nan,
            "P@10": round(pk.loc[pk.k==10, "precision@k"].iloc[0], 3),
            "P@50": round(pk.loc[pk.k==50, "precision@k"].iloc[0], 3),
            "recall_ud": round(m[m.is_ud].flagged.mean(), 3) if m.is_ud.any() else np.nan,
            "median_lead_lag": flagged_ud["lead_lag"].median() if len(flagged_ud) else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["signal", "AP"], ascending=[True, False])

if len(VIEW) and len(UD):
    display(summary_table())
'''))

CELLS.append(md(r"""
### Section C7 — New euphemisms (novelty) vs UD

The change-point methods above target *emerging* (drifting) euphemisms. The
`novelty` method targets *new* ones: a word absent (count 0) in every earlier
period that then appears high. It runs on the count signals (frequency + hit).
Here we check the novelty flags against UD: do born words line up with a UD
earliest date, and how does the debut-count threshold trade precision vs count.
"""))

CELLS.append(code(r'''
# C7. Novelty flags vs UD. Vary the debut threshold live and see precision/recall.
def novelty_eval(signal, granularity="half_year", thresholds=(5, 10, 25, 50, 100)):
    base = eval_frame(signal, "novelty", granularity)   # already count-filtered via VIEW
    rows = []
    for t in thresholds:
        born = base[base["score"] >= t]                 # debut count >= t
        correct = born["is_ud"].sum()                   # born word that is a UD positive (in-window)
        ud_pos = base["is_ud"].sum()
        rows.append({"signal": signal, "threshold": t, "flagged_new": len(born),
                     "ud_hits": int(correct),
                     "precision": round(correct / max(1, len(born)), 3),
                     "recall": round(correct / max(1, ud_pos), 3)})
    return pd.DataFrame(rows)

if len(VIEW) and len(UD):
    nov_signals = [s for s in VIEW[VIEW.method=="novelty"].signal.unique()]
    if nov_signals:
        for s in nov_signals:
            print(f"\nNovelty vs UD — {s}")
            display(novelty_eval(s))
        # the actual born words, ranked by debut size, with their UD dates
        s0 = nov_signals[0]
        nov = eval_frame(s0, "novelty").sort_values("score", ascending=False)
        cols = ["word", "score", "onset", "flagged", "ud_half_year", "is_ud"]
        print(f"\nTop born words — {s0} (score = debut count):")
        display(nov[nov["score"] > 0][cols].head(25))
    else:
        print("no novelty rows (did precompute run the count signals?)")
'''))

CELLS.append(md(r"""
## Section E — Rule-based novelty + all matrices (live parameters)

The `novelty` method in `method_scores` only stores a word's **debut count**
(and only for words that were count 0 before their first appearance). A richer
rule — *"at most N before, then at least M for K consecutive periods, with a
high drug sense"* — needs the whole trajectory, which the precompute output
does not keep. The notebook already holds the frequency matrix, and the hit
summary CSVs are cheap to load, so the rule runs **here** with live parameters.

Counting uses the **frequency** matrix; the **hit** matrix is only a drug-sense
gate. (The hit matrices have a cumulative min-frequency floor, so "earlier it
was rare" is not visible in them — only in frequency.)

Cautions: a `sustain` of 1 lets one-period spikes (names, memes, news) through —
use ≥ 2. If the corpus grows a lot, a fixed `post_min` count gets easier to meet
later — consider a per-million threshold via `TOK`. `rate_min` and `logrank_max`
are separate gates (start with the hit rate; log rank is on another scale).
The rule needs at least `pre_min_periods` earlier periods, so UD words that
emerged right at the start of the frequency data cannot match.
"""))

CELLS.append(code(r'''
# E — loaders for the dense hit / cosine matrices (half-year), reusing hy_index.
HIT_KS = [5, 10, 15, 20, 50]

def load_hit_mats(shard_dir):
    """Dense [periods x words] n_scored / mean_log_rank / hits@k from the merged summary."""
    summ = sorted(Path(os.path.normpath(shard_dir)).parent.glob("*_summary.csv"))
    if not summ:
        return None
    df = pd.read_csv(summ[0], keep_default_na=False)
    df = df[df["n_scored"].astype(float) > 0]
    periods = sorted(df["half_year"].astype(str).unique(), key=hy_index)
    wcat = pd.Categorical(df["word"].astype(str))
    pcat = pd.Categorical(df["half_year"].astype(str), categories=periods)
    pi, wi = pcat.codes, wcat.codes
    shape = (len(periods), len(wcat.categories))
    def dense(col, fill):
        a = np.full(shape, fill, np.float32)
        a[pi, wi] = df[col].astype(float).to_numpy()
        return a
    H = {"periods": periods, "words": list(wcat.categories),
         "n": dense("n_scored", 0.0), "logrank": dense("mean_log_rank", np.nan)}
    for k in HIT_KS:
        if f"hits_{k}" in df:
            H[f"hits_{k}"] = dense(f"hits_{k}", 0.0)
    H["_idx"] = pd.Index(H["words"])
    return H

HITMATS = {k: m for k, d in HIT_DIRS.items() if (m := load_hit_mats(d)) is not None}
print("hit models:", {k: (len(v["periods"]), len(v["words"])) for k, v in HITMATS.items()})

def load_cosine_mats():
    for name in ("cosine_meta.json", "metadata.json"):
        p = COSINE_DIR / name
        if p.exists():
            meta = json.load(open(p))
            fn = meta.get("matrix_files", {}).get("cosine_mean_embedding", "cosine_similarity.npy")
            sim = np.load(COSINE_DIR / fn, mmap_mode="r")
            occ_fn = os.path.basename(meta.get("occurrence_counts_file")
                                      or meta.get("occurrence_count_file")
                                      or "cosine_occurrence_counts.npy")
            occ = np.load(COSINE_DIR / occ_fn, mmap_mode="r") if (COSINE_DIR / occ_fn).exists() else None
            return {"periods": [str(h) for h in meta["half_years"]], "sim": sim, "occ": occ}
    return None

COS = load_cosine_mats() if COSINE_DIR and str(COSINE_DIR) and COSINE_DIR.exists() else None
WORD_INDEX = pd.Index(WORDS) if WORDS is not None else None
'''))

CELLS.append(code(r'''
# E1. Matrix inventory: every matrix available to the notebook, with its span.
inv = []
if FREQ is not None:
    inv.append({"matrix": "frequency", "shape": FREQ.shape, "periods": f"{HY[0]}..{HY[-1]}"})
for k, H in HITMATS.items():
    for name in ["n", "logrank"] + [f"hits_{x}" for x in HIT_KS if f"hits_{x}" in H]:
        inv.append({"matrix": f"hit[{k}].{name}", "shape": H[name].shape,
                    "periods": f"{H['periods'][0]}..{H['periods'][-1]}"})
if COS:
    inv.append({"matrix": "cosine.sim", "shape": tuple(COS["sim"].shape),
                "periods": f"{COS['periods'][0]}..{COS['periods'][-1]}"})
display(pd.DataFrame(inv) if inv else pd.DataFrame({"matrix": ["(none reachable)"]}))
'''))

CELLS.append(code(r'''
# E2. Every matrix for one word, period by period (frequency + hit + cosine).
def word_matrices(word):
    w = word.lower()
    periods = sorted(set((HY or []))
                     | {p for H in HITMATS.values() for p in H["periods"]}
                     | set(COS["periods"] if COS else []), key=hy_index)
    out = pd.DataFrame(index=periods)
    if FREQ is not None and WORD_INDEX is not None and w in WORD_INDEX:
        j = WORD_INDEX.get_loc(w)
        out["freq_count"] = pd.Series(FREQ[:, j], index=HY)
        out["freq_per_M"] = pd.Series(FREQ[:, j] / TOK * 1e6, index=HY).round(3)
    for k, H in HITMATS.items():
        if w not in H["_idx"]:
            continue
        j = H["_idx"].get_loc(w)
        out[f"{k}_n"] = pd.Series(H["n"][:, j], index=H["periods"])
        out[f"{k}_logrank"] = pd.Series(H["logrank"][:, j], index=H["periods"]).round(2)
        for x in HIT_KS:
            if f"hits_{x}" in H:
                out[f"{k}_rate@{x}"] = pd.Series(
                    H[f"hits_{x}"][:, j] / np.maximum(H["n"][:, j], 1), index=H["periods"]).round(3)
    if COS is not None and WORD_INDEX is not None and w in WORD_INDEX:
        j = WORD_INDEX.get_loc(w)
        out["cosine"] = pd.Series(np.asarray(COS["sim"][:, j]), index=COS["periods"]).round(3)
        if COS["occ"] is not None:
            out["cos_occ"] = pd.Series(np.asarray(COS["occ"][:, j]), index=COS["periods"])
    return out
'''))

CELLS.append(code(r'''
# E3. Rule-based novelty (EDIT RULES and re-run). Counts on frequency; hit = gate.
MODEL = next(iter(HITMATS), None)
RULES = dict(
    pre_stat="max",         # "max" or "sum" of counts over ALL earlier periods
    pre_max=5,              # earlier only had <= this many
    pre_min_periods=2,      # require this many earlier periods, so data start != "new"
    post_min=50,            # then >= this many in every period of the window ...
    sustain=2,              # ... for this many consecutive periods (1 = a spike counts)
    rate_k=10,              # drug-sense gate: pooled hit rate @k over the window
    rate_min=0.3,           # None = no gate
    logrank_max=None,       # alternative gate: mean log rank <= this (lower = more drug-like)
)

def novelty_rules(model=MODEL, pre_stat="max", pre_max=5, pre_min_periods=2, post_min=50,
                  sustain=2, rate_k=10, rate_min=None, logrank_max=None):
    gate = rate_min is not None or logrank_max is not None
    periods, words, C = HY, np.asarray(WORDS, dtype=object), FREQ
    n = hits = lr = None
    if gate:
        H = HITMATS[model]
        common = pd.Index(WORDS).intersection(H["_idx"])
        ci, hi = WORD_INDEX.get_indexer(common), H["_idx"].get_indexer(common)
        words, C = np.asarray(common, dtype=object), FREQ[:, ci].astype(np.float32)
        pmap = np.array([H["periods"].index(p) if p in H["periods"] else -1 for p in periods])
        ok = pmap >= 0
        def take(M, fill):
            o = np.full((len(periods), len(common)), fill, np.float32)
            o[ok] = M[pmap[ok]][:, hi]
            return o
        n, hits, lr = take(H["n"], 0.0), take(H[f"hits_{rate_k}"], 0.0), take(H["logrank"], np.nan)
    C = C.astype(np.float32)
    P = len(periods)
    pre = np.maximum.accumulate(C, axis=0) if pre_stat == "max" else np.cumsum(C, axis=0)
    onset = np.full(C.shape[1], -1, int)
    for t in range(pre_min_periods, P - sustain + 1):
        win = slice(t, t + sustain)
        ok_w = (pre[t - 1] <= pre_max) & (C[win].min(0) >= post_min)
        if gate:
            if rate_min is not None:
                ok_w &= (hits[win].sum(0) / np.maximum(n[win].sum(0), 1)) >= rate_min
            if logrank_max is not None:
                ok_w &= np.nan_to_num(np.nanmean(lr[win], 0), nan=np.inf) <= logrank_max
        new = ok_w & (onset < 0)
        onset[new] = t
    sel = np.flatnonzero(onset >= 0)
    rows = []
    for j in sel:
        t = onset[j]
        r = {"word": words[j], "onset": periods[t],
             "pre_obs": float(pre[t - 1, j]), "post_min_obs": float(C[t:t + sustain, j].min())}
        if gate:
            r["post_rate"] = float(hits[t:t + sustain, j].sum() / max(n[t:t + sustain, j].sum(), 1))
            r["post_logrank"] = float(np.nanmean(lr[t:t + sustain, j]))
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df) and len(UD):
        df = df.merge(UD[["word", "ud_half_year"]], on="word", how="left")
        df["is_ud"] = df["ud_half_year"].notna()
        # period_index (months) to match Section C; onset here is a half-year
        # label, so lead_lag is in months and comparable across sections.
        df["lead_lag"] = df["onset"].map(period_index) - df["ud_half_year"].map(period_index)
    return df

# A gated rule (rate_min OR logrank_max set) needs a hit model; without one,
# novelty_rules would do HITMATS[None] and raise. Guard on the gate directly.
RULE_GATED = RULES["rate_min"] is not None or RULES["logrank_max"] is not None
CAN_RUN_NOVELTY = FREQ is not None and (not RULE_GATED or MODEL is not None)

if CAN_RUN_NOVELTY:
    NOV = novelty_rules(**RULES)
    print(f"{len(NOV):,} words match; UD hits: {int(NOV.get('is_ud', pd.Series(dtype=bool)).sum())}")
    if len(NOV):
        display(NOV.sort_values("post_min_obs", ascending=False).head(30))
        for w in NOV.sort_values("post_min_obs", ascending=False).word.head(5):
            print(f"\n=== {w} ==="); display(word_matrices(w))
else:
    print("skipped: frequency matrix unavailable, or a gate is set but no hit model is loaded")
'''))

CELLS.append(code(r'''
# E4. Sweep the rule to see the precision/recall trade-off across thresholds.
def sweep(pre_maxes=(0, 2, 5, 10), post_mins=(20, 50, 100), **fixed):
    rows = []
    for a in pre_maxes:
        for b in post_mins:
            d = novelty_rules(**{**RULES, **fixed, "pre_max": a, "post_min": b})
            hit = int(d["is_ud"].sum()) if "is_ud" in d else 0
            rows.append({"pre_max": a, "post_min": b, "flagged": len(d), "ud_hits": hit,
                         "precision": round(hit / max(1, len(d)), 3)})
    return pd.DataFrame(rows)

if CAN_RUN_NOVELTY:
    display(sweep())
else:
    print("skipped (see E3)")
'''))

CELLS.append(md("## Section D — Cross-method / cross-signal agreement"))
CELLS.append(code(r'''
# D1. Which SIGNAL carries the euphemism signal best on UD? Compare the
# per-model hit_logrank signals against each other AND against zhu / cosine
# (the other euphemism-oriented signals), by AP at a fixed depth. Frequency is
# excluded: it is a generic emergence signal, not euphemism-specific.
if len(VIEW) and len(UD):
    compare = [x for x in VIEW.signal.unique()
               if x.startswith("hit_logrank_") or x.startswith("zhu") or x.startswith("cosine")]
    rows = []
    for s in compare:
        for mth in sorted(VIEW[VIEW.signal==s].method.unique()):
            _, ap = precision_at_k(s, mth, ks=[50])
            rows.append({"signal": s, "method": mth, "AP": round(ap,3) if ap==ap else np.nan})
    if rows:
        display(pd.DataFrame(rows).pivot(index="method", columns="signal", values="AP"))
    else:
        print("no hit_logrank / zhu / cosine signals present yet")
'''))

CELLS.append(code(r'''
# D2. Flagged-set overlap across signals (Jaccard), for one method.
def flagged_overlap(method, granularity="half_year"):
    sub = VIEW[(VIEW.method==method) & (VIEW.granularity==granularity) & VIEW.flagged]
    sigs = sorted(sub.signal.unique())
    sets = {s: set(sub[sub.signal==s].word.str.lower()) for s in sigs}
    M = pd.DataFrame(index=sigs, columns=sigs, dtype=float)
    for a in sigs:
        for b in sigs:
            M.loc[a, b] = len(sets[a]&sets[b]) / max(1, len(sets[a]|sets[b]))
    return M.round(2)

if len(VIEW):
    m0 = "pelt_batch" if "pelt_batch" in VIEW.method.values else sorted(VIEW.method.unique())[0]
    print("flagged-set Jaccard across signals, method =", m0)
    display(flagged_overlap(m0))
'''))

CELLS.append(code(r'''
# D3. Lookup: one word across every signal and method, with its UD date.
def lookup(word):
    w = word.lower()
    sub = VIEW[VIEW.word.str.lower() == w][
        ["granularity", "signal", "method", "score", "onset", "flagged"]]
    ud = UD[UD.word == w] if "word" in UD.columns else UD.iloc[0:0]
    if len(ud):
        print(f"{word}: UD earliest {ud.iloc[0]['ud_date'].date()} ({ud.iloc[0]['ud_half_year']}),"
              f" drugs={ud.iloc[0]['matched_drugs']}")
    else:
        print(f"{word}: not in UD lists")
    return sub.sort_values(["granularity", "signal", "method"])

if len(VIEW):
    display(lookup("fetty"))
'''))

CELLS.append(md(r"""
## Section F — Flagged but NOT in Urban Dictionary

UD recall/precision only judges words UD already documents. The words a method
flags that are **absent from UD** are the interesting residue, and they split
two ways:

- **known negative** — in the negative-control list (and not in UD). A flag
  here is a likely **false positive**; many of these means the method is noisy.
- **unknown** — neither UD nor a negative. These are the **candidate
  discoveries**: words trending/born like a euphemism that UD has not recorded.
  Precision on UD cannot see them, so they are easy to miss.

This section lists them with onset and score, ranked by the method's own
ranking statistic (`observed_stat` for PELT, else `score`), and flags words
that multiple methods/signals agree on as the strongest candidates. All of it
respects the live flag thresholds and count filter in `VIEW`.
"""))

CELLS.append(code(r'''
# F1. For each (signal, method): how many flags are UD vs known-negative vs unknown.
def flagged_label_breakdown(granularity="half_year"):
    rows = []
    sub = VIEW[VIEW.granularity == granularity]
    for (s, mth), _ in sub.groupby(["signal", "method"]):
        m = eval_frame(s, mth, granularity)
        fl = m[m.flagged]
        n_ud = int(fl["is_ud_any"].sum())                       # flagged & in UD (any era)
        n_neg = int(fl["is_negative"].sum())                    # flagged & known negative
        n_unknown = int((~fl["is_ud_any"] & ~fl["is_negative"]).sum())
        rows.append({"signal": s, "method": mth, "flagged": len(fl),
                     "in_ud": n_ud, "known_negative": n_neg, "unknown": n_unknown,
                     "unknown_frac": round(n_unknown / max(1, len(fl)), 3)})
    return pd.DataFrame(rows).sort_values(["signal", "unknown"], ascending=[True, False])

if len(VIEW):
    display(flagged_label_breakdown())
else:
    print("no scores loaded")
'''))

CELLS.append(code(r'''
# F2. The actual flagged non-UD words for one (signal, method), ranked.
#     label = "unknown" (candidate discovery) or "known_negative" (likely FP).
def flagged_not_in_ud(signal, method, granularity="half_year", include_negatives=True,
                      top=50):
    m = eval_frame(signal, method, granularity)
    fl = m[m.flagged & ~m.is_ud_any].copy()
    if not include_negatives:
        fl = fl[~fl.is_negative]
    fl["label"] = np.where(fl.is_negative, "known_negative", "unknown")
    fl = fl.sort_values(rank_column(method, fl), ascending=False)
    cols = [c for c in ["word", "label", "score", "observed_stat", "onset",
                        "max_count", "mean_count", "total_count"] if c in fl.columns]
    return fl[cols].head(top).reset_index(drop=True)

if len(VIEW):
    # default: the euphemism-oriented signal if present, else the first one
    sigF = ("hit_logrank_bert" if "hit_logrank_bert" in VIEW.signal.values
            else sorted(VIEW.signal.unique())[0])
    methF = ("pelt_batch" if "pelt_batch" in VIEW[VIEW.signal==sigF].method.values
             else sorted(VIEW[VIEW.signal==sigF].method.unique())[0])
    print(f"Flagged but NOT in UD — signal={sigF}, method={methF}")
    out = flagged_not_in_ud(sigF, methF)
    n_unknown = int((out["label"] == "unknown").sum()) if len(out) else 0
    print(f"{len(out)} shown ({n_unknown} unknown candidates, "
          f"{len(out)-n_unknown} known negatives)")
    display(out)
'''))

CELLS.append(code(r'''
# F3. Consensus candidate discoveries: UNKNOWN words (not UD, not negative)
#     flagged across the MOST (signal, method) pairs. Agreement across
#     independent methods/signals is the strongest filter for a real find.
def consensus_discoveries(granularity="half_year", min_votes=2, top=50):
    sub = VIEW[VIEW.granularity == granularity]
    tally = {}          # word -> dict(votes, signals, methods, best onset, max score)
    for (s, mth), _ in sub.groupby(["signal", "method"]):
        m = eval_frame(s, mth, granularity)
        cand = m[m.flagged & ~m.is_ud_any & ~m.is_negative]
        for r in cand.itertuples(index=False):
            w = r.word_lc
            d = tally.setdefault(w, {"word": r.word, "votes": 0, "signals": set(),
                                     "methods": set(), "onsets": [], "max_score": -np.inf})
            d["votes"] += 1
            d["signals"].add(s); d["methods"].add(mth)
            if isinstance(r.onset, str) and r.onset:
                d["onsets"].append(r.onset)
            d["max_score"] = max(d["max_score"], float(r.score))
    rows = []
    for w, d in tally.items():
        if d["votes"] < min_votes:
            continue
        onsets = sorted(d["onsets"], key=period_index) if d["onsets"] else []
        rows.append({"word": d["word"], "votes": d["votes"],
                     "n_signals": len(d["signals"]), "n_methods": len(d["methods"]),
                     "signals": ",".join(sorted(d["signals"])),
                     "methods": ",".join(sorted(d["methods"])),
                     "earliest_onset": onsets[0] if onsets else "",
                     "max_score": round(d["max_score"], 3)})
    out = pd.DataFrame(rows)
    if len(out):
        out = out.sort_values(["votes", "n_signals", "n_methods"],
                              ascending=False).head(top).reset_index(drop=True)
    return out

if len(VIEW):
    disc = consensus_discoveries(min_votes=2)
    print(f"{len(disc)} unknown candidate(s) flagged by >= 2 (signal, method) pairs")
    display(disc)
    # inspect the top candidate across every matrix (needs Section E loaders)
    if len(disc) and "word_matrices" in dir():
        w = disc.iloc[0]["word"]
        print(f"\n=== all matrices for top candidate: {w} ===")
        display(word_matrices(w))
else:
    print("no scores loaded")
'''))

NB = {
    "cells": CELLS,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = os.path.join(HERE, "emerging_analysis.ipynb")
with open(out, "w", encoding="utf-8") as f:
    json.dump(NB, f, indent=1)
print("wrote", out, "with", len(CELLS), "cells")
