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
    "ols": {"tstat": 1.96},
    "glm": {"tstat": 1.96},
    "cusum": {"stat": 4.0},
    "bocpd": {"prob": 0.5},
    "pelt_batch": {"p_value": 0.05, "min_shift": 0.0},
    "pelt_stream": {"p_value": 0.05, "min_shift": 0.0},
    "novelty": {"min_count": 10.0},
}

def recompute_flags(df: pd.DataFrame, flags: dict = None) -> pd.Series:
    """Return a boolean Series re-flagging every row under `flags`.

    Fast and live: works from the stored `score` (and `p_value` for PELT), so
    tuning thresholds here never needs a precompute rerun. Mirrors
    compute_flag() in precompute_methods.py.
    """
    flags = {**DEFAULT_FLAGS, **(flags or {})}
    score = df["score"].to_numpy(float)
    pval = df["p_value"].to_numpy(float) if "p_value" in df else np.full(len(df), np.nan)
    method = df["method"].to_numpy()
    out = np.zeros(len(df), bool)
    for m, f in flags.items():
        sel = method == m
        if not sel.any():
            continue
        if m in ("ols", "glm"):
            out[sel] = score[sel] > f["tstat"]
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

def signal_span_idx(signal, granularity="half_year"):
    """(first_idx, last_idx) this signal covers, or (-inf, +inf) if unknown.

    Signals start on different dates (hit matrices ~2019; frequency/cosine
    ~2015). A UD word that emerged outside a signal's span cannot be detected
    by it, so it must be excluded from that signal's evaluation.
    """
    cov = COVERAGE.get(granularity, {}).get(signal)
    if not cov:
        return (-np.inf, np.inf)
    return (hy_index(cov["first"]), hy_index(cov["last"]))

def eval_frame(signal, method, granularity="half_year"):
    sub = VIEW[(VIEW.signal==signal) & (VIEW.method==method)
                 & (VIEW.granularity==granularity)].copy()
    sub["word_lc"] = sub.word.str.lower()
    merged = sub.merge(UD[["word", "ud_half_year"]], left_on="word_lc",
                       right_on="word", how="left", suffixes=("", "_ud"))
    merged["onset_idx"] = merged["onset"].map(hy_index)
    merged["ud_idx"] = merged["ud_half_year"].map(hy_index)
    merged["lead_lag"] = merged["onset_idx"] - merged["ud_idx"]  # +: flagged after UD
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
# C3. Partial-credit curve: precision/recall vs onset window w = 0, 1, 2.
def partial_credit(signal, method, granularity="half_year", windows=(0, 1, 2)):
    m = eval_frame(signal, method, granularity)
    flagged = m[m.flagged]
    pos = m[m.is_ud]
    rows = []
    for w in windows:
        # a flagged UD word counts correct if |onset - ud| <= w
        fl_ud = flagged[flagged.is_ud]
        correct = (fl_ud["lead_lag"].abs() <= w).sum()
        precision = correct / max(1, len(flagged))     # of all flagged
        recall = correct / max(1, len(pos))            # of all UD positives
        rows.append({"signal": signal, "method": method, "w": w,
                     "flagged": len(flagged), "ud_pos": len(pos),
                     "correct": int(correct),
                     "precision": round(precision, 3), "recall": round(recall, 3)})
    return pd.DataFrame(rows)

if len(VIEW) and len(UD):
    sig = "hit_logrank_bert" if "hit_logrank_bert" in VIEW.signal.values else sorted(VIEW.signal.unique())[0]
    out = pd.concat([partial_credit(sig, mth)
                     for mth in sorted(VIEW[VIEW.signal==sig].method.unique())],
                    ignore_index=True)
    display(out)
'''))

CELLS.append(code(r'''
# C4. Precision@k against UD membership, plus average precision.
def precision_at_k(signal, method, granularity="half_year", ks=KS_PRECISION):
    m = eval_frame(signal, method, granularity).sort_values("score", ascending=False)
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

CELLS.append(md("## Section D — Cross-method / cross-signal agreement"))
CELLS.append(code(r'''
# D1. Does bert-base-uncased beat the reddit model / Zhu on UD? (hit_logrank head-to-head)
if len(VIEW) and len(UD):
    rows = []
    for s in [x for x in VIEW.signal.unique() if x.startswith("hit_logrank_")]:
        for mth in sorted(VIEW[VIEW.signal==s].method.unique()):
            _, ap = precision_at_k(s, mth, ks=[50])
            rows.append({"signal": s, "method": mth, "AP": round(ap,3) if ap==ap else np.nan})
    if rows:
        display(pd.DataFrame(rows).pivot(index="method", columns="signal", values="AP"))
    else:
        print("no hit_logrank signals present yet")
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
