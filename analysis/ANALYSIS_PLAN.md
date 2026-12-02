# Emerging Euphemism Detection — Analysis & Validation Plan

A plan for a single notebook (`analysis/emerging_analysis.ipynb`) that explores
the data, tests multiple change-point / flagging methods across all signals,
and validates them against the Urban Dictionary (UD) earliest-date lists.

The notebook only **loads precomputed artifacts and ranked outputs**. Every
heavy artifact (matrices, CPD result CSVs) is produced by the existing scripts
*before* the notebook runs, so the notebook opens fast and recomputes nothing
from the Reddit shards.

**Incremental, priority-ordered precompute.** The precompute script never
builds everything in one final dump. It writes each unit of work to disk the
moment it finishes and checkpoints it, so a killed or timed-out job still
leaves completed work behind. Work is ordered by priority:

1. **Half-year granularity, every (signal × method), persisted first.**
2. **Month granularity second** — the sacrificial pass. If it runs out of
   wall-clock time it does not touch the half-year results.

So the notebook can open mid-progress and always has at least the complete
half-year results to read; missing runs are skipped, not errors.

---

## 0. Guiding principles

- **Precompute, then read.** Scripts write artifacts to disk; the notebook
  reads CSV / NPY / JSON only. No BERT, no shard streaming in the notebook.
  Precompute is a separate python file runnable via `.sbatch`.
- **Incremental and priority-ordered.** The precompute script writes each
  (signal × method × granularity) run to disk as it finishes and checkpoints
  it; it computes the half-year pass fully before starting the month pass, so
  a timed-out month pass never costs the half-year results. The notebook reads
  whatever is present and skips what is not.
- **One notebook, ordered sections.** Data exploration first, then method
  testing, then evaluation, then cross-method agreement.
- **Methods built on every signal.** The flagging methods already in the
  notebook (OLS, GLM, CUSUM, BOCPD) stay, and PELT CPD is added as another
  method, in both its batch and streaming forms. All run on every available
  per-word time series.
- **UD dates are the new ground truth.** Replace the answer-file precision@k
  with "does the flagged onset line up with the earliest UD definition date?",
  plus precision@k against UD membership, recall split by UD pre/post, and
  precision / recall of the flagged set.

---

## 1. Inputs and artifacts

Paths live in `data_filepaths.txt`. Summary of what each artifact is and the
script that makes it:

| Artifact | Made by | Shape / contents | Role |
|---|---|---|---|
| Frequency matrix `freq.npy` (+ `freq_half_years.csv`, `freq_words.csv`, `freq_totals.csv`, `freq_meta.json`) | `frequency_matrix/freq_matrix.py` + `merge_freq_matrix.py` | `[half_years x words]` occurrence counts; per-half-year token totals | Frequency signal; vocabulary + denominator for everything else |
| Hit matrices, 3 models: `hits_drug_subreddits` (bert-base-uncased), `reddit_model_hits_drug_subreddits` (reddit BERT), `zhu_detect_drug_subreddits` (Zhu) | `masked_prediction/preprocessing/hit_matrix.py` + `merge_hit_matrix.py` | per-(half_year, word) `n_scored`, `hits_k`, `log_rank_sum`, `soft_sum` shards + merged matrices | Hit-rate signal and mean-log-rank signal |
| Cosine similarity matrices `matrices_dea_ud` (+ `metadata.json`, occurrence counts) | `cosine_similarity_drift/similarity_matrix.py` + `merge_similarity_matrix.py`, over the centroid from `drug_centroid/` | `[half_years x words]` per metric (`cosine_mean_embedding`, `std_occurrence_cosine`, `mean_embedding_norm`) | Semantic-drift signal |
| UD word lists `drug_terms_before_2015.json`, `drug_terms_2015_and_after.json` | `data_collection/taboo_list_creation` (UD scrape) | per word: `matched_drugs`, `definitions[]` each with a `date` | Evaluation ground truth (earliest UD date) |
| DEA + eval word groups `eval_words.json`, `drug_lists/dea_drug_terms.txt` | repo | labeled groups: candidate / established / comparison / anchor | Diagnostic grouping |

### 1a. Signals derived from the artifacts

Each signal is a `[half_year x word]` series fed to the methods:

1. **Frequency** — `log` occurrences per million tokens (emergence = upward shift).
2. **Hit rate @ k** — `hits_k / n_scored`, for each hit matrix model (upward).
3. **Mean log rank** — `log_rank_sum / n_scored`, for each hit matrix model
   (emergence = *downward*, rank improves).
4. **Cosine to drug centroid** — `cosine_mean_embedding`, bert-base-uncased vs
   reddit model if both centroids exist (upward).

**Primary vs diagnostic.** Several signal variants exist (3 cosine metrics; hit
rate at k = 5/10/15/20/50). "Primary" variants carry the headline summary
tables and conclusions; the rest are shown for robustness only. Primary:
`cosine_mean_embedding` and hit rate at `k = 10` (the lexical-substitution
convention). Diagnostic: `std_occurrence_cosine`, `mean_embedding_norm`, and
the other k values.

---

## 2. Precompute step (run BEFORE the notebook)

**Already done (the source matrices):** frequency matrix, the 3 hit matrices,
and the cosine matrices. The precompute step below does *not* rebuild these; it
runs the change-point / flagging methods on top of them.

**Still to compute:** the ranked method outputs for every (signal × method ×
granularity). These are the slow part, so they go in a standalone script
(`analysis/precompute_methods.py`) with an `.sbatch` wrapper, written
incrementally and in priority order.

### 2a. Incremental, priority-ordered writing

The script iterates `granularity → signal → method`, and for each finished unit:

- writes its rows into `analysis/runs/method_scores.parquet` (append/replace by
  key `granularity, signal, method, word`),
- records the unit in `analysis/runs/_done.json` (a checkpoint),
- skips any unit already in `_done.json` on restart.

Order is fixed so the useful results land first:

1. **`half_year`** — every signal, every method, fully written and checkpointed.
2. **`month`** — **hit signals only** (`hit_logrank_*`, `hit_rate_*`), since
   only the hit shards carry month labels (`RC_YYYY-MM`). Frequency and cosine
   are half-year only. Started after the half-year pass is done; this is the
   sacrificial pass: if the job hits its wall-clock limit here, the half-year
   parquet is already complete and the notebook still runs.

Within a run, write per-word as scores are produced (or in small batches) so a
mid-run kill still leaves a partial, readable run rather than nothing.

### 2b. The runs

The existing CPD scripts already write `cpd_results.csv` etc. per out-dir; the
precompute script wraps them (or imports their `analyze_word` core) so PELT and
the trend/online methods all emit into the shared `method_scores` table on the
**same per-word series**.

```bash
# PELT-batch via the existing scripts (one out-dir per signal), then folded
# into method_scores:
python change_point_detection/change_point_detection.py --freq-dir <freq_dir> --out-dir analysis/runs/freq
python change_point_detection/cpd_hit_logrank.py --shard-dir <hits_drug_subreddits>          --out-dir analysis/runs/hit_logrank_bert
python change_point_detection/cpd_hit_logrank.py --shard-dir <reddit_model_hits_drug_subreddits> --out-dir analysis/runs/hit_logrank_reddit
python change_point_detection/cpd_hit_logrank.py --shard-dir <zhu_detect_drug_subreddits>     --out-dir analysis/runs/hit_logrank_zhu
python change_point_detection/change_point_detection.py --freq-dir <freq_dir> --signal matrix --signal-npy <hits_rate_10.npy> --out-dir analysis/runs/hit_rate_bert
python change_point_detection/cpd_cosine_similarity.py --cosine-dir <matrices_dea_ud> --words-csv <freq_words.csv> --out-dir analysis/runs/cosine_bert

# OLS / GLM / CUSUM / BOCPD / PELT-stream are computed inside
# precompute_methods.py and appended to the same method_scores table.
sbatch analysis/precompute_methods.sbatch
```

### 2c. Output schema

`method_scores.parquet` (one row per word per run):

| column | meaning |
|---|---|
| `granularity` | `half_year` or `month` |
| `signal` | e.g. `frequency`, `hit_logrank_bert`, `hit_rate_bert_k10`, `cosine_bert` |
| `method` | `pelt_batch`, `pelt_stream`, `ols`, `glm`, `cusum`, `bocpd` |
| `word` | target word |
| `score` | method score (higher = more emerging) |
| `onset` | detected onset period (half-year or month label) |
| `flagged` | bool, per the method's own threshold |

The notebook reads this one table plus the per-run `cpd_meta.json` files.

---

## 3. Notebook section order

### Section A — Data exploration
- Load vocabulary, half-year axis, token totals; show corpus growth per half-year.
- Coverage: words per signal that survive eligibility; overlap of vocabularies
  across signals (freq vs hit vs cosine).
- Sanity: partial / missing half-years per signal (from each `cpd_meta.json`),
  hit nesting `hits_5 <= hits_10 <= ...`, NaN rates per cell.
- Distribution of per-word series length; example trajectories for a few
  known words from `eval_words.json`.

### Section B — Change-point / flagging method testing
All methods on all signals, at both half-year and month granularity (month read
only when present). Methods split by mode:

**Batch** (need the whole series):
- **PELT-batch** (ruptures L2) — from the CPD scripts (`cpd_results.csv`).
- **OLS** trend t-stat, **GLM** (quasi-binomial) t-stat.

**Streaming / online** (process observations as they arrive):
- **PELT-stream** — the refit-per-observation variant (`cpd_cosine_stream.py`).
- **CUSUM**, **BOCPD** — the existing online notebook methods.

PELT appears in both lists: same algorithm, batch vs streaming mode.

**Novelty (new euphemisms, not drifting ones):**
- **`novelty`** — flags a word that is absent (count 0) in every earlier period
  and then appears high (debut count >= a configurable threshold). Change-point
  methods structurally miss these "born" words (no before/after contrast in the
  masked series), so novelty covers the *new* case while the change-point
  methods cover the *emerging* case. Runs on count signals only (frequency +
  hit); skipped for cosine and Zhu (no "absent" state). onset = birth period.

**Eligibility:** there is no `min_count` per-cell mask and no "min number of
half-years" rule in precompute. A history-length rule is look-ahead bias (it
discards words that only just appeared — exactly the new euphemisms). Each
method self-limits (PELT returns nothing on a too-short series). A per-word
count **filter** (`max_count` / `mean_count` / `total_count`) is applied live in
the notebook instead, where it just subsets rows and never rescored anything.

Month granularity is run for the **hit signals only** (per-month shards);
frequency and cosine are evaluated at half-year only.

Testing of the methods themselves:
1. **Simulated truth** — reuse the notebook's `simulate(null/ramp/step)` +
   AUC benchmark so every method (incl. both PELT modes) is scored on known
   shifts under overdispersion / series-length settings.
2. **Permutation null on real data** — shuffle each word's series in time,
   confirm real-data flag rate exceeds the 5% null for each method/signal.
3. Record each method's flagged set and onset per signal and granularity.

### Section C — Evaluation against Urban Dictionary dates
Replace the answer-file precision@k with UD-date-based evaluation.

1. **Build UD ground truth.** Parse both UD JSON lists; for each word take the
   **earliest** definition `date` as the UD emergence date; map date → half-year.
   A word is a UD positive if it appears in either list. Keep `matched_drugs`
   for drilldown.
2. **Date correlation.** For flagged/emerging words that are UD positives,
   correlate the method's `onset_half_year` with the UD earliest half-year
   (scatter + Spearman; report signed lead/lag in half-years).
3. **Hit-matrix evaluation (fine-grained), per method/signal/granularity:**
   - **Precision / recall** of the flagged set against UD positives. Report a
     **partial-credit curve**: score a flag as correct when its onset is within
     a window `w` of the UD date, for `w = 0, ±1, ±2` periods, rather than
     committing to one window. Evaluate at half-year granularity first; rerun
     the same curve at month granularity (hit signals only) when present.
   - **Not-a-drug-word words:** of flagged words that are *not* UD positives,
     how many onset pre- vs post- the UD reference period; finer breakdown by
     date bin. Pre/post split done at half-year first, then month.
   - **Of UD pre/post words, how many were flagged** (recall split by whether
     the UD date is before/after 2015, matching the two UD list files).
   - **Precision@k** — top-k flagged words, fraction appearing in UD, for
     `k in [5,10,25,50,100,250,500]`; plus average precision.
4. Summary table: one row per (signal, method, granularity) with AP, P@k,
   recall, and median onset lead/lag vs the UD date.

### Section D — Cross-method / cross-signal agreement
- Do the methods agree? Spearman between method scores within a signal;
  top-k overlap / Jaccard of flagged sets.
- Do the signals agree? Same word ranked across signals; overlap of emerging
  sets. Specifically check **does bert-base-uncased beat the reddit model**
  (and Zhu) on the UD evaluation — compare their hit-logrank runs head to head.
- Stability: A-vs-B style rank correlation where two comparable runs exist.
- Lookup helper: given a word, show its series, onset, score and flag across
  every signal and method, plus its UD earliest date.

---

## 4. Deliverables
- `analysis/emerging_analysis.ipynb` reorganized into Sections A–D above.
- Precomputed run dirs under `analysis/runs/` (one per signal) and, if adopted,
  a `method_scores` table per signal.
- A UD-ground-truth helper (date → half-year, earliest date per word) used by
  Section C.

## 5. Decisions (resolved)
- **Flagging methods** move out of the notebook into `precompute_methods.py`;
  the notebook is read-only.
- **Granularity:** half-year is primary and computed first; month is a second,
  sacrificial pass for both change-point and evaluation.
- **Partial credit:** report a curve over windows `w = 0, ±1, ±2` periods, not
  a single fixed window.
- **Primary vs diagnostic signals:** primary = `cosine_mean_embedding` and hit
  rate `k = 10`; everything else diagnostic (see Section 1a).
- **Batch vs streaming:** batch = OLS, GLM, PELT-batch; streaming = CUSUM,
  BOCPD, PELT-stream (PELT is in both as different modes).

## 6. Open questions
- None outstanding. `method_scores` is stored as parquet.
