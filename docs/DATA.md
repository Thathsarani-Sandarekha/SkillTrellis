# historical course enrollment collaborative filtering

**Implemented:** bounded-memory MOOCCubeX learner-record adapter, deterministic
hash cohort sampling, chronology-aware item-item CF training, frozen popularity
baseline, held-out validation/test evaluation, provenance metadata, joblib model
artifact, API read-only aggregate report, frontend research panel and tests.

**Not implemented:** deployment of the CF model as the production recommender,
LightGBM LambdaMART, live skill/assessment feature joins on public data,
course availability timelines, reliable negative exposure labels, or causal
claims about learning outcomes.

## Why item-item collaborative filtering?

MOOCCubeX has user enrollment histories and enrollment timestamps. Course
co-enrollment frequencies provide a conventional implicit collaborative signal
without inventing graded relevance labels. The model forms a sparse binary
learner-course matrix from the **training window only**, calculates sparse
co-enrollment cosine similarities with a shrinkage term, and keeps a limited
number of neighboring courses per item. It excludes previously enrolled items
at prediction time and falls back to training popularity when no similar items
are observed. The exact scoring implementation lives in `training/model.py`.

This **learns from interaction history** but it is not a learned-to-rank model
and it does not learn prerequisite rules. Groq has no training or ranking role.

## Dataset and research-use considerations

- Original source: <https://github.com/THU-KEG/MOOCCubeX> and its documented
  `entities/user.json` download. **Download only that user file** (not all 21 GB
  of exercise logs). Repository lists `user.json` as approximately 770 MB.
- Dataset documentation: <https://github.com/THU-KEG/MOOCCubeX/blob/main/docs/user-en.md>
  describes `id`, `course_order`, and parallel `enroll_time` arrays.
- The upstream repository displays a GPL-3.0 repository license, but that
  should **not** be assumed to settle the redistribution rights of raw
  learner-level records. Follow upstream terms and privacy requirements. Do
  not check the data or derived individual trajectories into GitHub.
- Data was collected from MOOC platforms, **not a SkillTrellis US tech catalog**.
  Learner country, intended career, and assessment knowledge cannot be inferred
  from enrollment records. IDs are kept separate from the fictional demo.
- Course selection is not a success label. We evaluate next-course enrollment,
  not course completion, learning efficacy, or personalization uplift.
- The exporter drops demographic fields, pseudonymizes user IDs, and writes
  SHA256 provenance metadata; **pseudonyms are not guaranteed anonymization**.
  A private `--salt` is recommended and must never be committed.
- Naive `enroll_time` strings are interpreted as UTC; source timezone is
  unverified. This may matter for events around cutoff boundaries.

## Quick smoke run — no public dataset necessary

From `SkillTrellis/backend` (with `skilltrellis_env` active):

```powershell
python -m pytest -q
python -m training.run --events data/training/enrollments.synthetic.csv --origin synthetic_fixture --train-end 2025-01-31T23:59:59Z --valid-end 2025-02-28T23:59:59Z --output reports/cf_experiment.json --model-path models/item_cf.joblib
```

Then reload the **Admin analytics** page. The new **Collaborative filtering
research** card explicitly labels this as an artificial smoke test.

## Operator-supplied public data run

Download `entities/user.json` from the upstream project to
`backend/data/external/user.json`. It may be a large file. Do not rename
an unrelated dataset to bypass source checks.

```powershell
cd SkillTrellis\backend
python -m training.prepare --source data/external/user.json --output data/external/mooccubex_enrollments.csv --sample-fraction 0.05 --salt "YOUR_PRIVATE_RANDOM_SALT"
python -m training.run --events data/external/mooccubex_enrollments.csv --origin operator_supplied_mooccubex --output reports/cf_experiment.json --model-path models/item_cf.joblib
```

In PowerShell, the salt appears in terminal history; supply a non-identifying
value and do not commit command transcripts. The 5% sample is deterministic
by hashed user ID, not by source order. If fewer than a few hundred evaluable
learners remain or there are too few co-enrollments, increase the fraction.
**Never call this a valid model comparison without inspecting the final report**.
The tool computes timestamps using temporal quantiles unless explicitly given
`--train-end` / `--valid-end` ISO timestamps.

## Evaluation protocol

1. De-duplicate learner-course enrollments by earliest dated occurrence;
   reject missing learner IDs, course IDs and unzoned normalized CSV dates.
2. Globally split **by event timestamp** into training, validation and test.
   Fit the item-item similarity matrix, item universe and popularity prior
   only from events at or before the training cutoff.
3. Validation user history is known **as of training cutoff**; validation
   positives are new enrollments in the subsequent window.
4. Test user history can include validation-period events **as of validation
   cutoff**. The item-item similarity matrix and popularity prior remain frozen
   at training cutoff. Do not tune thresholds or shrinkage on test.
5. Only train-observed course IDs are rankable. Record excluded future
   enrollments for unknown items rather than silently claiming cold-item
   performance. This estimates a **warm-item** recommendation task.
6. Predict each evaluable learner's Top-K unseen courses. Report macro
   Precision@K, Recall@K, NDCG@K, coverage, p50/p95 local ranking latency,
   and separate warm/cold user NDCG. Compare with the same frozen popularity
   baseline, same catalog and same held-out positives.
7. Exclude the user's already enrolled courses. Users with no known-item
   history use the popularity fallback. If there are no eligible future
   positives in a window, metrics are `null`, **not zero or perfect**.

**Key limitations:** No impression logs, so missing interactions are not
proven negatives; no publication-time course availability, so training-observed
item set is only a proxy; source learner selection may be biased; labels are
*enrollments*, which may be driven by advertising or other factors. This
research model does not validate recommendations on SkillTrellis's 19 synthetic
courses. Offline ranking times exclude HTTP, database and model-load overhead.

## Files and outputs

| File | Purpose |
|---|---|
| `backend/training/prepare.py` | MOOCCubeX JSON streaming/normalization and provenance metadata |
| `backend/training/experiment.py` | Time-aware splitting, fair baseline and quality metrics |
| `backend/training/model.py` | Sparse shrunken-cosine item-item CF model |
| `backend/training/run.py` | CLI training, evaluation, artifact output |
| `backend/training/fixture.py` | Deterministic artificial events for CI only |
| `backend/tests/test_training.py` | Chronology, source parsing, cold-start and model round-trip tests |
| `backend/data/training/enrollments.synthetic.csv` | Labeled synthetic test fixture; safe to commit |
| `backend/data/external/*` | Ignored operator data; never commit |
| `backend/models/*.joblib` | Ignored model artifact; offline-use only |
| `backend/reports/cf_experiment.json` | Local aggregate diagnostics read by admin UI; ignored |

Only use `joblib.load` on artifacts you created and trust; pickled artifacts are
not safe to deserialize from untrusted sources.
