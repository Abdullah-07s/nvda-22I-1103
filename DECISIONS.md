# DECISIONS

## Data validation

- Duplicate dates: keep the last received copy, treating it as a correction.
- Invalid rows are dropped, not repaired, so no observation is fabricated.
- If the latest bar is invalid the decision is INVALID_DATA. With fewer valid
  rows than required (126 in training) it is INSUFFICIENT_DATA.
- Limitation: a dropped row leaves a gap. Returns and rolling windows then span
  it, and the previous row is labeled against the next valid close.

## Data versioning

- data-v1: 1139 rows, md5 bc5aaa90c8eff06abb56d13009f2a297.
- data-v2: 1259 rows, md5 17eca3c1eff911c0870caa6cc8b5cf2d.
- The DVC remote is committed in dvc-storage/, so no external service is needed.
- Retrieve v1: `git checkout data-v1 -- data/nvda.csv.dvc` then `dvc pull`.
  Return to v2: `git checkout HEAD -- data/nvda.csv.dvc` then `dvc pull`.

## Model

- Logistic regression on standardized features: CPU-friendly, gives
  probabilities, and has little capacity to overfit about 1100 rows.
- Features use past and current bars only: 1/2/3/5-day returns, 5/10-day mean
  return, 10/20-day return volatility, volume ratio, daily range, close versus
  20-day average.
- UP only if probability > 0.5.

## Evaluation and choice of C

Expanding-window walk-forward, 5 splits, minimum 100 training rows. Baseline:
UP fraction of the last 60 labels, clipped to [0.05, 0.95].

Results on the data-v1 rows. Holdout is the last 120 rows of data-v2.

| C     | Walk-forward Brier | Baseline | Skill   | Balanced acc. | Holdout Brier (baseline 0.24830) |
| ----- | ------------------ | -------- | ------- | ------------- | -------------------------------- |
| 0.001 | 0.24843            | 0.25221  | +0.0150 | 0.500         | 0.24455                          |
| 0.01  | 0.24959            | 0.25221  | +0.0104 | 0.497         | 0.24364                          |
| 0.1   | 0.25405            | 0.25221  | -0.0073 | 0.499         | 0.24504                          |
| 1     | 0.25916            | 0.25221  | -0.0276 | 0.498         | 0.24590                          |

- Chosen: C=0.01, the lowest walk-forward Brier in the planned grid
  (0.01, 0.1, 1). C=0.001 was an extra probe suggested by the AI assistant and
  scored lower; it was not adopted because it was outside the planned grid.
- The holdout was not used to choose C.
- Honest reading: balanced accuracy is about 0.50, so there is no demonstrated
  directional skill. The small Brier gain is likely from shrinking toward the
  base rate, and its significance was not tested.
- v1 and v2 walk-forward scores use different windows and are not a promotion
  comparison.

## Debugging log

1. The first v1 commit held the full file; fixed in 04dafa0.
2. `dvc push -A` wrote to C:\dvc-storage because the relative remote path
   resolved from the drive root. Rule: do not use -A.
3. The local clean-cache restore passed, but a fresh Linux clone could not pull.
   Git had converted the CRLF files in dvc-storage/ to LF, so their content no
   longer matched the DVC md5. Fix: `.gitattributes` marks dvc-storage/\*\* as
   -text and the files were re-added. Verified with a fresh clone. The old tags
   still contain the LF copies, hence the pointer-only retrieval above.
4. requirements.txt was UTF-16 and pinned pywin32 for all platforms. Re-saved
   without BOM and limited pywin32 to Windows.
5. One blank volume made pandas read the column as float, rejecting every row.
   load_bars now restores whole numbers to int; covered by tests/test_cli.py.
6. The first manifests recorded dirty: true. git_info now ignores untracked
   files and the data pointer, whose identity is recorded by md5 and tag.
7. AI advice to normalize CRLF before hashing was rejected: DVC records here
   use `hash: md5` over the raw bytes.

## Open decisions

Drift statistic and thresholds, retraining trigger, quality gate, promotion and
fallback are not yet implemented.
