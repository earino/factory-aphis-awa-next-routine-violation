---
license: other
license_name: upstream-terms-preserved
license_link: LICENSE.md
task_categories:
- tabular-classification
configs:
- config_name: default
  data_files:
  - split: train
    path: extract/public/train.csv
  - split: validation
    path: extract/public/eval.csv
  - split: test
    path: extract/private/holdout.csv
---

<!-- dataset-factory:links -->
**Dataset Factory · v-c403a5178239279b**

[Dataset website](https://earino.github.io/factory-aphis-awa-next-routine-violation/versions/v-c403a5178239279b/) · [GitHub release](https://github.com/earino/factory-aphis-awa-next-routine-violation/releases/tag/v-c403a5178239279b) · [Hugging Face](https://huggingface.co/datasets/earino/factory-aphis-awa-next-routine-violation/tree/v-c403a5178239279b) · [Catalogue](https://earino.github.io/dataset-factory-site/)

Artifact: e7e42c7496b9e2f5d659b479a90e29a604b634475acc37357adc7056ae6828b2
<!-- /dataset-factory:links -->

# Will a USDA-licensed animal facility's next routine Animal Welfare Act inspection find a noncompliant item?

Given a facility's most recent routine Animal Welfare Act inspection record, will its next routine inspection find at least one noncompliant item?

Derived from Data Liberation Project and Big Local News (derived from USDA APHIS Animal Care records). This is not its official product.

Prediction time: The date of the selected routine inspection (web_inspectionDate), before the inspector records current findings; predictors are the most recent prior routine inspection report fields and static license attributes.

Evaluation scope: `retrospective_research`. Public validation is development data. The downloadable labeled holdout is public; it is not cryptographically sealed. No final holdout benchmark score is claimed.

## Measured baseline

The existing runner was used unchanged on public validation. See `evaluation.json` for rows, controls, per-year results and limitations.

```json
{
  "full_model": {
    "auc": 0.7112919741733869,
    "brier": 0.11607561270925189
  },
  "majority_prior": {
    "auc": 0.5,
    "brier": 0.13019534727534085
  },
  "calendar_identity": {
    "auc": 0.5,
    "brier": 0.13019534727534085
  },
  "persistence": {
    "auc": 0.6387040179372805,
    "brier": 0.14928732183045762
  }
}
```

## Limitations

- The DLP CSV is a third-party scrape and PDF parse of APHIS reports; extraction errors and occasional wrong-PDF links are possible, as the DLP itself caveats.
- APHIS posts inspection reports with a lag (often about four weeks, sometimes longer), so the most recent months are incomplete; the release ends at 2024-12-31.
- Inspection frequency is risk-based and targeted by compliance history, so the sample is not a random audit of all facilities and the label is conditional on being inspected.
- The prior inspection's NCI counts are lagged outcomes; the task is a forward prediction, not a causal estimate of the effect of prior violations.
- The binary label pools direct, critical, and non-critical NCIs and does not distinguish severity; teachable moments are excluded.
- The source contains facility names and addresses; the released feature set excludes names and street addresses, but the source is business-identifying.
- The combined CSV is CC BY-SA 4.0; any redistribution of the derived data must preserve attribution and share-alike, even if our code is released under CC0.
- The data are current-vintage retrospective and do not prove that the same fields were available in real time at each historical inspection.
- The one-per-facility random sample discards repeat inspections, so it does not model within-facility dynamics beyond the single prior record.
- The DLP CSV is a third-party scrape and PDF parse of APHIS reports; extraction errors and occasional wrong-PDF links are possible.
- APHIS posts inspection reports with a lag, so the most recent months can be incomplete; the documented release ends at 2024-12-31.
- Prior inspection NCI counts are lagged outcomes; the task is a forward prediction, not a causal estimate of the effect of prior violations.
- The source contains facility names and addresses; released features exclude names and street addresses, but the source is business-identifying.
- The combined CSV is CC BY-SA 4.0; redistribution of derived data must preserve attribution and share-alike.
- The one-per-facility random sample discards repeat inspections and does not model within-facility dynamics beyond the single prior record.
- Selected facilities whose current NCI counts are indeterminate are excluded rather than assigned a negative label.
- No publication dates or reporting lag are known; timing observations are empty rather than invented.
- No uncertainty interval; observed differences do not establish universal headroom

## Loading and reproduction

Verify all downloaded files with `verify_dataset.py`. CSV splits live under `extract/`; `meta.json` declares the target and identifiers. `MANIFEST.json` binds data, source snapshot, code and measured evidence.

To reconstruct without network source drift, extract `source-snapshot.tar.gz` into a new cache directory, install `reproduction/requirements.txt` in an isolated Python environment, then run `python reproduction/dataset_run.py --output NEW_EMPTY_DIRECTORY --source-cache CACHE_DIRECTORY`. Compare the qualification artifact digest with this manifest. This performs full validation and baseline evaluation and may need worker resources.

See `LICENSE.md` for source terms and preserved attribution.
