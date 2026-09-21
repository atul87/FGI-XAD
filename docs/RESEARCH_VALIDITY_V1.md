# Research Validity v1.0

This update separates development/smoke experiments from reportable real-data results.

## Research protocol

- Synthetic data is explicit (`--dataset synthetic`) and is never eligible for a final result.
- CICIDS ingestion attaches `__source_file`, `__source_day`, and `__original_row_id` to every raw row.
- CICIDS final runs default to `group_held_out`; no source-day may occur in more than one split.
- `X_val` remains server-held for global threshold calibration. Federated clients receive a local validation partition created only from their assigned training rows.
- The final test set is evaluated only after aggregation and validation threshold calibration.

## Artifacts

`experiments/milestone1_run.py --dataset cicids --final-research-run` produces:

```text
data/processed/cicids/
  preprocessor_state.json
  feature_list.json
  split_manifest.json
  run_manifest.json
  X_train.npy / X_val.npy / X_test.npy
```

The run manifest records raw-file SHA-256 checksums, environment package versions,
seed, configuration, feature list, filtering counts, timestamp, and Git revision when available.

## Validity gate

A final run fails when any of these invariants is false:

- dataset is real CICIDS rather than synthetic;
- train/validation/test indices are disjoint;
- source groups are disjoint under group-held-out splitting;
- threshold provenance says `validation`;
- no server test indices occur in a client allocation.

The runner creates preprocessing artifacts only. Baseline/VAE/FL experiment commands
must consume those artifacts and retain their run manifest; they must not regenerate
synthetic data when a processed directory is missing.
