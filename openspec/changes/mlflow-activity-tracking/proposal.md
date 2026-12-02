# Proposal

## Why

Project activities currently persist configurations, models, metrics, and intermediate outputs into ad-hoc local filesystem directories (`output_path`), making multi-day SLURM training campaigns hard to monitor in real time, hard to compare across experiments, and tightly coupled to directory paths. Migrating all activities to MLflow as the single source of truth—backed by a SQLite store and an automatically managed global MLflow server—gives real-time visibility across SLURM and local runs without risking SQLite write-lock conflicts or deprecated file stores.

## What Changes

- **BREAKING**: Remove `output_path` and `executor_config` from individual activity configurations; require a predefined `run_name` on every `BaseActivity` subclass so all runs are uniquely addressable in MLflow and downstream activities consume upstream outputs by `run_name` instead of filesystem paths (`fit_job_path`, `job_path`).
- **BREAKING**: Replace directory-based persistence (`output_path/config.json`, `models/member_*/`, `results.parquet`, etc.) with MLflow as the single source of truth across all four Ringer activities (`RingerKerasTrainingJob`, `RingerCommitteeThresholdFitJob`, `RingerCommitteeInferenceJob`, `AlternativeNorm1Analysis`).
- Add MLflow tracking conventions across all activities:
  - Flatten nested activity parameters with `.` separators (`<main-field>.<sub-field>`) and log the full config as an artifact for lossless reconstruction.
  - Log metrics with `.` separators (e.g., `train.loss`, `val.loss`, `val.max_sp`), streamed live per epoch during training.
  - Log models using native MLflow utilities (`mlflow.keras.log_model()`, reloaded with `custom_objects=get_custom_objects()`).
  - Log data outputs (tables, committee JSONs, confusion matrices) as MLflow run artifacts. (Plot generation is out of scope for this port.)
- Introduce an activity registry so any `BaseActivity` subclass can be resolved dynamically by a `type` discriminator without hardcoding activity pipelines.
- Add a generic, activity-agnostic batch CLI (`neuralnet submit --manifest <yaml>`) accepting a batch manifest YAML that owns the shared `executor` configuration (including `max_parallel`), the `mlflow` tracking/server configuration, and an ordered list of activities (each specified either inline as a YAML mapping or as a path to an external YAML file).
- Implement an automated global MLflow server lifecycle across all executor modes:
  - **SLURM**: Submit one global `mlflow server --workers 1` job backed by SQLite; run activities sequentially with `--dependency=after:<server_id>` (plus `afterok:<prev_job>` and `--kill-on-invalid-dep=yes` for fail-fast cancellation); discover the server host natively via `squeue -j <server_id> -h -o "%N"` and a deterministic/configured port (zero NFS control files); submit a final `afterany` teardown job calling `scancel <server_id>` once all activity jobs finish or are canceled.
  - **Local multiprocess**: Spawn one local `mlflow server --workers 1` subprocess, execute activities sequentially with bounded `max_parallel` concurrency, cancel remaining activities on failure, and terminate the server in a `try/finally` block.
  - **Debug**: Run in-process against `sqlite://` directly without spawning a server.

## Capabilities

### New Capabilities
- `mlflow-tracking`: Standardizes MLflow SQLite tracking across all activities, including required `run_name`, dot-separated parameter flattening, dot-separated live metric logging, native `mlflow.keras.log_model()` persistence/reloading, artifact storage, and run-name-based upstream consumption.
- `batch-activity-orchestration`: Provides an activity-agnostic batch manifest schema, activity registry, fail-fast sequential execution with global `max_parallel` capping, and automated global MLflow server lifecycle management for SLURM, local multiprocess, and debug executors.

### Modified Capabilities
- `yaml-activity-framework`: Updates the `BaseActivity` contract to require `run_name`, remove `output_path` and per-activity `executor_config`, add activity type registration, and shift activity persistence and cross-activity loading from filesystem directories to MLflow runs.

## Impact

- **Dependencies**: Add `mlflow` to `pyproject.toml` and update `uv.lock`.
- **Core framework**: `src/neuralnet/workflows/base.py`, `src/neuralnet/submitit.py`, `src/neuralnet/cli.py`, new MLflow utilities and batch orchestrator modules (e.g., `src/neuralnet/mlflow.py`, `src/neuralnet/workflows/batch.py`).
- **Ringer workflows**: `src/neuralnet/workflows/ringer/training.py`, `threshold_fit.py`, `inference.py`, `alternative_norm1.py`, `cli.py`, and `src/neuralnet/models/committee.py` (loading committee models from MLflow artifacts/models).
- **Tests**: Update existing workflow integration tests (`tests/test_workflows/`) to run against temporary SQLite MLflow tracking stores and add unit/integration tests for parameter flattening, batch manifest parsing, fail-fast sequential execution, local server lifecycle, and SLURM dependency/teardown command generation.
