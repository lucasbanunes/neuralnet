# Tasks

## 1. Dependencies & MLflow Core Utilities

- [ ] 1.1 Add `mlflow` to `pyproject.toml`, update `uv.lock` via `uv lock`, and verify `uv run python -c "import mlflow"` succeeds
- [ ] 1.2 Create `src/neuralnet/mlflow.py` with `MLflowConfig` (SQLite `tracking_dir`, `experiment_name`, optional `port`, `server_timeout_min`, `server_cpus`, `server_partition`, `health_timeout_sec`), `MLflowRuntimeContext`, dot-separated `flatten_params()`, and `resolve_run_by_name()` (failing clearly on missing or ambiguous `run_name`), and verify with unit tests in `tests/test_mlflow.py`
- [ ] 1.3 Add `MLflowMetricsCallback` (Keras callback streaming `train.*` and `val.*` metrics per epoch) and MLflow model save/load helpers wrapping `mlflow.keras.log_model` and `mlflow.keras.load_model(..., custom_objects=get_custom_objects())`, and verify round-trip logging/loading of floating-point, custom fixed-point, and HGQ2 models in `tests/test_mlflow.py`
- [ ] 1.4 Implement SLURM and local MLflow server lifecycle helpers in `src/neuralnet/mlflow.py` (deterministic/configured port computation, `squeue -j <server_id> -h -o "%N"` host discovery, `/health` readiness polling, `SIGTERM`-safe SLURM server wrapper, `scancel` teardown callable, and `local` subprocess context manager), and verify local server start/health/shutdown and mocked SLURM discovery/teardown in `tests/test_mlflow.py`

## 2. BaseActivity Contract, Activity Registry & Executor Updates

- [ ] 2.1 Refactor `src/neuralnet/workflows/base.py` to remove `output_path` and `dump_config()`, require non-empty `run_name`, add an activity registry (`register_activity` / `resolve_activity`), update `BaseActivity.submit(executor, mlflow_ctx, dependency_job_ids=None)` to return submitted job handles, and update `register_activity_command` to accept MLflow tracking CLI options for standalone `debug` execution; verify with unit tests in `tests/test_workflows/test_base_activity.py`
- [ ] 2.2 Update `src/neuralnet/submitit.py` to support `max_parallel` (mapping to `slurm_array_parallelism` on SLURM and bounded concurrency on `LocalExecutor`) and helpers for attaching SLURM `--dependency` (`after:`, `afterok:`, `afterany:`) and `--kill-on-invalid-dep=yes`; verify with unit tests in `tests/test_submitit.py`

## 3. Generic Batch Manifest & Orchestrator CLI

- [ ] 3.1 Create `src/neuralnet/workflows/batch.py` with `BatchManifest(YamlBaseModel)` supporting shared `executor`, `mlflow`, and `activities` entries given as either inline YAML mappings or external YAML file paths resolved via the activity registry, and verify parsing and unknown-type rejection in `tests/test_workflows/test_batch.py`
- [ ] 3.2 Implement `BatchOrchestrator.submit()` in `src/neuralnet/workflows/batch.py` for all three executor modes: SLURM (1 global server job, sequential `after:<server>,afterok:<prev>` with `--kill-on-invalid-dep=yes`, final `afterany` `scancel` teardown job), `local` (1 local server subprocess with `try/finally` cleanup, fail-fast sequential execution with bounded `max_parallel`), and `debug` (direct `sqlite://`, fail-fast sequential execution); register `neuralnet submit --manifest <path>` in `src/neuralnet/cli.py` and verify fail-fast, local server teardown, and mocked SLURM dependency graphs in `tests/test_workflows/test_batch.py`

## 4. Port Ringer Activities & Specialist Committee to MLflow

- [ ] 4.1 Port `RingerKerasTrainingJob` in `src/neuralnet/workflows/ringer/training.py` (register as `ringer.training`, remove `executor_config`/`output_path`, log parent run params + `config.json`, stream per-epoch `train.*`/`val.*` metrics and `mlflow.keras.log_model` to nested child runs, aggregate `all_models_results.parquet` and `selected_models.parquet` in `post_training()` from MLflow child runs) and update `tests/test_workflows/test_ringer.py` and `tests/test_workflows/test_ringer_quantization.py` to verify
- [ ] 4.2 Add `BinnedSpecialistCommittee.from_mlflow_run(...)` in `src/neuralnet/models/committee.py` (reconstructing specialist models with `custom_objects=get_custom_objects()`, bins, preprocessing, and decision thresholds from MLflow run artifacts) and port `RingerCommitteeThresholdFitJob` in `src/neuralnet/workflows/ringer/threshold_fit.py` (register as `ringer.threshold_fit`, replace `fit_job_path` with `fit_run_name`, log flattened params, `config.json`, dot-separated committee metrics, confusion matrices, `results.parquet`, `committee_results.json`, and `{op_point}.json` artifacts to MLflow); verify in `tests/test_workflows/test_ringer.py`
- [ ] 4.3 Port `RingerCommitteeInferenceJob` in `src/neuralnet/workflows/ringer/inference.py` (register as `ringer.inference`, replace `job_path` with `threshold_fit_run_name`, stream predictions via `sink_parquet` into a temp directory and log `inference_results.parquet` + summary metrics to MLflow) and verify end-to-end training -> threshold-fit -> inference via `run_name` in `tests/test_workflows/test_ringer.py`
- [ ] 4.4 Port `AlternativeNorm1Analysis` in `src/neuralnet/workflows/ringer/alternative_norm1.py` (register as `ringer.alternative_norm1`, log flattened params, `config.json`, `results.csv`, `README.md`, quantized parquet artifacts, and summary metrics to MLflow) and update `tests/test_workflows/test_alternative_norm1.py` to verify

## 5. End-to-End Verification

- [ ] 5.1 Run an end-to-end `BatchManifest` integration test in `tests/test_workflows/test_batch.py` chaining `ringer.training` -> `ringer.threshold_fit` -> `ringer.inference` -> `ringer.alternative_norm1` (mixing inline and external YAML declarations) under both `debug` and `local` executors and verify all MLflow runs, flattened params, live metrics, models, and artifacts
- [ ] 5.2 Run `uv run pytest`, `uv run ruff check .`, and `uv run ruff format --check .` and verify all tests and lint checks pass cleanly
