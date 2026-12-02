# Design

## Context

See `proposal.md` for motivation and scope.

Today, all four workflows (`RingerKerasTrainingJob`, `RingerCommitteeThresholdFitJob`, `RingerCommitteeInferenceJob`, `AlternativeNorm1Analysis`) inherit from `BaseActivity` in `src/neuralnet/workflows/base.py`, which requires `output_path` and persists `config.json` on disk. Only `RingerKerasTrainingJob` uses `ExecutorConfig` (`submitit`: `slurm`, `local`, `debug`), fanning out member training jobs and chaining `post_training()` via SLURM `afterok`. Downstream activities (`threshold-fit`, `inference`) read upstream directories via `fit_job_path` and `job_path`. Trained models include custom fixed-point and HGQ2 Keras layers that require `custom_objects=get_custom_objects()` when reloaded.

## Goals / Non-Goals

**Goals:**
- Make MLflow (backed by SQLite) the single source of truth for all activity parameters, live metrics, Keras models, and data artifacts.
- Support real-time metric visibility during multi-day SLURM training campaigns without SQLite write-lock contention or NFS control files.
- Provide an activity-agnostic batch CLI and manifest that can orchestrate any registered `BaseActivity` sequentially with a global `max_parallel` cap and fail-fast cancellation across `slurm`, `local`, and `debug` executors.
- Enable downstream activities to consume upstream outputs solely by `run_name`.

**Non-Goals:**
- Generating or logging matplotlib/mplhep plots inside activities (deferred to a follow-up change).
- Concurrent cross-activity DAG scheduling or `${...}` templating DSLs in the batch manifest (activities execute in plain sequential manifest order).
- Backward compatibility for legacy `output_path`, `fit_job_path`, `job_path`, or per-activity `executor_config` YAML fields.

## Decisions

### 1. SQLite Backend + Single Global MLflow Server (`--workers 1`)
- **Decision**: Use an MLflow SQLite backend (`sqlite:///<tracking_dir>/mlflow.db`) with a shared artifact root (`<tracking_dir>/artifacts`) served by a single `--workers 1` `mlflow server` process for `slurm` and `local` multiprocess runs, and direct in-process `sqlite://` for `debug`.
- **Rationale**: MLflow 3.x deprecates `FileStore`, multi-day SLURM jobs require live real-time visibility in the MLflow UI (ruling out post-hoc stage-and-ingest), and `mlflow.keras.log_model()` creates first-class `LoggedModel` DB entities that work natively over HTTP without DB-to-DB replay. Using `--workers 1` guarantees a single SQLite writer even over NFS/Lustre or under heavy local multiprocess logging.
- **Alternatives considered**:
  - *MLflow FileStore*: Deprecated in MLflow 3.x and creates heavy small-file metadata pressure on HPC filesystems.
  - *Per-worker SQLite + merge*: No real-time visibility during multi-day runs and requires replaying MLflow 3 `LoggedModel` entities across databases.
  - *Direct multi-process SQLite for `local`*: Can still hit `OperationalError: database is locked` under concurrent epoch writes and is unsafe if `tracking_dir` sits on an NFS mount.

### 2. Zero-NFS-Control-File SLURM Server Lifecycle
- **Decision**: Orchestrate the SLURM MLflow server entirely through SLURM-native primitives with no coordination files on NFS:
  1. **Server job (`S`)**: Submitted first via `submitit`. Computes port as either the manifest-configured port or deterministic `10000 + (int(SLURM_JOB_ID) % 50000)`, binds `0.0.0.0:<port>`, and runs `mlflow server --backend-store-uri sqlite:///... --default-artifact-root ... --workers 1`. Handles `SIGTERM` cleanly so SQLite flushes on shutdown.
  2. **Worker discovery**: Every activity job is conditioned on `--dependency=after:<S>` and receives `(server_job_id, port)`. On startup, each worker queries `squeue -j <server_job_id> -h -o "%N"` to get the server's compute node hostname, constructs `http://<node>:<port>`, and polls `/health` until HTTP 200 before calling `mlflow.set_tracking_uri(...)`.
  3. **Sequential fail-fast chaining**: Activity `i+1` is conditioned on `--dependency=after:<S>,afterok:<activity_i_final_job_id>` with `--kill-on-invalid-dep=yes`. Within each activity, array tasks use `slurm_array_parallelism=max_parallel`, guaranteeing at most `max_parallel` tasks run globally at any moment. If any activity fails, SLURM automatically cancels all remaining downstream activities.
  4. **Teardown job**: Submitted with `--dependency=afterany:<all_activity_job_ids>`, executing `scancel <server_job_id>`. Whether activities succeed, fail (triggering `--kill-on-invalid-dep=yes`), or are manually `scancel`'d, SLURM runs the teardown job as soon as all activity jobs terminate, gracefully stopping the server.
- **Alternatives considered**:
  - *`server.json` + `clients.json` + `squeue` watchdog inside server job*: Adds NFS file coordination and custom polling logic that SLURM's native `afterany` + `scancel` replaces cleanly.

### 3. Local Multiprocess and Debug Execution Modes
- **Decision**:
  - **`local`**: The batch runner spawns a local `mlflow server --host 127.0.0.1 --port <free_port> --workers 1` subprocess, waits for `/health`, executes activities sequentially with a bounded `max_parallel` concurrency limit (using a semaphore / bounded submission loop around `LocalExecutor` so `max_parallel` is genuinely enforced locally), stops immediately on the first activity failure, and terminates the server subprocess in `try/finally`.
  - **`debug`**: Executes activities sequentially in-process against `sqlite:///<tracking_dir>/mlflow.db` with no server subprocess.

### 4. Activity Registry, `BaseActivity` Contract, and Batch Manifest
- **Decision**:
  - Introduce a lightweight registry (`register_activity(name, cls)` / `resolve_activity(data)`) in `src/neuralnet/workflows/base.py`.
  - Remove `output_path` and `executor_config` from `BaseActivity` and individual activity schemas; add required `run_name: str` (non-empty) and class-level/field `type` discriminator (e.g., `ringer.training`, `ringer.threshold_fit`, `ringer.inference`, `ringer.alternative_norm1`).
  - Standardize `BaseActivity.submit(executor, mlflow_ctx, dependency_job_ids=None) -> list[Job]` so the batch runner stays completely activity-agnostic.
  - Define `BatchManifest(YamlBaseModel)` in `src/neuralnet/workflows/batch.py` with:
    - `executor: ExecutorConfig` (adds `max_parallel`, removes dependency on per-activity configs)
    - `mlflow: MLflowConfig` (`tracking_dir`, `experiment_name`, optional `port`, `server_timeout_min`, `server_cpus`, `server_partition`, `health_timeout_sec`)
    - `activities: list[ActivityPathEntry | dict]` where each entry is either `{path: Path}` (resolved relative to the manifest file and loaded via the activity registry) or an inline activity mapping validated directly via the registry.
  - Expose `neuralnet submit --manifest <path>` on the top-level Typer CLI (`src/neuralnet/cli.py`). Keep single-activity commands (`neuralnet ringer <activity> --config <path>`) working in `debug` mode with optional `--tracking-dir` / `--experiment-name` CLI flags.

### 5. MLflow Run Structure, Parameter Flattening, Metrics, Models, and `run_name` Consumption
- **Decision**:
  - **Parameter flattening**: Add `flatten_params(model)` in `src/neuralnet/mlflow.py` reusing `neuralnet.utils.traverse(..., include_sequences=True)` so nested dicts and lists flatten with `.` separators (e.g., `optimizer.learning_rate`, `et_bins.0.low`). Truncate overly long stringified leaf values to MLflow's parameter value limit while always logging the complete JSON config as `config.json` artifact for exact lossless reconstruction.
  - **Live metrics**: Add a lightweight Keras callback (`MLflowMetricsCallback`) used in `RingerKerasTrainingJob._run_training()` that logs `train.loss`, `train.accuracy`, `val.loss`, `val.accuracy`, `val.max_sp`, `val.max_sp_pd`, `val.max_sp_fa`, `val.max_sp_threshold`, `val.max_sp_best_epoch` at the end of every epoch (`step=epoch`) to the member's nested MLflow child run.
  - **Run hierarchy**:
    - `RingerKerasTrainingJob`: Creates parent run (`run_name=self.run_name`) with activity params + `config.json`. Each `(et_bin, eta_bin, fold, init)` worker creates a nested child run (`nested=True`, `parent_run_id`) with member params (`member_id`, `fold`, `init`, `et_bin.*`, `eta_bin.*`), live per-epoch metrics, final `fit.train.*` / `fit.val.*` metrics, and `mlflow.keras.log_model(model, name="model")`. `post_training()` reads child runs from MLflow, computes `all_models_results.parquet` and `selected_models.parquet`, and logs them as artifacts on the parent run (plus selected-member metadata).
    - `RingerCommitteeThresholdFitJob`: Accepts `fit_run_name: str` instead of `fit_job_path`. Resolves the training parent run by `run_name`, loads its `config.json` and selected member models via `mlflow.keras.load_model(..., custom_objects=get_custom_objects())`, evaluates splits and reference points, and logs to its own run (`run_name=self.run_name`): flattened params, `config.json`, committee metrics (`{split}.{ref}.tpr`, `.fpr`, `.accuracy`, `.sp`, etc.), per-member confusion matrices, `results.parquet`, `committee_results.json`, and `{op_point}.json` artifacts (referencing MLflow model URIs so `BinnedSpecialistCommittee.from_mlflow_run(...)` can reconstruct committees directly).
    - `RingerCommitteeInferenceJob`: Accepts `threshold_fit_run_name: str` instead of `job_path`. Resolves the threshold-fit run by `run_name`, reconstructs committees from MLflow, streams predictions via `sink_parquet` into a temporary directory, and logs `inference_results.parquet` (and summary row count metric) as an artifact to its own run (`run_name=self.run_name`).
    - `AlternativeNorm1Analysis`: Logs flattened params, `config.json`, `results.csv`, `README.md`, and per-bitwidth quantized parquet artifacts (plus aggregate summary metrics) to its own run (`run_name=self.run_name`).
  - **Run-name resolution**: Central helper `resolve_run_by_name(client, experiment_id, run_name)` searches finished runs matching `tags.mlflow.runName = '<run_name>'`; raises a clear `ValueError` if 0 or >1 finished runs match.

## Risks / Trade-offs

- **[Compute-node networking / `squeue` / `scancel` permissions]** → Assumes SLURM compute nodes can reach the server node over TCP and invoke `squeue`/`scancel`. Mitigation: Allow overriding `port` and `server_partition` in `MLflowConfig`, and fail fast with a clear diagnostic error if `/health` or `squeue` times out.
- **[MLflow server `timeout_min` shorter than multi-day batch]** → If the server job hits wall-time before the final activity finishes, workers will fail with HTTP errors. Mitigation: Expose `server_timeout_min` in `MLflowConfig` (defaulting to a high value / configurable to partition max) and document setting it above total expected batch runtime.
- **[Deterministic port collision on shared compute node]** → `10000 + (SLURM_JOB_ID % 50000)` could theoretically collide with another process on the same node. Mitigation: Support explicit `port` override in `MLflowConfig` and surface clear bind-failure logs if the port is already in use.
- **[Large `inference_results.parquet` artifact upload]** → Uploading multi-GB parquets through HTTP could be slow. Mitigation: Because `mlflow server` uses a shared filesystem `--default-artifact-root` (without forcing `--serve-artifacts`), clients on the same cluster write artifacts directly to the shared artifact root path, avoiding HTTP proxying of large files.
- **[Breaking change to existing YAML configs and tests]** → Removing `output_path`, `executor_config`, `fit_job_path`, and `job_path` breaks existing configs and tests. Mitigation: Update all workflow tests in `tests/test_workflows/` in the same change and validate with `uv run pytest`.

## Migration Plan

1. Add `mlflow` to `pyproject.toml` and update `uv.lock`.
2. Implement `src/neuralnet/mlflow.py` (tracking config, param flattening, `run_name` resolution, SLURM/local server lifecycle helpers, Keras live-metrics callback).
3. Refactor `src/neuralnet/workflows/base.py` (remove `output_path`, add `run_name` and activity registry, update `submit()` signature) and `src/neuralnet/submitit.py` (support `max_parallel` and SLURM dependency/kill-on-invalid-dep helpers).
4. Implement `src/neuralnet/workflows/batch.py` and register `neuralnet submit` in `src/neuralnet/cli.py`.
5. Port all four Ringer workflows and `BinnedSpecialistCommittee` to MLflow as single source of truth.
6. Update and expand `tests/` to cover all new and modified behaviors using temporary SQLite MLflow stores (`debug` and `local` executors, plus mocked SLURM submission/dependency assertions).
