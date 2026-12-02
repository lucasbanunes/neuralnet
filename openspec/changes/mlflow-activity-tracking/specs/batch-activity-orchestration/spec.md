# Spec Delta

## Purpose

Defines the activity-agnostic batch CLI, manifest schema, fail-fast sequential execution with global concurrency capping, and automated global MLflow server lifecycle for SLURM, local multiprocess, and debug executors.

## ADDED Requirements

### Requirement: Activity-agnostic batch manifest with inline or path entries
The system SHALL provide a batch CLI command that accepts a manifest YAML containing shared executor settings, MLflow tracking settings, and an ordered list of activities where each entry is either a full inline activity declaration or a filesystem path to an external activity YAML file, resolved dynamically through an activity registry.

#### Scenario: Parse manifest mixing inline and external YAML activities
- **WHEN** a user submits a batch manifest containing both a path reference to an external activity YAML file and an inline activity YAML mapping
- **THEN** the orchestrator resolves each entry through the activity registry into its concrete activity model and validates all entries before submitting any jobs

#### Scenario: Reject unknown activity type in manifest
- **WHEN** a manifest entry specifies an unregistered activity `type`
- **THEN** validation fails immediately with an error listing the unrecognized activity type before starting any MLflow server or jobs

### Requirement: Sequential fail-fast activity execution with global concurrency cap
The batch orchestrator SHALL execute manifest activities strictly sequentially in listed order, enforce the manifest's `max_parallel` concurrency cap across all tasks of the active activity, and cancel all remaining activities if any activity fails.

#### Scenario: Cap parallel worker tasks within sequential activities on SLURM
- **WHEN** a batch manifest with `max_parallel: 4` and multiple activities is submitted on SLURM
- **THEN** each activity runs its array tasks capped at 4 concurrent tasks, activity `i+1` is conditioned on `afterok` of activity `i` with `--kill-on-invalid-dep=yes`, and no two activities overlap in execution

#### Scenario: Cancel remaining activities on failure in local or debug mode
- **WHEN** activity 1 fails during a batch run on the `local` or `debug` executor
- **THEN** the orchestrator aborts without starting activity 2 or later activities and exits with a non-zero status

### Requirement: Automated SLURM-native global MLflow server lifecycle
When executing a batch on SLURM, the orchestrator SHALL submit a single global SQLite-backed `mlflow server` job (`--workers 1`), condition all activity jobs on `after:<server_job_id>`, discover the server URI natively via SLURM (`squeue` node lookup and deterministic or configured port with zero NFS control files), and submit a final `afterany` teardown job that runs `scancel <server_job_id>` once all activity jobs finish or are canceled.

#### Scenario: SLURM workers connect to global MLflow server without NFS control files
- **WHEN** a SLURM batch is submitted with multiple activities
- **THEN** the orchestrator submits one MLflow server job, passes `server_job_id` and `port` to activity jobs conditioned on `after:<server_job_id>`, and each worker resolves the server node via `squeue`, waits for `/health` readiness, and logs directly to that URI

#### Scenario: SLURM MLflow server terminates after all activities finish or are canceled
- **WHEN** all submitted activity jobs in a SLURM batch complete, fail, or are canceled via `scancel`
- **THEN** the `afterany` teardown job executes `scancel <server_job_id>`, causing the global MLflow server job to shut down gracefully and release its SLURM allocation

### Requirement: Automated local and debug MLflow lifecycle
When executing a batch with the `local` multiprocess executor, the orchestrator SHALL launch a single local SQLite-backed `mlflow server` subprocess (`--workers 1`), execute activities sequentially with bounded `max_parallel` concurrency, and always terminate the server subprocess on completion or error; in `debug` mode, the orchestrator SHALL connect directly to `sqlite://` in-process without spawning a server.

#### Scenario: Local multiprocess batch cleans up MLflow server on error
- **WHEN** a batch running under `executor_type: local` encounters an exception in an activity
- **THEN** the orchestrator terminates the local `mlflow server` subprocess in its cleanup handler before propagating the failure

#### Scenario: Debug batch runs without spawning a server
- **WHEN** a batch runs under `executor_type: debug`
- **THEN** all activities execute sequentially in-process against the configured SQLite tracking URI with no background server process started
