# Spec Delta

## Purpose

Defines MLflow SQLite tracking conventions across all project activities, establishing MLflow runs as the single source of truth for configurations, metrics, models, artifacts, and cross-activity data handoff.

## ADDED Requirements

### Requirement: Predefined run names for all activities
Every activity SHALL require a predefined non-empty `run_name` so that its MLflow run can be uniquely identified and referenced by downstream activities.

#### Scenario: Activity executed with predefined run name
- **WHEN** an activity with `run_name: "mlp_fp_v1"` is executed against an MLflow tracking store
- **THEN** the system creates a top-level MLflow run with `mlflow.runName` equal to `"mlp_fp_v1"` in the configured experiment

#### Scenario: Reject activity missing run name
- **WHEN** an activity configuration omits `run_name` or supplies an empty string
- **THEN** configuration validation fails before execution begins

### Requirement: Dot-separated flattened parameter logging
Every activity SHALL log its configuration parameters to its MLflow run by flattening nested structures with `.` separators (`<main-field>.<sub-field>`) and SHALL also log the complete serialized configuration as a run artifact for lossless reconstruction.

#### Scenario: Flatten nested configuration parameters
- **WHEN** an activity containing nested configuration objects (such as optimizer or model factory fields) starts execution
- **THEN** each leaf parameter is logged to the MLflow run with a dot-separated key (e.g., `optimizer.learning_rate`) and the full serialized configuration file is logged as an artifact

### Requirement: Dot-separated metric logging
Activities SHALL log evaluation and training metrics to MLflow using `.` separators (such as `train.loss`, `val.loss`, `val.accuracy`, `val.max_sp`), and iterative training activities SHALL stream metrics per epoch in real time as each epoch completes.

#### Scenario: Stream live epoch metrics during training
- **WHEN** a training member completes an epoch on a SLURM or local worker
- **THEN** the worker logs `train.*` and `val.*` metrics for that epoch step to its nested child MLflow run immediately so they are visible in the MLflow UI before training finishes

#### Scenario: Log aggregate evaluation metrics
- **WHEN** threshold fitting or normalization analysis computes summary metrics
- **THEN** the activity logs the scalar metrics with dot-separated names to its MLflow run

### Requirement: Native MLflow model logging and reloading
Activities that produce trained neural network models SHALL persist them using native MLflow model logging utilities (`mlflow.keras.log_model`) and SHALL reload them with custom quantization objects registered so floating-point, custom fixed-point, and HGQ2 models round-trip cleanly.

#### Scenario: Log and reload quantized Keras specialist model
- **WHEN** a training worker finishes training a specialist model (floating-point, custom fixed-point, or HGQ2)
- **THEN** the model is logged to its nested MLflow child run via MLflow Keras model logging and can be reloaded with custom objects intact

### Requirement: MLflow as single source of truth for artifacts and upstream consumption
Activities SHALL persist all output artifacts (tables, committee definitions, confusion matrices, inference predictions) to MLflow rather than local `output_path` directories, and downstream activities SHALL consume upstream outputs by referencing the upstream activity's `run_name`.

#### Scenario: Threshold-fit consumes training run by run name
- **WHEN** a threshold-fit activity is configured with `fit_run_name` referencing a completed training run
- **THEN** the activity resolves the training run by `run_name` in MLflow, loads the selected specialist models and training configuration from MLflow, and logs its own operating-point committee artifacts and metrics to a new MLflow run

#### Scenario: Inference consumes threshold-fit run by run name
- **WHEN** an inference activity is configured with `threshold_fit_run_name` referencing a completed threshold-fit run
- **THEN** the activity resolves the threshold-fit run by `run_name` in MLflow, reconstructs the specialist committees from MLflow artifacts, streams predictions, and logs the inference parquet output as an MLflow artifact

#### Scenario: Fail clearly when upstream run name is missing or ambiguous
- **WHEN** a downstream activity references a `run_name` that does not exist or matches multiple finished runs in the experiment
- **THEN** the activity fails with a clear error message identifying the missing or ambiguous `run_name`
