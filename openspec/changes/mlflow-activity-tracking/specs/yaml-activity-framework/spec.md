# Spec Delta

## MODIFIED Requirements

### Requirement: Shared BaseActivity YAML contract
All CLI-exposed workflows SHALL inherit from a shared `BaseActivity` base model that enforces strict YAML schema validation (`extra="forbid"`, `frozen=True`), defines a required `run_name`, optional `logger_name`, and activity `type` discriminator registered in an activity registry, omits per-activity `output_path` and `executor_config`, provides `from_yaml(path)` loading, and exposes a uniform `submit(executor, mlflow_context, ...)` entrypoint that returns submitted job handles.

#### Scenario: Persist resolved configuration on execution
- **WHEN** any activity is loaded from a YAML file and submitted with an MLflow tracking context
- **THEN** the activity logs its flattened configuration parameters and complete serialized configuration artifact to its MLflow run named `run_name`

#### Scenario: Reject unknown YAML keys
- **WHEN** an activity YAML file contains an unrecognized field (including removed `output_path` or `executor_config` fields)
- **THEN** loading the activity via `from_yaml` fails with a Pydantic validation error

### Requirement: Uniform CLI registration with schema documentation
The CLI SHALL register each YAML activity (`training`, `threshold-fit`, `inference`, `alternative-norm1`) via a shared registration helper that accepts `--config <path>` (along with MLflow tracking options for standalone local/debug execution) and renders the activity's Pydantic markdown schema in `--help`, and SHALL expose a generic batch submission command for executing manifest YAMLs across any registered activity.

#### Scenario: Invoke activity help from CLI
- **WHEN** a user runs `neuralnet ringer <activity> --help` for any of the four existing activities
- **THEN** the CLI displays the activity summary and its auto-generated YAML field schema

#### Scenario: Execute activity from YAML config via CLI
- **WHEN** a user runs `neuralnet ringer <activity> --config <yaml-path>` with a valid configuration
- **THEN** the CLI parses the YAML into the activity class and executes it in-process against the configured MLflow SQLite tracking URI

### Requirement: Single consolidated specialist committee implementation
The system SHALL provide a single canonical `BinnedSpecialistModel` and `BinnedSpecialistCommittee` implementation used by all Ringer workflows, supporting post-training quantization via any pluggable quantization strategy and reconstruction from MLflow threshold-fit runs as well as standalone operating-point JSON files.

#### Scenario: Quantize a specialist committee with any registered strategy
- **WHEN** post-training quantization is applied to a `BinnedSpecialistCommittee` with a pluggable neural-network quantizer configuration (custom fixed-point or HGQ2) and optional normalizer quantizer
- **THEN** every specialist member's model and preprocessing pipeline are quantized using the specified strategy

#### Scenario: Reload standalone operating-point committee JSON
- **WHEN** a standalone operating-point JSON file produced by `threshold-fit` is loaded via `BinnedSpecialistCommittee.from_json`
- **THEN** the committee reconstructs all specialist models (including custom or HGQ2 quantized layers) and preprocessing pipelines without requiring the original training directory

#### Scenario: Reload operating-point committee from MLflow run
- **WHEN** a committee is loaded for a given operating point from a completed `threshold-fit` MLflow run
- **THEN** the committee reconstructs all specialist models (including custom or HGQ2 quantized layers), decision thresholds, and preprocessing pipelines directly from MLflow artifacts without requiring any local training or threshold-fit directory
