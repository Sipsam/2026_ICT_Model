# ICT Model V2

Build a vision AI MVP for electronic component inspection and structured inspection results, starting with PCB SMT solder joints. Use images for normal/defective decisions and classification of 3–5 representative defect types. Compare at least three vision models and select one using a shared protocol. Assess generalization across products and imaging conditions, fine-defect performance, confidence calibration, and explainability. Use a single `ict` CLI for data preparation, training, evaluation, inference, and deployment, with an inference interface for a separate web backend. V2 excludes sensor fusion. Select datasets, model architectures, and training settings in later design work.

## Development and routing

- Check Git status and preserve existing edits. Read the relevant implementation, public entry points, artifact contracts, and tests. Consult local `PLANS.md` for related history when present.
- Reuse code with a current caller or purpose. Keep parsing, configuration, and presentation at public entry points and typed execution in domain code. Use `pathlib.Path`, explicit I/O roots, and portable paths where supported. Keep CLI help and CPU fixtures usable without optional model backends.
- Use existing CLI, Python, module, and artifact contracts to assess impact. An approved V2 design may change or remove legacy interfaces, models, modules, configuration, docs, and tests. Remove unused code, wrappers, adapters, and duplicate interfaces when the approved scope permits it. Update affected callers, examples, and the [documentation index](docs/README.md) as applicable.
- Select one primary Skill by the requested outcome. Load another only when the task enters that workflow. Read the linked file directly if the host does not surface the Skill.

| Skill | Use for |
| --- | --- |
| [development](.agents/skills/development/SKILL.md) | Design, implementation, refactoring, and docs sync |
| [data-pipeline](.agents/skills/data-pipeline/SKILL.md) | Acquisition, labels, preprocessing, splits, and external data |
| [model-training](.agents/skills/model-training/SKILL.md) | Model setup, weights, training stages, and checkpoints |
| [model-evaluation](.agents/skills/model-evaluation/SKILL.md) | Benchmarks, calibration, failure analysis, and model selection |
| [verification](.agents/skills/verification/SKILL.md) | Independent review, regression, security, and scope checks |

## Context and tools

- Use one main agent by default. Delegate only independent, complex analysis or reviews when the runtime supports it and delegation is authorized. Assign disjoint file ownership if editing is involved.
- Read relevant files and log excerpts. Reuse facts already established. Use normal code and CLI tools for calculations, statistics, and repeatable checks. Use built-in file, Git, and terminal tools for routine work.
- Use JetBrains MCP for IDE-indexed navigation or refactoring when it adds value. Use Context7 for version-specific public library APIs when available. Check actual session capabilities before relying on either. Keep credentials, private datasets, and model weights out of external MCP calls. Avoid attaching sensitive files or including them in IDE automatic context.

## Scientific integrity

- Preserve source provenance and the approved label policy, including class order, source and revised split identity, review decisions, and empty targets for normal images where the task uses detection annotations. Use reviewed revisions and require evidence of split isolation within the authorized input scope.
- Exclude `defect_detected`, target-derived values, and fields unavailable at inference from inputs. Fit preprocessing, balancing, and feature selection on Train. Freeze Validation membership. Use designated development data for checkpoint selection, calibration, and thresholds. Freeze evaluation settings before final Test. Keep Test access history and exclude Test outcomes from tuning and selection.
- Record input, split, cohort, configuration, code, runtime, and checkpoint identities, including seeds and artifact fingerprints. Use trusted, pinned checkpoint formats and verify provenance before loading. Preserve frozen artifacts and records. Compare models on the same cohort and protocol. Use stored aggregate metrics and artifact fingerprints when reporting historical results.
- The Strict Test Release Gate, Limited Internal Holdout, legacy cohort and receipt formats, and finalization rules apply to the historical experiments they govern. Follow the [recorded Test protocols](docs/dataset-integrity.md) for legacy work and preserve the access history and documented reservation and seal status. V2 may use a simpler approved protocol that preserves scientific safeguards. Treat deleted historical data, weights, and run outputs as unavailable unless independently verified. Label historical and V2 results separately.

## Execution, approvals, and files

- Use Windows as the reference development environment and the Linux server with two NVIDIA RTX A5000 24 GB GPUs as the current reference training environment. CPU and NVIDIA CUDA are the initial validation targets. Use the same CLI on approved local, remote, container, or cloud environments. Choose device and resource settings through runtime checks and Pilot results. Monitor approved jobs and report progress, elapsed time, and ETA when estimable. Verify fingerprints before resuming, publish atomically where supported, and surface failures.
- Obtain explicit approval by work scope for new dependency installs, large downloads, actual GPU training, final Test access, deletion or overwrite of protected data or artifacts, and external paid services. Before a risky operation, identify the inputs, destinations, expected resources, and recovery path. Confirm exact paths and preserve recoverable state for authorized destructive operations.
- Use the approved scope for related edits, tests, validation, execution, and GPU status checks. Routine reads, analysis, synthetic tests, linting, formatting, compilation, and cleanup of task-created temporary test artifacts need no separate approval. Removing unused source within an approved refactor is a routine edit. Seek approval if work expands into a separately controlled operation or exceeds its approved scope.
- Treat `data/raw/`, original files in `data/extracted/`, and `outputs/final/` as read-only during normal work. Never modify sources through hard links. Use separate configured roots for derived data and run outputs. Keep datasets, source sample IDs, weights, logs, caches, generated outputs, and machine-specific settings out of Git.
- Use environment variables or an ignored `.env` for credentials. Use placeholders in examples and sanitize logs, diagnostics, reports, and saved settings. Update existing docs before adding new ones. Create planning notes, reports, or temporary files only when the task needs them.

## Completion and Git

- Verify in proportion to the change and its risk. Cover changed behavior with focused synthetic tests using CPU, mocks, and temporary directories as appropriate. Choose relevant CLI, compilation, regression, broader suite, and link checks for the affected contracts.
- Review the full change for scope, sensitive payloads, and unintended files. Report checks as **Passed**, **Failed**, or **Not run**, with applicable limitations. Review the complete staged diff before a requested commit. Use English Conventional Commits and record actual check results. Commit or push only when authorized.
