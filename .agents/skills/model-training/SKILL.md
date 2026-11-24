---
name: model-training
description: Configure or run ICT model training. Use for pretrained weights, Smoke, Overfit, Pilot and full training, checkpoint provenance, and verified resume.
---

## Procedure

1. Verify the supplied Train and Validation revision, starting weights, and resolved settings. Record the run identity and define stage acceptance and resource limits before execution.
2. Run a bounded Smoke check for input loading, forward and backward passes, and checkpoint handling. Use a small fixed Train subset for Overfit and check that the model can learn it. Use a Pilot to measure throughput, memory, storage, and resume behavior before committing resources to full training.
3. Run the approved stage with a recoverable checkpoint and record its selection criterion. Before resuming, verify that the checkpoint and run evidence match the intended inputs, code, runtime, and settings.
4. Hand off the selected checkpoint identity, preprocessing, resolved non-secret settings, run evidence, and Validation results.

## Verification

Check each stage against its stated acceptance criteria. Verify saved checkpoints can be loaded through the supported path and match the run metadata.

## Stop conditions

Stop escalation if the previous stage fails, loss becomes non-finite, the model fails the Overfit criterion, a checkpoint or input fails provenance checks, or the run exceeds the approved resource limits.
