---
name: verification
description: Independently review or verify ICT changes. Use for regression, security, scope, duplicate behavior, and unintended files or outputs.
---

## Procedure

1. Compare the requested behavior, applicable contracts, and complete diff. Identify the entry paths and failure modes most affected by the change.
2. Choose checks that can detect the relevant regressions. Inspect for exposed secrets or sensitive data, unsafe filesystem effects, duplicate implementations, and generated files in the change.
3. Reproduce findings with the smallest suitable fixture or inspection. Report the affected behavior, supporting evidence, and impact. Distinguish observed defects from checks that could not run.

## Verification

Confirm that results support the claimed coverage and that the diff contains the expected deliverables. Account for failures and gaps in the review outcome.

## Stop conditions

Withhold a passing verdict when a required check fails, a contract violation or security issue is unresolved, or missing evidence prevents verification. Keep unrelated cleanup outside the review scope.
