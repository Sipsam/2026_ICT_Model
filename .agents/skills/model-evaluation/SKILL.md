---
name: model-evaluation
description: Benchmark and select ICT vision models. Use for internal and external evaluation, generalization, calibration, explainability, and failure analysis.
---

## Procedure

1. Define cohort roles, label mapping, metrics, operating requirements, and model selection criteria before comparing candidates. Check checkpoint identity and the cohort and protocol fingerprints.
2. Evaluate candidates under the same development protocol. Fit calibration and choose thresholds on the designated development data. Select the candidate using the agreed criteria and freeze the checkpoint, calibration, and operating settings before any final Test evaluation.
3. Distinguish same-source results from independent external results based on provenance evidence. Examine product and imaging groups, fine defects, false negatives and false positives, confidence reliability, and whether explanations align with visible defects. Report coverage and uncertainty where they affect interpretation.

## Verification

Check sample and annotation identity, metric comparability, and whether subgroup claims are supported. Confirm that final settings predate final Test access and record the limits of the result.

## Stop conditions

Withhold ranking if cohort, label mapping, or metric protocols differ. Block final evaluation if access approval or isolation evidence is missing. Withhold claims of external independence when provenance is insufficient.
