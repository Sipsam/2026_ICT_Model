# Historical Test protocols

The records below refer to legacy experiments. The current V2 P0 uses the [V2 development protocol](data-access.md) and has no independent Tier A Final Test result.

The Strict Test Release Gate requires a passing preflight, a separately authorized and passing seal verification, and review of earlier reservations before final scoring can be authorized. The metadata preflight neither opens the protected Test payload nor verifies its seal. Train, Validation and Test remain group-isolated, and evaluation uses fixed settings and the recorded cohort of 1,472 samples.

The separate Limited Internal Holdout used the same fixed 1,472 Test records with frozen preprocessing and threshold 0.5. Its records describe internal same-source evidence, with historical reservation unverified, historical payload seal unverified, external independence unverified and production-session independence unverified. Those conditions apply to its aggregate results. Access histories and original gate commands are available in the pinned records.

- [Strict gate and Limited Internal Holdout records](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/dataset-integrity.md)
- [Legacy experiment access history and results](https://github.com/Sipsam/2026_ICT_Model/blob/57498d7e527d049a94326474407fc0bc0db4cf0e/docs/final-report.md)
