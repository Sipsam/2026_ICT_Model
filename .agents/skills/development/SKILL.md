---
name: development
description: Analyze code and design, implement, or refactor ICT features. Use for module and public interface changes, duplicate implementation removal, and documentation sync.
---

## Procedure

1. Trace the affected user entry point through its configuration, callers, domain logic, and outputs. Identify the behavior and compatibility expectations the approved design changes.
2. Reuse the existing implementation where it fits. Investigate usage before removing code or merging interfaces. Update affected callers and fixtures together with the owning implementation.
3. Search for changed command, setting, and output names to locate affected examples and documentation.

## Verification

Exercise the normal entry point and the affected caller paths. Check the requested behavior and the contracts callers still depend on, including handling of existing inputs when applicable.

## Stop conditions

Pause the affected change if it requires an unapproved public contract change, the intended behavior cannot be determined, or removing code would break a required caller. Report the unresolved dependency or decision.
