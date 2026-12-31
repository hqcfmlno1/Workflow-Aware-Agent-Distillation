# Distillation methods

All method implementations live under this package. Shared model, data and
training runtime code remains at the `student_aware_distillation` root.

```text
methods/
  phase1/
    cored/                  # CoReD-inspired council weighting
    vanilla_sft/            # Vanilla teacher-trajectory SFT
    action_focused_sft/     # Method map for weighted-token SFT
    span_anchor/            # Span Anchor objective
  phase2/
    student_aware_intervention/
```

Phase 1 and Phase 2 method code no longer has duplicate method directories at
the package root.
