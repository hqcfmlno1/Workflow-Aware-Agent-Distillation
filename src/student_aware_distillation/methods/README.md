# Distillation methods

Method-level organization for the student-aware coding-agent project.

```text
methods/
  phase1/
    cored/
    vanilla_sft/
    action_focused_sft/
    span_anchor/
  phase2/
    student_aware_intervention/
```

The Phase 2 package contains the active reference implementation. Phase 1
packages retain compatibility imports while their implementation modules are
incrementally extracted from the shared runtime.
