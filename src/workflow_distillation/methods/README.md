# Distillation methods

Method-specific code lives under this package. Shared model, data and training
runtime code remains in `workflow_distillation.training` and the root runtime
modules.

```text
methods/
  phase1/
    vanilla_sft/
    action_focused_sft/
    span_anchor/
  phase2/
    student_aware_intervention/
      types.py       # proposal, teacher decision and result contracts
      policy.py      # random and hard-trigger review selection
      controller.py  # pre-execution Keep/Rewrite transition
      routing.py     # DPO, Keep-KL and Skip training records
```

The Phase 2 package is a framework-independent reference implementation. It
can be wired into a Docker/vLLM runner without coupling the method to a specific
teacher endpoint or environment executor.
