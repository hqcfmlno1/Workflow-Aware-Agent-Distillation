# Phase 2 — Student-Aware On-Policy Distillation

## Purpose

Phase 2 moves teacher supervision onto states visited by the current student.
The student remains the rollout policy. Terra supplies a correction only when a
proposal is selected for review, and a rewrite is executed before the next
student turn. The protocol separates two signals:

- **Rewrite** teaches recovery from a student proposal that the teacher rejects.
- **Keep** protects a student proposal that the teacher explicitly accepts.

This design is intended to reduce exposure bias while limiting drift away from
the strongest Phase 1 policy, Span Anchor 590.

The branch includes a framework-independent reference implementation in the
method package
[`src/workflow_distillation/methods/phase2/student_aware_intervention/`](../src/workflow_distillation/methods/phase2/student_aware_intervention/)
with tests in
[`tests/test_student_aware_intervention.py`](../tests/test_student_aware_intervention.py).
It defines the intervention boundary and objective routing, but it is not yet
wired into the historical Docker/vLLM campaign runner.

## State and proposal notation

At turn `t`, let:

- `s_t` be the environment state and accumulated history before the student
  acts.
- `r_t` be the student's reasoning and action proposal.
- `o_{t+1}` be the observation returned after the executed action.
- `T` be the black-box teacher.
- `pi_theta` be the trainable student policy.
- `pi_ref` be the frozen Span Anchor 590 reference policy.

The teacher receives the current history, the current proposal and the latest
observation available at that point. It must not infer an earlier loop solely
from a repetition inside the current reasoning block.

## Intervention policy

A proposal is reviewed when at least one of the following conditions holds.

1. **Random review.** Review with probability `rho = 0.4` using a seeded draw.
2. **Loop trigger.** Repeated reasoning paragraphs, unfinished reasoning token
   cycles or repeated complete turns with no progress.
3. **Malformed proposal.** Invalid tool schema, empty command or an unusable
   action envelope.
4. **Execution trigger.** Tool failure, unchanged observation or another
   verified no-progress signal.
5. **Submission trigger.** Review the proposal that attempts to submit the task.

A random review is not automatically a correction. Terra returns one of:

- `KEEP`: the student proposal is valid for the current state.
- `REWRITE`: Terra supplies a replacement reasoning/action proposal.

Hard triggers force review. They do not force `REWRITE`, because the teacher can
still decide that the proposal is acceptable after inspecting the full context.

## Pre-execution state transition

```mermaid
flowchart TD
    A[Student observes state s_t] --> B[Student proposes r_t]
    B --> C{Random review rho=0.4 or hard trigger?}
    C -- No --> D[Execute student proposal]
    C -- Yes --> E[Terra reviews current state and proposal]
    E --> F{Teacher decision}
    F -- KEEP --> D
    F -- REWRITE --> G[Replace proposal with teacher proposal]
    G --> H[Execute teacher proposal]
    D --> I[Receive real observation o_t+1]
    H --> I
    I --> J[Student continues from the resulting state]
```

The rewritten action is executed immediately. Therefore, later student states
can contain an observation caused by teacher intervention. A rewrite is not
merely a detached target when the rollout campaign is collecting on-policy
states.

## Data records

Each reviewed turn stores:

- task and trajectory identifiers
- the exact pre-turn history and observation
- the student proposal
- the teacher decision, `KEEP` or `REWRITE`
- the teacher proposal when a rewrite occurs
- the executed proposal and resulting observation
- trigger type and deterministic random seed
- whether the task later recovered, submitted or entered a strict loop

A turn that is never reviewed is retained for rollout bookkeeping but does not
receive a Phase 2 loss in the routed objective below.

## Objective routing

Let `y+` be the teacher rewrite and `y-` the original student proposal at the
same pre-turn history `h`. Let `M_DPO` be the completion-token mask for the
rewrite pair.

### Rewrite turns

Rewrite turns use DPO with frozen Span Anchor 590 as the reference.

```text
m(h) = [log pi_theta(y+ | h) - log pi_theta(y- | h)]
       - [log pi_ref(y+ | h) - log pi_ref(y- | h)]

L_DPO = -log sigmoid(beta * m(h))
```

Only the rewritten proposal and the original student proposal form the positive
and negative pair. The two completions share the same pre-turn history.

### Keep turns

Keep turns use a forward KL preservation loss on the reviewed student
completion. The reference is the frozen Span Anchor 590 policy.

```text
L_KL = mean_{i in M_KEEP}
       KL( pi_ref(. | h, y_<i) || pi_theta(. | h, y_<i) )
```

The Keep mask contains only explicitly reviewed Keep turns. Unreviewed turns do
not become Keep examples by default.

### Combined loss

```text
L_phase2 = mean(L_DPO over Rewrite turns)
           + lambda_KL * mean(L_KL over reviewed Keep turns)
```

If a batch contains only one route, the missing route contributes zero for that
batch. The implementation must log the number of Rewrite and Keep examples in
each update so that a zero route is distinguishable from a data-loading error.

Recommended initial ablation values are `lambda_KL in {0, 0.03, 0.1, 1.0}` with
fixed `beta = 0.05`. The value must be stored in the run manifest and in every
checkpoint metadata file.

## Why the routing is student-aware

The protocol is aware of the student in four separate ways.

1. **State awareness.** Review is performed on states generated by the current
   student, including states reached after earlier teacher rewrites.
2. **Error awareness.** Hard triggers focus supervision on observable no-progress
   or invalid proposals rather than assuming every teacher token is equally
   useful.
3. **Capability awareness.** Keep decisions preserve behavior the teacher
   accepts instead of replacing every student proposal with teacher prose.
4. **Retention awareness.** The Keep-KL term constrains drift on explicitly
   accepted student behavior, while DPO concentrates correction on Rewrite
   turns.

## Guardrails

- A teacher must not label a loop based only on text repeated inside the current
  reasoning block unless there is evidence of cross-turn no-progress.
- A teacher rewrite used for on-policy state collection must be executed before
  the next student turn. A detached rewrite target belongs to a separate
  post-rollout correction dataset.
- Infrastructure failures, timeouts and tool limits must be stored separately
  from model failures and strict loops.
- The same task pool, decoding settings, model revision, tool budget, Docker
  image and loop detector must be used for all checkpoint comparisons.
- Submission turns should be reviewed deterministically because an early
  submission can hide an unfulfilled task requirement.

## Evaluation protocol

Use a staged evaluation funnel.

1. Run offline objective checks and an 8-task sentinel set during development.
2. Run a locked 50-task held-out SWE-bench Verified set for the principal
   comparison between Base, Span Anchor 590 and the Phase 2 candidate.
3. Expand to 100 held-out tasks when the result is intended as the main paper
   evidence. Keep the original 27-task pool as a development benchmark.

Report pass rate, strict loop rate, recovery after intervention, review rate,
Keep/Rewrite ratio, turn count, tool count, teacher calls and inference cost.

## Ablation matrix

| Ablation | Random review | Hard triggers | Rewrite executed | Rewrite loss | Keep loss |
| --- | ---: | ---: | ---: | --- | --- |
| SA590 control | — | — | — | — | — |
| DPO-only | 0.4 | yes | yes | DPO | none |
| Keep-KL-only | 0.4 | yes | yes | none | KL |
| Routed objective | 0.4 | yes | yes | DPO | Keep-KL |
| Hard-trigger-only | 0.0 | yes | yes | DPO | Keep-KL |
| Target-only correction | 0.4 | yes | no | DPO/SFT | Keep-KL |
| Post-execution review | 0.4 | yes | after action | DPO/SFT | Keep-KL |

The principal claim should be based on the routed objective against the matched
DPO-only and Keep-KL-only controls, not against a different checkpoint or a
different task pool.
