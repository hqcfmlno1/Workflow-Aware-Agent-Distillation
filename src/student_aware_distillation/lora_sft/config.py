"""Validated fresh-run settings; no NF4 or legacy continuation defaults."""

import math
from dataclasses import asdict, dataclass

from student_aware_distillation.training.config import MODEL, REVISION
from student_aware_distillation.methods.phase1.vanilla_sft.loss import ASSISTANT_WEIGHTS

WEIGHTS = (0.0, 1.0, 0.75, 1.5, 2.0)


@dataclass(frozen=True)
class RunConfig:
    model: str = MODEL
    revision: str = REVISION
    base_dtype: str = "float16"
    quantization: str = "none"
    rank: int = 32
    alpha: int = 64
    dropout: float = 0.05
    epochs: int = 2
    accumulation: int = 4
    seed: int = 42
    learning_rate: float = 1e-4
    warmup_ratio: float = 0.05
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    loss_chunk_size: int = 128
    loss_normalization: str = "token_mean"
    anchor_beta: float = 0.03
    span_floor: float = 0.1
    span_dead_zone: float = 0.05
    span_scoring_backend: str = "full"
    span_prefill_chunk_tokens: int = 2048
    length_alpha: float = 0.0
    group_weights: tuple[float, ...] = WEIGHTS
    gdn_backend: str = "fla"
    activation_storage: str = "gpu"
    gpu_budget_bytes: int = 0
    save_every: int = 10
    keep_recovery: int = 3
    minimum_vram_bytes: int = 30 * 2**30
    minimum_headroom_bytes: int = 2 * 2**30

    def __post_init__(self):
        object.__setattr__(self, "group_weights", tuple(self.group_weights))
        if self.span_scoring_backend not in ("full", "prefix-cache") or (
            type(self.span_prefill_chunk_tokens) is not int or self.span_prefill_chunk_tokens < 1
        ):
            raise ValueError("Invalid span scoring backend/prefill chunk")
        if (
            self.loss_normalization
            not in ("token_mean", "token_group", "vanilla", "offline_span_anchor")
            or not math.isfinite(self.length_alpha)
            or not 0 <= self.length_alpha <= 1
            or len(self.group_weights) != 5
            or any(not math.isfinite(w) or w < 0 for w in self.group_weights)
            or self.group_weights[0] != 0
            or sum(self.group_weights) <= 0
        ):
            raise ValueError("Invalid loss normalization, length_alpha or group weights")
        if self.loss_normalization == "token_mean" and (
            self.length_alpha != 0 or self.group_weights != WEIGHTS
        ):
            raise ValueError("Custom loss settings require token_group normalization")
        if self.loss_normalization == "vanilla" and (
            self.length_alpha != 0 or self.group_weights != ASSISTANT_WEIGHTS
        ):
            raise ValueError("Vanilla requires equal assistant token weights and length_alpha=0")
        if (
            not math.isfinite(self.anchor_beta)
            or self.anchor_beta < 0
            or not math.isfinite(self.span_floor)
            or not 0 < self.span_floor <= 1
            or not math.isfinite(self.span_dead_zone)
            or self.span_dead_zone <= 0
        ):
            raise ValueError("Invalid span objective parameters")
        if self.loss_normalization == "offline_span_anchor" and (
            self.length_alpha != 0 or self.group_weights != (0, 1, 1, 1, 1)
        ):
            raise ValueError(
                "Span objective requires unit non-reasoning weights, no group length normalization"
            )
        if self.model != MODEL or self.revision != REVISION:
            raise ValueError("Use the pinned Qwen3.5-4B base")
        if self.base_dtype not in ("float16", "bfloat16") or self.quantization != "none":
            raise ValueError("An unquantized FP16 or BF16 base is required")
        for key in (
            "rank",
            "alpha",
            "epochs",
            "accumulation",
            "loss_chunk_size",
            "save_every",
            "keep_recovery",
            "minimum_vram_bytes",
            "minimum_headroom_bytes",
        ):
            if type(getattr(self, key)) is not int or getattr(self, key) < 1:
                raise ValueError(f"Positive integer required: {key}")
        for key in ("learning_rate", "warmup_ratio", "weight_decay", "dropout", "max_grad_norm"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) < 0:
                raise ValueError(f"Invalid {key}")
        if (
            not 0 <= self.dropout < 1
            or not 0 <= self.warmup_ratio < 1
            or self.learning_rate <= 0
            or self.max_grad_norm <= 0
        ):
            raise ValueError("Invalid learning rate/dropout/warmup/clipping")
        if self.gdn_backend not in ("fla", "reference"):
            raise ValueError("Expected fla or reference Gated DeltaNet backend")
        if (
            self.activation_storage not in ("gpu", "cpu", "hybrid")
            or self.gpu_budget_bytes < 0
            or (self.activation_storage == "hybrid" and self.gpu_budget_bytes == 0)
        ):
            raise ValueError("Invalid activation storage")

    def to_dict(self):
        return {**asdict(self), "group_weights": list(self.group_weights)}
