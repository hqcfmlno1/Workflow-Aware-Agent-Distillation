"""Compatibility import for :mod:`student_aware_distillation.lora_sft.loss`."""

import sys

from student_aware_distillation.lora_sft import loss as _implementation

sys.modules[__name__] = _implementation
