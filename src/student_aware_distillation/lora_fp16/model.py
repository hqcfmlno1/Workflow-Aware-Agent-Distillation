"""Compatibility import for :mod:`student_aware_distillation.lora_sft.model`."""

import sys

from student_aware_distillation.lora_sft import model as _implementation

sys.modules[__name__] = _implementation
