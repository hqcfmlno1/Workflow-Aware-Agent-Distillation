"""Compatibility import for :mod:`student_aware_distillation.lora_sft.cli`."""

import sys

from student_aware_distillation.lora_sft import cli as _implementation

sys.modules[__name__] = _implementation
