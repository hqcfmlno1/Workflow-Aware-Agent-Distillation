"""Compatibility import for :mod:`student_aware_distillation.lora_sft.engine`."""

import sys

from student_aware_distillation.lora_sft import engine as _implementation

sys.modules[__name__] = _implementation
