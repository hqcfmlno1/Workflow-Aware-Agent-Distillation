"""Compatibility import for :mod:`student_aware_distillation.lora_sft.data`."""

import sys

from student_aware_distillation.lora_sft import data as _implementation

sys.modules[__name__] = _implementation
