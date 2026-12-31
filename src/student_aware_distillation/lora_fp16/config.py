"""Compatibility import for :mod:`student_aware_distillation.lora_sft.config`."""

import sys

from student_aware_distillation.lora_sft import config as _implementation

sys.modules[__name__] = _implementation
