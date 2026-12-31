"""Compatibility import for :mod:`student_aware_distillation.lora_sft.checkpoints`."""

import sys

from student_aware_distillation.lora_sft import checkpoints as _implementation

sys.modules[__name__] = _implementation
