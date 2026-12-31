"""Compatibility import for :mod:`student_aware_distillation.lora_sft.metacurate`."""

import sys

from student_aware_distillation.lora_sft import metacurate as _implementation

sys.modules[__name__] = _implementation
