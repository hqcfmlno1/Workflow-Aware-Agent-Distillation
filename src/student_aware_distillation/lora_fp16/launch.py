"""Compatibility import for :mod:`student_aware_distillation.lora_sft.launch`."""

import sys

from student_aware_distillation.lora_sft import launch as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    sys.modules[__name__] = _implementation
