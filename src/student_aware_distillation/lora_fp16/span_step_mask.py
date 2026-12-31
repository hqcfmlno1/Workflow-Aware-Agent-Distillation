"""Compatibility import for :mod:`student_aware_distillation.span_anchor.span_step_mask`."""

import sys

from student_aware_distillation.span_anchor import span_step_mask as _implementation

sys.modules[__name__] = _implementation
