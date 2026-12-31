"""Compatibility import for :mod:`student_aware_distillation.methods.phase1.span_anchor.span_run`."""

import sys

from student_aware_distillation.methods.phase1.span_anchor import span_run as _implementation

sys.modules[__name__] = _implementation
