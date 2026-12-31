"""Compatibility import for :mod:`student_aware_distillation.span_anchor.span_run`."""

import sys

from student_aware_distillation.span_anchor import span_run as _implementation

sys.modules[__name__] = _implementation
