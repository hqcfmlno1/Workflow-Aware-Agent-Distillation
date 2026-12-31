"""Compatibility import for :mod:`student_aware_distillation.methods.phase1.span_anchor.span_cached_scoring`."""

import sys

from student_aware_distillation.methods.phase1.span_anchor import span_cached_scoring as _implementation

sys.modules[__name__] = _implementation
