"""Predictive Maintenance & Cost-Aware Scheduling Engine."""

import os

# loky's physical-core probe shells out to wmic, which is absent on recent Windows;
# it is skipped only when the user limit is below the logical core count.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(max(1, (os.cpu_count() or 2) // 2)))

__version__ = "1.0.0"
