"""PRM* roadmap using an asymptotically growing k-nearest count."""
from __future__ import annotations

import math

from .prm import PRMPlanner


class PRMStarPlanner(PRMPlanner):
    NAME = "prm_star"

    def _neighbor_count(self, n: int) -> int:
        # 2D k-PRM* requires an O(log n) connection count.
        factor = float(self._config("k_factor", 3.0))
        if factor <= 0:
            raise ValueError("k_factor must be positive")
        return max(3, math.ceil(factor * math.e * math.log(max(n, 2))))
