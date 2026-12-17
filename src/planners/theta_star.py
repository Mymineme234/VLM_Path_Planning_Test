"""Any-angle Theta* on an 8-connected grid."""
from .astar import AStarPlanner
from .base import dist


class ThetaStarPlanner(AStarPlanner):
    NAME = "theta_star"

    def _transition(self, world, cell, nb, parents, g, center):
        p = parents[cell]
        if p is not None and self._segment_free(world, center(p), center(nb)):
            return p, g[p] + dist(center(p), center(nb))
        return cell, g[cell] + dist(center(cell), center(nb))
