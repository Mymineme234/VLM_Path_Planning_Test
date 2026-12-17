"""Add reproducible moving agents; preserve static walls of existing maps."""
from __future__ import annotations

import copy
import math
import random

from ..schema import Environment, Motion, Obstacle
from ..validation.geometry import clearance_to_obstacle


def apply_dynamics(environment: Environment, config: dict, seed: int, protected_points=()) -> Environment:
    """Return a *copy*: attach moving circles, not moving maze/room walls."""
    cfg = config.get('dynamics', config)
    out = copy.copy(environment)
    out.obstacles = list(environment.obstacles)
    if not cfg.get('enabled', False):
        return out
    rng = random.Random(seed + int(cfg.get('seed_offset', 10000)))
    count = int(cfg.get('count', max(1,round(len(out.obstacles)*cfg.get('dynamic_ratio', 0.05)))))
    count = min(count, int(cfg.get('max_count', 6)))
    radius = float(cfg.get('actor_radius', 0.6))
    speed_cfg = cfg.get('velocity', {'min':0.5,'max':2.0})
    radius_margin = radius + float(cfg.get('spacing',0.5))
    lo,hi=out.bounds.minimum,out.bounds.maximum
    if out.metadata.get('planning_grid_path'):
        # Online dynamic-over-raster is possible, but actor spawn needs free-space sampling.
        from src.environments.obstacles import load_binary_grid
        grid=load_binary_grid(str(out.metadata['planning_grid_path']))
        free_cells=[(int(x),int(y)) for y,x in zip(*__import__('numpy').where(grid))]
    else:
        free_cells=None

    def valid(x,y):
        if not (lo[0]+radius_margin < x < hi[0]-radius_margin and lo[1]+radius_margin < y < hi[1]-radius_margin):
            return False
        if any(math.hypot(x-p[0],y-p[1]) < radius_margin+1.0 for p in protected_points):
            return False
        if any(clearance_to_obstacle([x,y],ob) < radius_margin for ob in out.obstacles):
            return False
        if free_cells is not None:
            ix,iy=int(x),int(y)
            if not (0<=ix<grid.shape[1] and 0<=iy<grid.shape[0] and grid[iy,ix]):
                return False
        return True

    weights=cfg.get('motion_types',{'linear':0.4,'circular':0.2,'waypoint':0.3,'stochastic':0.1})
    for i in range(count):
        for _ in range(250):
            if free_cells:
                ix,iy=rng.choice(free_cells); x,y=ix+0.5,iy+0.5
            else:
                x=rng.uniform(lo[0]+radius_margin,hi[0]-radius_margin)
                y=rng.uniform(lo[1]+radius_margin,hi[1]-radius_margin)
            if valid(x,y):
                break
        else:
            continue
        mode=rng.choices(list(weights),weights=list(weights.values()),k=1)[0]
        velocity=rng.uniform(float(speed_cfg['min']), float(speed_cfg['max']))
        first=[x,y]
        points=[first]
        # Confirm swept-circle clearance along every segment; no ghosting through walls.
        def line_valid(a,b):
            d=math.dist(a,b)
            return all(valid(a[0]+(b[0]-a[0])*j/max(1,math.ceil(d/.5)),
                             a[1]+(b[1]-a[1])*j/max(1,math.ceil(d/.5)))
                       for j in range(max(1,math.ceil(d/.5))+1))
        if mode == 'circular':
            orbit_radius = radius*3.0
            angles=[2*math.pi*j/12 for j in range(13)]
            cx=x-orbit_radius
            proposed=[[cx+orbit_radius*math.cos(a),y+orbit_radius*math.sin(a)] for a in angles]
            if all(line_valid(a,b) for a,b in zip(proposed,proposed[1:])):
                points=proposed
            else:
                mode='waypoint'  # Keep a valid path if circle is blocked.
        if len(points)==1:
            desired_count=2 if mode=='linear' else rng.randint(3,5)
            for _ in range(desired_count*10):
                if len(points)>=desired_count: break
                x,y=points[-1]
                angle=rng.uniform(-math.pi,math.pi)
                distance=rng.uniform(radius*3,radius*8)
                nx=x+distance*math.cos(angle);ny=y+distance*math.sin(angle)
                if valid(nx,ny) and line_valid([x,y],[nx,ny]):
                    points.append([nx,ny])
        # If the final closing edge is blocked, don't loop.
        can_loop=len(points)>2 and line_valid(points[-1],points[0])
        if len(points)<2:
            continue
        out.obstacles.append(Obstacle(id=f'moving_{seed}_{i}', shape='circle',
               center=points[0], radius=radius, dynamic=True,
               motion=Motion(type=mode,trajectory=points,velocity=velocity,
                    loop=bool(cfg.get('loop',True)) and (can_loop or mode=='linear'),seed=seed)))
    out.metadata={**out.metadata,'dynamics_seed':seed}
    return out
