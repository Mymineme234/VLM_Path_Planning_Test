"""Conservative continuous segment/obstacle collision for planar static maps.

Checks finite polygon edges, circles and blocked raster cell squares against a
moving *circular* robot footprint (the same approximation as CollisionWorld.free).
Not a dynamic/SE(2) or floating-point formal verification certificate.
"""
from __future__ import annotations
import math

_EPS = 1e-9


def _point_segment_d2(p, a, b):
    dx,dy=b[0]-a[0],b[1]-a[1]
    denom=dx*dx+dy*dy
    t=max(0.0,min(1.0,((p[0]-a[0])*dx+(p[1]-a[1])*dy)/denom)) if denom else 0.0
    return (p[0]-a[0]-t*dx)**2+(p[1]-a[1]-t*dy)**2


def _cross(a,b,c):
    return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])


def _on_segment(a,b,p):
    return (min(a[0],b[0])-_EPS <= p[0] <= max(a[0],b[0])+_EPS and
            min(a[1],b[1])-_EPS <= p[1] <= max(a[1],b[1])+_EPS)


def _segment_segment_d2(a,b,c,d):
    o1,o2,o3,o4=_cross(a,b,c),_cross(a,b,d),_cross(c,d,a),_cross(c,d,b)
    if ((o1>_EPS and o2< -_EPS or o1< -_EPS and o2>_EPS) and
        (o3>_EPS and o4< -_EPS or o3< -_EPS and o4>_EPS)):
        return 0.0
    if ((abs(o1)<=_EPS and _on_segment(a,b,c)) or
        (abs(o2)<=_EPS and _on_segment(a,b,d)) or
        (abs(o3)<=_EPS and _on_segment(c,d,a)) or
        (abs(o4)<=_EPS and _on_segment(c,d,b))):
        return 0.0
    return min(_point_segment_d2(a,c,d),_point_segment_d2(b,c,d),
               _point_segment_d2(c,a,b),_point_segment_d2(d,a,b))


def _polygon_too_close(a,b,vertices,r):
    # Endpoint interiors are ruled out by the caller's world.free() checks.
    # Crossing into any polygon from outside entails an edge intersection.
    if not vertices: return False
    threshold=(r+_EPS)**2
    for c,d in zip(vertices,vertices[1:]+vertices[:1]):
        if _segment_segment_d2(a,b,c,d) <= threshold:
            return True
    return False


def _square_too_close(a,b,x,y,r):
    return _polygon_too_close(a,b,[(x,y),(x+1,y),(x+1,y+1),(x,y+1)],r)


def segment_geometry_free(world,a,b):
    """True only when no geometry touches swept centerline with footprint radius.

    Assumes full point sampling (including endpoints) already succeeded.
    """
    r=float(world.radius)
    margin=r+_EPS
    x0=min(a[0],b[0])-margin; x1=max(a[0],b[0])+margin
    y0=min(a[1],b[1])-margin; y1=max(a[1],b[1])+margin
    # Use the collision world's existing spatial index, not an O(all-obstacles)
    # scan. Collect every bucket touched by the radius-expanded segment AABB.
    lo=world._bucket((x0,y0)); hi=world._bucket((x1,y1))
    visited=set()
    for bx in range(lo[0],hi[0]+1):
        for by in range(lo[1],hi[1]+1):
            for idx in world.buckets.get((bx,by),()):
                if idx in visited: continue
                visited.add(idx)
                (ox0,oy0,ox1,oy1),ob=world.geometry[idx]
                if x1<ox0-_EPS or x0>ox1+_EPS or y1<oy0-_EPS or y0>oy1+_EPS:
                    continue
                if ob.shape == 'circle':
                    if (ob.center is not None and ob.radius is not None and
                        _point_segment_d2(ob.center,a,b) <= (ob.radius+margin)**2):
                        return False
                elif ob.vertices and _polygon_too_close(a,b,ob.vertices,r):
                    return False
    # SLAM / raster: compare continuous centerline with each occupied unit square
    # in its radius-expanded AABB. For long segments this is conservative but
    # intentionally not a high-performance supercover-grid implementation.
    grid=world.raster
    if grid is not None:
        rows,cols=grid.shape
        cx0=max(0,math.floor(x0)-1);cx1=min(cols-1,math.floor(x1)+1)
        cy0=max(0,math.floor(y0)-1);cy1=min(rows-1,math.floor(y1)+1)
        for cy in range(cy0,cy1+1):
            for cx in range(cx0,cx1+1):
                if not grid[cy,cx] and _square_too_close(a,b,cx,cy,r):
                    return False
    return True
