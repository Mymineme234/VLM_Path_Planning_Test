"""Image preparation and model-facing renderer, independent of legacy MapRenderer.

IMPORTANT: SLAM uses planning_grid_path (boolean free mask), not raw occmap.
No renderer here accesses a simulator ground truth for limited-FOV tasks.
"""
from __future__ import annotations
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageDraw


def image_to_png(image: Image.Image, max_side: int = 1600) -> bytes:
    if not isinstance(image, Image.Image):
        raise TypeError('Expected PIL.Image.Image')
    image = image.convert('RGB')
    if max_side < 64:
        raise ValueError('max_side must be >= 64')
    if max(image.size) > max_side:
        # Never distort the aspect ratio, and do not upscale small benchmark images.
        image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    with BytesIO() as buffer:
        image.save(buffer, format='PNG', optimize=False)
        return buffer.getvalue()


def render_planning_map(scenario, *, paths=None, size_px: int = 768) -> Image.Image:
    """Quick semantic rendering for future full-map candidate ranking.
    Returns an image containing only the same map the planner sees.
    Does not support unknown/belief maps: those require a different API in Phase 3.
    """
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon, Circle
    from src.environments.obstacles import load_binary_grid
    env = scenario.environment
    min_x, min_y = env.bounds.minimum[:2]
    max_x, max_y = env.bounds.maximum[:2]
    fig, ax = plt.subplots(figsize=(7, 7), dpi=max(72, int(size_px / 7)))
    try:
        raster = env.metadata.get('planning_grid_path')
        if raster:
            grid = load_binary_grid(str(raster))
            ax.imshow(grid, origin='lower', extent=(min_x,max_x,min_y,max_y),
                      cmap='gray', interpolation='nearest', vmin=0, vmax=1)
        else:
            ax.set_facecolor('#ffffff')
            for obs in env.obstacles:
                if obs.shape == 'circle' and obs.center is not None:
                    ax.add_patch(Circle(obs.center, obs.radius, facecolor='#333333', edgecolor='#333333'))
                elif obs.vertices:
                    ax.add_patch(Polygon(obs.vertices, closed=True, facecolor='#333333'))
        for i, path in enumerate(paths or []):
            if not path:
                continue
            color = ('#1877f2', '#e07b00', '#059669', '#9933cc')[i % 4]
            xs, ys = zip(*[p[:2] for p in path])
            ax.plot(xs, ys, '-', color=color, lw=2.5, label=f'Path {i+1}')
        for pos, color, label in ((scenario.start.position, '#16a34a','S'),
                                   (scenario.goal.position, '#dc2626','G')):
            if len(pos)>=2:
                ax.plot(pos[0],pos[1], 'o', color=color, markersize=6)
                ax.text(pos[0],pos[1],label,fontsize=10,fontweight='bold')
        ax.set_xlim(min_x,max_x); ax.set_ylim(min_y,max_y)
        ax.set_aspect('equal'); ax.set_axis_off()
        if paths:
            ax.legend(loc='upper right',fontsize=8)
        with BytesIO() as out:
            fig.savefig(out, format='png', dpi=fig.dpi, bbox_inches='tight', pad_inches=0.12)
            out.seek(0)
            return Image.open(out).convert('RGB').copy()
    finally:
        plt.close(fig)


def synthetic_demo_image(selected=1) -> Image.Image:
    """An explicitly synthetic API/parser test image, NOT a PathEval research sample."""
    image=Image.new('RGB', (520,240), 'white')
    d=ImageDraw.Draw(image)
    for x,label in ((20,'Path 1'),(280,'Path 2')):
        d.rectangle((x,35,x+215,215), outline='black',width=2)
        d.rectangle((x+85,95,x+130,154),fill='#666666')
        d.text((x+10,8),label,fill='black')
        d.ellipse((x+15,95,x+25,105),fill='green')
        d.ellipse((x+183,95,x+193,105),fill='red')
    d.line([(40,100),(65,60),(200,60),(207,100)],fill='blue',width=3)
    d.line([(300,100),(325,192),(470,192),(487,100)],fill='#d97706',width=3)
    return image
