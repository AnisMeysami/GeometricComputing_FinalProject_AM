# -*- coding: utf-8 -*-
"""
views.py - standard camera views (Front/Back/Left/Right/Top), snapshot rendering,
image helpers (thumbnails, side-by-side previews) and the convergence plot.

Head frame convention (same as the alignment): +X = subject's right, +Y = front (nose), +Z = up.

@author: Anis Meysami
"""
import numpy as np
import open3d as o3d
import open3d.visualization.rendering as rendering
from PIL import Image, ImageDraw, ImageFont

# view -> (direction from the head center to the camera, camera up vector)
VIEW_DIRECTIONS = {
    "Front": (np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "Back": (np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "Left": (np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "Right": (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    "Top": (np.array([0.0, 0.0, 1.0]), np.array([0.0, 1.0, 0.0])),
}


def camera_for_view(view, center, radius, aspect=1.0, fov_deg=35.0):
    """Eye / up / field of view so that a sphere (center, radius) fills the picture."""
    direction, up = VIEW_DIRECTIONS[view]
    half_v = np.deg2rad(fov_deg) / 2.0
    half_h = np.arctan(np.tan(half_v) * aspect)
    dist = radius / np.sin(min(half_v, half_h)) * 1.05
    return np.asarray(center) + direction * dist, up, dist


# background of the mesh snapshots: dark, so the light skin-coloured mesh and the
# white / red / blue atlas colours stand out (change here if you prefer another colour)
VIEW_BG = [0.07, 0.08, 0.11, 1.0]


class ViewRenderer:
    """A second, hidden Open3DScene used only to take snapshots from the standard views
    (the interactive 3-D view is not touched)."""

    def __init__(self, renderer):
        self.scene = rendering.Open3DScene(renderer)
        self.scene.set_background(VIEW_BG)
        self.scene.show_axes(False)

    def set_geometries(self, items):
        """items: list of (name, geometry, MaterialRecord)."""
        self.scene.clear_geometry()
        for name, geom, mat in items:
            self.scene.add_geometry(name, geom, mat)

    def render(self, app, view, center, radius, width, height, fov_deg=35.0):
        aspect = width / float(height)
        eye, up, dist = camera_for_view(view, center, radius, aspect, fov_deg)
        cam = self.scene.camera
        cam.set_projection(fov_deg, aspect, max(dist * 0.05, 1.0), dist * 4.0,
                           rendering.Camera.FovType.Vertical)
        cam.look_at(center, eye, up)
        light_dir = (np.asarray(center) - eye) / dist       # light comes from the camera
        self.scene.set_lighting(rendering.Open3DScene.LightingProfile.NO_SHADOWS, light_dir)
        img = app.render_to_image(self.scene, int(width), int(height))
        return np.asarray(img)[:, :, :3].copy()


# ==============================================================================
# Image helpers
# ==============================================================================
PANEL_BG = (46, 56, 66)


def to_o3d_image(rgb):
    return o3d.geometry.Image(np.ascontiguousarray(rgb, dtype=np.uint8))


def fit_into(rgb, width, height, bg=PANEL_BG):
    """Scale an image to fit (width, height) keeping its aspect ratio, letterboxed."""
    im = Image.fromarray(np.asarray(rgb, np.uint8))
    im.thumbnail((int(width), int(height)), Image.LANCZOS)
    canvas = Image.new("RGB", (int(width), int(height)), bg)
    canvas.paste(im, ((int(width) - im.width) // 2, (int(height) - im.height) // 2))
    return np.asarray(canvas)


def placeholder(width, height, text, bg=(70, 80, 90)):
    im = Image.new("RGB", (int(width), int(height)), bg)
    draw = ImageDraw.Draw(im)
    font = _font(max(10, int(height) // 9))
    lines = text.split("\n")
    y = (int(height) - len(lines) * font.size * 1.3) / 2
    for line in lines:
        w = draw.textlength(line, font=font)
        draw.text(((int(width) - w) / 2, y), line, fill=(200, 205, 210), font=font)
        y += font.size * 1.3
    return np.asarray(im)


def _font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                   # Pillow < 10.1
        return ImageFont.load_default()


def side_by_side(view, photo, render, width, height, bg=(30, 34, 40)):
    """Big preview: photo | rendered mesh, with titles, fitted into (width, height)."""
    width, height = int(width), int(height)
    title_h = max(22, height // 22)
    gap = 10
    cell_w, cell_h = (width - 3 * gap) // 2, height - title_h - 2 * gap
    canvas = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(canvas)
    font = _font(int(title_h * 0.75))
    for i, (img, label) in enumerate(((photo, f"{view} photo"), (render, f"{view} view of the mesh"))):
        x0 = gap + i * (cell_w + gap)
        draw.text((x0 + 4, gap // 2), label, fill=(235, 235, 235), font=font)
        if img is None:
            img = placeholder(cell_w, cell_h, "not available")
        canvas.paste(Image.fromarray(fit_into(img, cell_w, cell_h, bg)), (x0, title_h + gap))
    draw.rectangle([0, 0, width - 1, height - 1], outline=(120, 170, 255), width=2)
    return np.asarray(canvas)


# ==============================================================================
# Convergence plot
# ==============================================================================
def convergence_plot(history, tol, refine_start, title, width_px=340, height_px=300, dpi=100):
    """How the alignment converged.
    x-axis: iteration number of the ICP. One iteration = match every point to its closest
            mesh point, then apply one small rotation + translation. Iteration 0 = start pose.
    top:    RMSE (mm) of the point-to-mesh distances after each iteration.
    bottom: |RMSE change| from the previous iteration; the run stops when it drops
            below the threshold (red dashed line)."""
    import matplotlib
    matplotlib.use("Agg", force=False)
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.ticker import MaxNLocator

    h = np.asarray(history, float)
    rs = refine_start if 0 < refine_start < len(h) else len(h)
    # the first fine value is measured at the same pose as the last coarse one
    it = np.concatenate([np.arange(rs), rs - 1 + np.arange(len(h) - rs)]).astype(float)
    n_last = int(it[-1]) if len(it) else 0

    fig = Figure(figsize=(width_px / dpi, height_px / dpi), dpi=dpi, facecolor="#2e3842")
    canvas = FigureCanvasAgg(fig)
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    txt = "#d0d6dc"
    for ax in (ax1, ax2):
        ax.set_facecolor("#232b33")
        ax.tick_params(colors=txt, labelsize=7)
        for sp in ax.spines.values():
            sp.set_color("#6b7782")
        ax.grid(alpha=0.25)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if rs < len(h):                              # shade the fine stage
            ax.axvspan(rs - 1, n_last, color="#5cff8a", alpha=0.07, lw=0)
    ax1.set_xlim(-0.5, max(n_last, 1) + 0.5)

    ax1.plot(it[:rs], h[:rs], "o-", color="#6fb3ff", lw=1.3, ms=2.5, label="coarse (2000 pts)")
    if rs < len(h):
        ax1.plot(it[rs:], h[rs:], "o-", color="#5cff8a", lw=1.3, ms=2.5, label="fine (all points)")
    ax1.legend(fontsize=6.5, facecolor="#2e3842", edgecolor="#6b7782", labelcolor=txt, loc="upper right")
    ax1.set_ylabel("RMSE (mm)", color=txt, fontsize=8)
    ax1.set_title(f"{title}: error after each iteration", color="#ffffff", fontsize=8.5)

    xs, ds = [], []
    for a, b in ((0, rs), (rs, len(h))):
        if b - a >= 2:
            xs.append(it[a + 1:b]); ds.append(np.abs(np.diff(h[a:b])))
    for x, d, col in zip(xs, ds, ("#6fb3ff", "#5cff8a")):
        ax2.semilogy(x, np.maximum(d, 1e-7), "o-", color=col, lw=1.0, ms=2.5)
    ax2.axhline(tol, color="#ff5c5c", lw=1.0, ls="--")
    ax2.text(0.02, tol, f"stop when below {tol:g} mm", color="#ff8080", fontsize=6.5, va="bottom",
             transform=ax2.get_yaxis_transform())
    ax2.set_ylabel("RMSE change (mm)", color=txt, fontsize=8)
    ax2.set_xlabel("Iteration number  (0 = starting position)", color=txt, fontsize=8)
    if ds and len(ds[-1]) and ds[-1][-1] < tol:
        x_end, d_end = xs[-1][-1], max(ds[-1][-1], 1e-7)
        ax2.plot(x_end, d_end, "o", color="#ffffff", ms=5, mfc="none")
        ax2.annotate(f"stopped at {int(x_end)}", (x_end, d_end), color="#ffffff", fontsize=7,
                     xytext=(-40, 30), textcoords="offset points", ha="right",
                     arrowprops=dict(arrowstyle="-", color="#ffffff", lw=0.6))
    fig.tight_layout(pad=0.6)
    canvas.draw()
    return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()
