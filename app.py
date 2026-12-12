# -*- coding: utf-8 -*-
"""
app.py - GUI: automatic alignment of reconstructed points to a head mesh,
photo / mesh view comparison, and atlas deformation.

@author: Anis Meysami
"""
import json
import os
import sys
import threading

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

from head_io import (VIEW_NAMES, SubjectFolderError, find_subject_files, load_mesh, load_photo,
                     load_points, save_volume_mat)
from alignment import align_points_to_mesh, extract_scalp_surface, rotation_to_euler_deg
from deformation import deform_atlas_to_points, inverted_tets
from comparison import compare_atlas_with_head, colormap, diverging_colormap, surface_distance
from scan_compare import (ScanFolderError, compare_scan_folder, error_bar_plot, find_scan_folder,
                          label_name, save_comparison)
from views import (VIEW_DIRECTIONS, ViewRenderer, convergence_plot, fit_into, placeholder,
                   side_by_side, to_o3d_image)


# Defaults

DEFAULT_FRONT_FID = 5          # fiducial label on the FRONT of the head (forehead)
DEFAULT_BACK_FID = 9           # fiducial label on the BACK of the head (occiput)
DEFAULT_RIGHT_FID = None       # optional fiducial on the subject's RIGHT side
DEFAULT_TOL = 1e-3             # convergence threshold on the change of RMSE (mm)
DEFAULT_MAX_ITER = 500
SETTINGS_FILE = os.path.join(os.path.expanduser("~"), ".head_align_gui.json")

HEAD_COLOR = [0.87, 0.76, 0.66]
MESH_VIEW_GEOMS = ("Head", "Points", "Atlas", "AtlasRigid", "ScanPts")
SCAN_VIEW_GEOMS = ("ScanRecon", "ScanReconCloud", "ScanPtsSVD", "ScanLines")
RECON_COLOR = [0.05, 0.25, 1.0]     # reconstructed points: blue
SCAN_COLOR = [1.0, 0.15, 0.15]      # 3-D scan points: red
ERROR_LINE_COLOR = [1.0, 0.85, 0.2]
ATLAS_COLOR = [0.62, 0.74, 0.95]
OUT_SUBFOLDER = "AtlasAlignment"


def _load_settings():
    try:
        with open(SETTINGS_FILE) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_settings(**kw):
    s = _load_settings()
    s.update(kw)
    try:
        with open(SETTINGS_FILE, "w") as f:
            json.dump(s, f, indent=2)
    except Exception:
        pass


def set_image(widget, rgb):

    widget.ui_image = gui.UIImage(to_o3d_image(rgb))


WINDOW_TITLE = "Head Alignment & Atlas Deformation"


def _screen_size():
    try:
        import tkinter
        root = tkinter.Tk()
        root.withdraw()
        size = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return size
    except Exception:
        return 1700, 1000


class HeadAlignApp:
    LEFT_W = 380
    RIGHT_W = 380

    def __init__(self, subject_folder=None, atlas_file=None):
        self.settings = _load_settings()
        self._reset_state()
        self.atlas_file = atlas_file
        self.scan_cmp = None            # 3-D scan vs reconstruction comparison
        self.scan_in_head = None        # scan points in the head mesh frame (after mesh alignment)
        self.atlas = None
        self.atlas_scalp = None
        self._busy = False

        self.app = gui.Application.instance
        self.app.initialize()
        sw, sh = _screen_size()
        self.window = self.app.create_window(WINDOW_TITLE, max(1200, sw), max(800, sh - 60), 0, 0)
        self._maximize_tries = 0
        self.window.set_on_tick_event(self._on_tick)
        em = self.window.theme.font_size
        self.em = em

        self.scene_widget = gui.SceneWidget()
        self.scene_widget.scene = rendering.Open3DScene(self.window.renderer)
        self.scene_widget.scene.set_background([0.18, 0.22, 0.26, 1.0])
        self.scene_widget.scene.show_axes(True)
        self.scene_widget.set_on_mouse(self._on_scene_mouse)

        self._make_materials()
        self._build_left_panel()
        self._build_right_panel()

        # hover preview drawn over the 3-D view (added last so it is on top)
        self.preview = gui.ImageWidget()
        self.preview.visible = False
        self.preview.set_on_mouse(self._on_preview_mouse)
        self._preview_view = None
        self._preview_cache = {}

        self.window.add_child(self.scene_widget)
        self.window.add_child(self.left_panel)
        self.window.add_child(self.right_panel)
        self.window.add_child(self.preview)
        self.window.add_child(self.preview_bar)
        self.window.set_on_layout(self._on_layout)

        self.view_renderer = None
        self.folder = None              # the one folder chosen at the top of the right panel
        self.view_mode = "mesh"         # "scan" = SVD view (points only), "mesh" = head mesh view
        if subject_folder:
            self._set_folder(subject_folder)

    def _on_tick(self):
        """First ticks after start: maximize the window (fills the screen, keeps the taskbar)."""
        if self._maximize_tries < 0:
            return False
        self._maximize_tries += 1
        done = True
        if sys.platform.startswith("win"):
            try:
                import ctypes
                hwnd = ctypes.windll.user32.FindWindowW(None, WINDOW_TITLE)
                if hwnd:
                    ctypes.windll.user32.ShowWindow(hwnd, 3)        # SW_MAXIMIZE
                else:
                    done = False
            except Exception:
                pass
        if done or self._maximize_tries > 50:
            self._maximize_tries = -1
        return False

    def _reset_state(self):
        self.subject = None
        self.head = None
        self.scalp = None
        self.points = None
        self.photos = {}
        self.renders = {}
        self.align = None
        self.P_head = None              # aligned points (head mesh frame)
        self.atlas_align = None
        self.T_atlas_to_head = None
        self.atlas_rigid_V = None       # atlas before deformation, head frame
        self.atlas_def_V = None         # deformed atlas, head frame
        self.warp = None
        self.def_stats = None
        self.cmp = None
        self.plots = {}
        self.label_objs = []
        self.marker_h = None
        self.marker_h_label = {}

    # UI construction

    def _make_materials(self):
        self.head_mat = rendering.MaterialRecord()
        self.head_mat.shader = "defaultLitTransparency"
        self.head_mat.base_color = HEAD_COLOR + [0.70]
        self.atlas_mat = rendering.MaterialRecord()
        self.atlas_mat.shader = "defaultLitTransparency"
        self.atlas_mat.base_color = [1.0, 1.0, 1.0, 0.9]
        self.pcd_mat = rendering.MaterialRecord()
        self.pcd_mat.shader = "defaultUnlit"
        self.pcd_mat.point_size = 7.0
        self.scan_mat = rendering.MaterialRecord()
        self.scan_mat.shader = "defaultLit"
        self.scan_wire_mat = rendering.MaterialRecord()     # SVD view: red wire spheres, so the
        self.scan_wire_mat.shader = "unlitLine"            # blue point inside stays visible
        self.scan_wire_mat.line_width = 1.5
        self.recon_sph_mat = rendering.MaterialRecord()
        self.recon_sph_mat.shader = "defaultLit"
        self.err_line_mat = rendering.MaterialRecord()
        self.err_line_mat.shader = "unlitLine"
        self.err_line_mat.line_width = 2.0
        self.line_mat = rendering.MaterialRecord()
        self.line_mat.shader = "unlitLine"
        self.line_mat.line_width = 1.0
        self.line_mat.base_color = [0.55, 0.75, 1.0, 1.0]

    def _small_button(self, text, cb, tooltip=""):
        b = gui.Button(text)
        b.horizontal_padding_em = 0.4
        b.vertical_padding_em = 0.1
        b.set_on_clicked(cb)
        if tooltip:
            b.tooltip = tooltip
        return b

    def _build_left_panel(self):
        em = self.em
        lp = gui.ScrollableVert(0.35 * em, gui.Margins(0.5 * em, 0.5 * em, 0.5 * em, 0.5 * em))
        self.left_panel = lp
        lp.add_child(gui.Label("Photos  |  mesh seen from the same angle"))
        lp.add_child(gui.Label("Hover = enlarge.  Click = open with save buttons."))

        # --- saving the images ---
        sv = gui.CollapsableVert("Save images", 0.25 * em, gui.Margins(0.4 * em, 0, 0, 0))
        h = gui.Horiz(4)
        h.add_child(self._small_button("Save ALL photos + mesh views",
                                       lambda: self._save_view_images(VIEW_NAMES, True, True)))
        sv.add_child(h)
        self.cb_save_pair = gui.Checkbox("Also save photo + mesh side by side")
        sv.add_child(self.cb_save_pair)
        self.view_res_combo = gui.Combobox()
        for t in ("1024", "2048", "4096"):
            self.view_res_combo.add_item(t)
        self.view_res_combo.selected_index = 1
        h = gui.Horiz(4)
        h.add_child(gui.Label("Mesh image size (px):"))
        h.add_child(self.view_res_combo)
        sv.add_child(h)
        self.view_dir_label = gui.Label("Folder: <subject>/ViewImages")
        sv.add_child(self.view_dir_label)
        sv.add_child(self._small_button("Change folder...", self._ask_view_dir))
        sv.add_child(gui.Label("Mesh images show what is ticked under 'Display'."))
        self.left_status = gui.Label("")
        sv.add_child(self.left_status)
        lp.add_child(sv)

        inner = self.LEFT_W - int(em) - 8
        self.thumb_w = (inner - 6) // 2
        self.thumb_h = int(self.thumb_w * 0.95)
        self.thumbs = {}
        for view in VIEW_NAMES:
            lp.add_child(gui.Label(view))
            row = gui.Horiz(6)
            pw = gui.ImageWidget(to_o3d_image(placeholder(self.thumb_w, self.thumb_h, "no photo")))
            rw = gui.ImageWidget(to_o3d_image(placeholder(self.thumb_w, self.thumb_h, "mesh view")))
            for w in (pw, rw):
                w.set_on_mouse(lambda e, v=view: self._on_thumb_mouse(v, e))
                row.add_child(w)
            lp.add_child(row)
            self.thumbs[view] = (pw, rw)

        # bar under the enlarged view (visible when a thumbnail was clicked)
        self.preview_bar = gui.Horiz(0.4 * em, gui.Margins(0.4 * em, 0.3 * em, 0.4 * em, 0.3 * em))
        self.preview_bar.background_color = gui.Color(0.10, 0.12, 0.15, 0.95)
        self.preview_bar_label = gui.Label("Front")
        self.preview_bar.add_child(self.preview_bar_label)
        for text, fn in (("Save photo", lambda: self._save_view_images([self._pinned], True, False)),
                         ("Save mesh view", lambda: self._save_view_images([self._pinned], False, True)),
                         ("Save both", lambda: self._save_view_images([self._pinned], True, True)),
                         ("Save side by side", lambda: self._save_view_images([self._pinned], False, False,
                                                                             pair=True)),
                         ("Turn 3-D view here", lambda: self._turn_to(self._pinned)),
                         ("Close", self._unpin)):
            self.preview_bar.add_child(self._small_button(text, fn))
        self.preview_bar.visible = False
        self._pinned = None

    def _build_right_panel(self):
        em = self.em
        p = gui.ScrollableVert(0.4 * em, gui.Margins(0.75 * em, 0.75 * em, 0.75 * em, 0.75 * em))
        self.right_panel = p

        # --- 1. folder + 3-D scan vs reconstruction ---
        sec = gui.CollapsableVert("1. 3-D scan vs reconstruction (SVD)", 0.3 * em, gui.Margins(0.5 * em, 0, 0, 0))
        b = gui.Button("Choose folder...")
        b.set_on_clicked(self._ask_folder)
        sec.add_child(b)
        self.folder_label = gui.Label("(no folder chosen)")
        sec.add_child(self.folder_label)
        b = gui.Button("Align points by SVD")
        b.set_on_clicked(self._on_svd)
        sec.add_child(b)
        self.scan_label = gui.Label("")
        sec.add_child(self.scan_label)
        self.err_plot_w = self.RIGHT_W - int(2.5 * em) - 10
        self.err_plot_h = int(self.err_plot_w * 0.7)
        self.err_plot = gui.ImageWidget(to_o3d_image(placeholder(self.err_plot_w, self.err_plot_h, "")))
        self.err_plot.visible = False
        sec.add_child(self.err_plot)
        self.save_scan_btn = gui.Button("Save errors")
        self.save_scan_btn.set_on_clicked(self._on_save_scan)
        self.save_scan_btn.visible = False
        sec.add_child(self.save_scan_btn)
        p.add_child(sec)

        # --- alignment ---
        sec = gui.CollapsableVert("2. Automatic alignment (points -> head mesh)", 0.3 * em,
                                  gui.Margins(0.5 * em, 0, 0, 0))
        self.front_combo, self.back_combo, self.right_combo = gui.Combobox(), gui.Combobox(), gui.Combobox()
        for text, cb in (("Fiducial on the FRONT (forehead):", self.front_combo),
                         ("Fiducial on the BACK (occiput):", self.back_combo),
                         ("Fiducial on the RIGHT side (optional):", self.right_combo)):
            cb.add_item("(none)")
            cb.enabled = False
            sec.add_child(self._row(text, cb))
        self.tol_edit = gui.NumberEdit(gui.NumberEdit.DOUBLE)
        self.tol_edit.decimal_precision = 4
        self.tol_edit.set_limits(1e-6, 1.0)
        self.tol_edit.set_value(DEFAULT_TOL)
        self.maxit_edit = gui.NumberEdit(gui.NumberEdit.INT)
        self.maxit_edit.set_limits(10, 5000)
        self.maxit_edit.set_value(DEFAULT_MAX_ITER)
        h = gui.Horiz(0.5 * em)
        h.add_child(self._row("Threshold dRMSE (mm):", self.tol_edit))
        h.add_child(self._row("Max iterations:", self.maxit_edit))
        sec.add_child(h)
        b = gui.Button("Run alignment")
        b.set_on_clicked(self._on_run_alignment)
        sec.add_child(b)
        self.subject_label = gui.Label("")
        sec.add_child(self.subject_label)
        self.align_label = gui.Label("")
        sec.add_child(self.align_label)
        self.plot_combo = gui.Combobox()
        self.plot_combo.add_item("Points -> head mesh")
        self.plot_combo.add_item("Points -> atlas")
        self.plot_combo.set_on_selection_changed(lambda *_: self._show_plot())
        sec.add_child(self._row("Convergence plot:", self.plot_combo))
        self.plot_w = self.RIGHT_W - int(2.5 * em) - 10
        self.plot_h = int(self.plot_w * 0.95)
        self.plot_widget = gui.ImageWidget(to_o3d_image(placeholder(self.plot_w, self.plot_h,
                                                                    "convergence plot\nappears here")))
        sec.add_child(self.plot_widget)
        sec.add_child(gui.Label(
            "x-axis: iteration number (0 = start position).\n"
            "One iteration = match each point to the closest\n"
            "mesh point, then move the points by one small\n"
            "rotation + translation.\n"
            "Top: RMSE, the point-to-mesh distance (mm).\n"
            "Bottom: change of RMSE since the previous\n"
            "iteration. It stops below the red threshold.\n"
            "Blue = coarse (2000 points), green = all points."))
        p.add_child(sec)

        # --- atlas ---
        sec = gui.CollapsableVert("3. Atlas deformation (atlas -> points)", 0.3 * em,
                                  gui.Margins(0.5 * em, 0, 0, 0))
        self.atlas_label = gui.Label(self._atlas_text())
        sec.add_child(self.atlas_label)
        b = gui.Button("Choose atlas...")
        b.set_on_clicked(lambda: self._ask_atlas_file(then=None))
        sec.add_child(b)
        params = gui.CollapsableVert("Deformation settings", 0.3 * em, gui.Margins(0.5 * em, 0, 0, 0))
        self.scale_combo = gui.Combobox()
        for t in ("Full affine (3 scale factors)",
                  "Uniform scale (1 factor; try if the lower edge flares)", "None (rigid only)"):
            self.scale_combo.add_item(t)
        self.scale_combo.selected_index = 0
        params.add_child(self._row("Stage A: head size", self.scale_combo))
        self.height_combo = gui.Combobox()
        for t in ("No correction (points are on the scalp)",
                  "Same height for every marker (mm below)",
                  "Per fiducial, measured on this subject's MRI"):
            self.height_combo.add_item(t)
        self.height_combo.selected_index = 1
        params.add_child(self._row("Marker height above the scalp:", self.height_combo))
        self.height_slider = self._slider(0.0, 25.0, 8.0)
        params.add_child(self._row("Marker height (mm):", self.height_slider))
        self.height_hint = gui.Label("(measured heights appear after the alignment)")
        params.add_child(self.height_hint)
        self.affreg_slider = self._slider(0.1, 5.0, 1.0)
        params.add_child(self._row("Affine regularization (higher = closer to rigid):", self.affreg_slider))
        self.sigma_slider = self._slider(10.0, 100.0, 30.0)
        params.add_child(self._row("Smoothness length (mm):", self.sigma_slider))
        self.stiff_slider = self._slider(-3.0, 0.5, np.log10(0.05))
        params.add_child(self._row("Stiffness log10(lambda):", self.stiff_slider))
        self.maxd_slider = self._slider(2.0, 40.0, 20.0)
        params.add_child(self._row("Max pull per step (mm):", self.maxd_slider))
        self.levels_slider = gui.Slider(gui.Slider.INT)
        self.levels_slider.set_limits(1, 5)
        self.levels_slider.int_value = 3
        params.add_child(self._row("Coarse-to-fine levels:", self.levels_slider))
        self.region_slider = self._slider(10.0, 150.0, 40.0)
        params.add_child(self._row("Comparison region: within (mm) of the points:", self.region_slider))
        params.set_is_open(False)
        sec.add_child(params)
        b = gui.Button("Align and deform atlas")
        b.set_on_clicked(self._on_deform)
        sec.add_child(b)
        b = gui.Button("Undo deformation")
        b.set_on_clicked(self._on_undo_deform)
        sec.add_child(b)
        self.deform_label = gui.Label("")
        sec.add_child(self.deform_label)
        p.add_child(sec)

        # --- display ---
        sec = gui.CollapsableVert("Display", 0.3 * em, gui.Margins(0.5 * em, 0, 0, 0))
        self.mode_combo = gui.Combobox()
        self.mode_combo.add_item("Head mesh (alignment / atlas)")
        self.mode_combo.add_item("SVD: aligned points + 3-D scan points")
        self.mode_combo.set_on_selection_changed(lambda *_: self._on_mode_combo())
        sec.add_child(self._row("3-D view:", self.mode_combo))
        self.cb_head = gui.Checkbox("Show head mesh (original subject mesh)")
        self.cb_head.checked = True
        self.cb_atlas = gui.Checkbox("Show deformed atlas")
        self.cb_atlas.checked = True
        self.cb_atlas_rigid = gui.Checkbox("Show atlas before deformation (wireframe)")
        self.cb_points = gui.Checkbox("Show reconstructed points (blue)")
        self.cb_points.checked = True
        self.cb_scan = gui.Checkbox("Show 3-D scan points (red)")
        self.cb_scan.checked = True
        self.cb_err_lines = gui.Checkbox("Show error lines (SVD view)")
        self.cb_err_lines.checked = True
        self.cb_labels = gui.Checkbox("Show fiducial labels")
        self.cb_labels.checked = True
        self.cb_axes = gui.Checkbox("Show X / Y / Z axes")
        self.cb_axes.checked = True
        for cb in (self.cb_head, self.cb_atlas, self.cb_atlas_rigid, self.cb_points, self.cb_scan,
                   self.cb_err_lines, self.cb_labels, self.cb_axes):
            cb.set_on_checked(lambda _c: self._on_display_changed())
            sec.add_child(cb)
        self.head_opacity = self._slider(0.1, 1.0, 0.70, self._on_display_changed)
        sec.add_child(self._row("Head mesh opacity:", self.head_opacity))
        self.atlas_opacity = self._slider(0.1, 1.0, 0.9, self._on_display_changed)
        sec.add_child(self._row("Atlas opacity:", self.atlas_opacity))
        self.color_combo = gui.Combobox()
        for t in ("Plain", "Displacement (how far the atlas moved)", "Distance to head mesh (blue in / red out)"):
            self.color_combo.add_item(t)
        self.color_combo.selected_index = 2
        self.color_combo.set_on_selection_changed(lambda *_: self._on_display_changed())
        sec.add_child(self._row("Atlas colors:", self.color_combo))
        p.add_child(sec)

        b = gui.Button("Save results")
        b.set_on_clicked(self._on_save)
        p.add_child(b)
        self.status_label = gui.Label("Choose a subject folder to start.")
        p.add_child(self.status_label)

    def _row(self, text, w):
        r = gui.Vert(2)
        r.add_child(gui.Label(text))
        r.add_child(w)
        return r

    def _slider(self, lo, hi, v, cb=None):
        s = gui.Slider(gui.Slider.DOUBLE)
        s.set_limits(lo, hi)
        s.double_value = float(v)
        if cb:
            s.set_on_value_changed(lambda _: cb())
        return s

    def _on_layout(self, ctx):
        r = self.window.content_rect
        lw, rw = self.LEFT_W, self.RIGHT_W
        self.left_panel.frame = gui.Rect(r.x, r.y, lw, r.height)
        self.right_panel.frame = gui.Rect(r.get_right() - rw, r.y, rw, r.height)
        self.scene_rect = gui.Rect(r.x + lw, r.y, r.width - lw - rw, r.height)
        self.scene_widget.frame = self.scene_rect
        self._place_preview()

    def _place_preview(self):
        sr = getattr(self, "scene_rect", None)
        if sr is None:
            return
        m = 12
        w = max(200, min(sr.width - 2 * m, 1100))
        h = max(120, min(int(w * 0.55), sr.height - 2 * m))
        self.preview_size = (w, h)
        self.preview.frame = gui.Rect(sr.x + m, sr.y + m, w, h)
        bar_h = int(2.2 * self.em)
        self.preview_bar.frame = gui.Rect(sr.x + m, sr.y + m + h, w, bar_h)

    # Helpers

    def _status(self, msg):
        print(msg)
        self.status_label.text = msg
        self.window.set_needs_layout()

    def _post(self, fn):
        self.app.post_to_main_thread(self.window, fn)

    def _post_status(self, msg):
        print(msg)
        self._post(lambda: setattr(self.status_label, "text", msg))

    def _error(self, title, msg):
        print(f"{title}: {msg}")
        self.status_label.text = f"{title}: {msg}"
        self.window.show_message_box(title, msg)

    def _start(self, msg, work):
        """Run `work` in a background thread; the window stays responsive."""
        if self._busy:
            self._status("Busy - please wait for the current step to finish.")
            return False
        self._busy = True
        self._status(msg)

        def run():
            try:
                work()
            except Exception as ex:
                import traceback
                traceback.print_exc()
                err = str(ex)

                def fail():
                    self._busy = False
                    self._error("Error", err)
                self._post(fail)
        threading.Thread(target=run, daemon=True).start()
        return True

    def _done(self):
        self._busy = False

    def _hint_mask(self, combo):
        i = combo.selected_index
        if self.points is None or self.points.labels is None or i <= 0:
            return None
        return self.points.mask(self.points.unique_labels[i - 1])

    def _masks(self):
        return dict(front_mask=self._hint_mask(self.front_combo), back_mask=self._hint_mask(self.back_combo),
                    right_mask=self._hint_mask(self.right_combo))

    def _atlas_text(self):
        return "Atlas: " + (os.path.basename(self.atlas_file) if self.atlas_file else "(not chosen)")


    def _ask_folder(self):
        dlg = gui.FileDialog(gui.FileDialog.OPEN_DIR, "Choose the folder", self.window.theme)
        last = self.settings.get("last_folder")
        if last and os.path.isdir(os.path.dirname(last)):
            dlg.set_path(os.path.dirname(last))
        dlg.set_on_cancel(self.window.close_dialog)

        def done(path):
            self.window.close_dialog()
            self._set_folder(path)
        dlg.set_on_done(done)
        self.window.show_dialog(dlg)

    def _set_folder(self, folder):
        """Remember the folder, list what it contains, show its photos and fill the
        fiducial lists. Nothing is aligned yet."""
        if not os.path.isdir(folder):
            self._error("Not a folder", folder)
            return
        if self._busy:
            self._status("Busy - please wait for the current step to finish.")
            return
        self.folder = folder
        self.settings["last_folder"] = folder
        _save_settings(last_folder=folder)
        # forget everything from the previous folder
        self._clear_scene()
        self._reset_state()
        self.scan_cmp = self.scan_in_head = None
        self._set_mode("mesh")
        self.scan_label.text = ""
        self.err_plot.visible = self.save_scan_btn.visible = False
        self.subject_label.text = ""
        self.align_label.text = ""
        self.deform_label.text = ""
        self.plots = {}
        self._show_plot()

        from head_io import SUBFOLDERS, _find_subfolder
        from scan_compare import RECON_ALIASES, SCAN_ALIASES, _sub
        has = {"3DScanPoints": _sub(folder, SCAN_ALIASES), "ReconstructedPoints": _sub(folder, RECON_ALIASES),
               "Mesh": _find_subfolder(folder, SUBFOLDERS["mesh"]),
               "EssentialImage": _find_subfolder(folder, SUBFOLDERS["images"])}
        name = os.path.basename(os.path.normpath(folder))
        missing = [k for k, v in has.items() if not v]
        self.folder_label.text = f"Folder: {name}" + (f"\nNo {', no '.join(missing)} folder" if missing else "")
        self.view_dir = None
        self.view_dir_label.text = f"Folder: {os.path.join(name, 'ViewImages')}"
        for view in VIEW_NAMES:
            pw, rw = self.thumbs[view]
            set_image(pw, placeholder(self.thumb_w, self.thumb_h, "no photo"))
            set_image(rw, placeholder(self.thumb_w, self.thumb_h, "mesh view"))
        self.window.set_needs_layout()

        def work():
            labels, photos = [], {}
            try:
                files = find_subject_files(folder) if has["Mesh"] else None
            except SubjectFolderError:
                files = None
            if has["ReconstructedPoints"]:
                from scan_compare import _first_file
                ply, _ = _first_file(has["ReconstructedPoints"], (".ply",))
                if ply:
                    pts = load_points(ply)
                    labels = [int(l) for l in pts.unique_labels]
            if has["EssentialImage"]:
                from head_io import IMAGE_EXT, _files_with_ext, _match_view_images
                for view, path in _match_view_images(_files_with_ext(has["EssentialImage"], IMAGE_EXT)).items():
                    try:
                        photos[view] = load_photo(path)
                    except Exception:
                        pass
            del files

            def fin():
                self._done()
                self._fill_hint_combos(labels)
                self.photos = photos
                for view in VIEW_NAMES:
                    if view in photos:
                        set_image(self.thumbs[view][0], fit_into(photos[view], self.thumb_w, self.thumb_h))
                self._preview_cache.clear()
                self._status(f"Folder '{name}' chosen. 'Align points by SVD' compares it with the 3-D scan; "
                             "'Run alignment' aligns the points to the head mesh.")
            self._post(fin)

        self._start(f"Reading {name} ...", work)

    def _set_mode(self, mode):
        self.view_mode = mode
        self.mode_combo.selected_index = 1 if mode == "scan" else 0

    def _on_mode_combo(self):
        mode = "scan" if self.mode_combo.selected_index == 1 else "mesh"
        if mode == "scan" and self.scan_cmp is None:
            self.mode_combo.selected_index = 0
            self._status("Run 'Align points by SVD' first.")
            return
        if mode == "mesh" and self.head is None:
            self.mode_combo.selected_index = 1
            self._status("Run 'Run alignment' first to load the head mesh.")
            return
        self.view_mode = mode
        self._on_display_changed(render_views=False)
        bounds = self.scene_widget.scene.bounding_box
        if mode == "scan":
            self.scene_widget.setup_camera(60.0, bounds, bounds.get_center())
        else:
            self._look_from(np.array([0.55, 0.75, 0.45]), np.array([0.0, 0.0, 1.0]))

    def _fill_hint_combos(self, labels):
        """Fiducial lists; keeps the current choice when that label still exists."""
        for cb, default in ((self.front_combo, DEFAULT_FRONT_FID), (self.back_combo, DEFAULT_BACK_FID),
                            (self.right_combo, DEFAULT_RIGHT_FID)):
            current = cb.selected_text if cb.number_of_items > 1 else None
            cb.clear_items()
            cb.add_item("(none)")
            for l in labels:
                cb.add_item(f"fid{l}")
            cb.enabled = bool(labels)
            names = [f"fid{l}" for l in labels]
            if current in names or current == "(none)":
                cb.selected_index = 0 if current == "(none)" else names.index(current) + 1
            else:
                cb.selected_index = labels.index(default) + 1 if default in labels else 0

    def _on_run_alignment(self):
        """Load the mesh of the chosen folder (once) and align the points to it."""
        if not self.folder:
            self._error("No folder", "Choose a folder first (section 1).")
            return
        from head_io import SUBFOLDERS, _find_subfolder
        if _find_subfolder(self.folder, SUBFOLDERS["mesh"]) is None:
            self._error("No Mesh folder",
                        f"The current folder '{os.path.basename(os.path.normpath(self.folder))}' doesn't have "
                        "a Mesh folder,\nso the points cannot be aligned to a head mesh.")
            return
        if self.subject is not None and os.path.normpath(self.subject.folder) == os.path.normpath(self.folder):
            self._run_alignment()
        else:
            self._load_subject(self.folder, then_align=True)

    def _load_subject(self, folder, then_align=False):
        try:
            files = find_subject_files(folder)
        except SubjectFolderError as ex:
            self._error("Invalid subject folder", str(ex))
            return

        def work():
            self._post_status(f"Reading head mesh {os.path.basename(files.mesh_file)} ...")
            head = load_mesh(files.mesh_file)
            scalp = extract_scalp_surface(head.V, head.F)
            self._post_status(f"Reading points {os.path.basename(files.points_file)} ...")
            points = load_points(files.points_file)
            photos, warnings = {}, list(files.warnings)
            for view, path in files.image_files.items():
                try:
                    photos[view] = load_photo(path)
                except Exception as ex:
                    warnings.append(f"could not read {os.path.basename(path)} ({ex})")
            self._post(lambda: self._subject_loaded(files, head, scalp, points, photos, warnings, then_align))

        self._start(f"Loading {folder} ...", work)

    def _subject_loaded(self, files, head, scalp, points, photos, warnings, then_align=False):
        self._done()
        _save_settings(last_folder=files.folder)
        self.settings["last_folder"] = files.folder
        self._clear_scene()
        self._reset_state()
        self.subject, self.head, self.scalp, self.points, self.photos = files, head, scalp, points, photos
        self.scan_in_head = None

        txt = [f"Mesh:   {os.path.basename(files.mesh_file)}"
               + (f" (struct '{head.volume['key']}')" if head.volume else "")
               + f"  ({len(head.V)} skin vertices)",
               f"Points: {os.path.basename(files.points_file)}  ({len(points.xyz)} pts, "
               f"{len(points.unique_labels)} labels)",
               ]
        txt += [f"Note: {w}" for w in warnings if "EssentialImage" not in w and "no photo" not in w]
        self.subject_label.text = "\n".join(txt)
        self.view_dir = None                      # view images go to <subject>/ViewImages
        self.view_dir_label.text = f"Folder: {os.path.join(files.name, 'ViewImages')}"

        # orientation hints (keeps what was chosen after picking the folder)
        self._fill_hint_combos([int(l) for l in points.unique_labels])
        self._set_mode("mesh")

        # thumbnails: photos now, renders after the alignment
        for view in VIEW_NAMES:
            pw, rw = self.thumbs[view]
            img = (fit_into(photos[view], self.thumb_w, self.thumb_h) if view in photos
                   else placeholder(self.thumb_w, self.thumb_h, "no photo"))
            set_image(pw, img)
            set_image(rw, placeholder(self.thumb_w, self.thumb_h, "after\nalignment"))
        self._preview_cache.clear()

        sc = self.scene_widget.scene
        sc.add_geometry("Head", head.to_o3d(HEAD_COLOR), self.head_mat)
        bounds = sc.bounding_box
        self.scene_widget.setup_camera(60.0, bounds, bounds.get_center())
        self.window.set_needs_layout()
        self._render_views()                      # mesh only until the points are aligned
        self._look_from(np.array([0.55, 0.75, 0.45]), np.array([0.0, 0.0, 1.0]))
        if then_align:
            self._run_alignment()
        else:
            self._status("Mesh loaded. Check the FRONT / BACK fiducials, then click 'Run alignment'.")


    # 1. Alignment

    def _run_alignment(self):
        if self.points is None:
            self._status("Choose a subject folder first.")
            return
        masks = self._masks()
        tol = float(self.tol_edit.double_value)
        max_iter = int(self.maxit_edit.int_value)
        xyz, scalp = self.points.xyz, self.scalp

        def work():
            res = align_points_to_mesh(xyz, scalp, tol=tol, max_iter=max_iter, progress=self._post_status, **masks)
            plot = convergence_plot(res.history, res.tol, res.refine_start, "Points -> head mesh",
                                    self.plot_w, self.plot_h)
            self._post(lambda: self._alignment_done(res, plot))

        self._start(f"Aligning points to the head mesh (threshold {tol:g} mm) ...", work)

    def _alignment_done(self, res, plot):
        self._done()
        if self.atlas_def_V is not None:          # the old deformation used the old points
            self._remove_atlas()
        self.align = res
        self._set_mode("mesh")
        self.P_head = res.transform.apply(self.points.xyz)
        self.scan_in_head = None
        sc_cmp = self.scan_cmp
        if sc_cmp is not None and os.path.normpath(sc_cmp.folder.folder) == os.path.normpath(self.subject.folder):
            # scan -> reconstruction frame (inverse SVD fit) -> head mesh frame
            self.scan_in_head = res.transform.apply(sc_cmp.scan_to_recon(sc_cmp.scan))
        self.plots = {0: plot}
        self.plot_combo.selected_index = 0
        self._show_plot()

        notes = []
        if res.mirrored:
            notes.append("Points were a mirror image -> reflection applied automatically.")
        if not res.hint_ok:
            notes.append("WARNING: no fit satisfies the front/back hints - check the chosen fiducials.")
        if not res.used_hints:
            notes.append("No hints: choose FRONT and BACK fiducials to fix front/back.")
        e = rotation_to_euler_deg(res.transform.A @ (np.diag([-1.0, 1, 1]) if res.mirrored else np.eye(3)))
        self.align_label.text = "\n".join(
            [f"RMSE (90% closest points): {res.rmse:.3f} mm",
             f"Iterations: {res.n_iter}  (coarse {res.n_coarse} on 2000 points + "
             f"fine {res.n_refine} on all points; best of {res.n_starts} start positions)",
             (f"Converged: |dRMSE| < {res.tol:g} mm at iteration {res.n_iter}" if res.converged
              else f"NOT converged: stopped at max. iterations ({res.n_iter}), "
                   f"last |dRMSE| = {abs(res.history[-1] - res.history[-2]):.2g} mm"),
             f"Rotation XYZ (deg): {np.round(e, 1).tolist()}"] + notes + self._measure_marker_heights())
        self._update_points_geometry()
        self._on_display_changed(render_views=False)
        self._render_views()
        self._look_from(np.array([0.55, 0.75, 0.45]), np.array([0.0, 0.0, 1.0]))
        self._status("Alignment done. " + res.summary())

    def _measure_marker_heights(self):
        """Signed distance of every aligned point to the subject's MRI scalp (+ = above it).
        The points sit on top of the marker holders, so this is the holder + cap + hair height."""
        self.marker_h, self.marker_h_label = None, {}
        try:
            d = surface_distance(self.P_head, self.head.V, self.head.F)
        except Exception as ex:
            print(f"Could not measure the marker heights: {ex}")
            return []
        self.marker_h = d
        lines = [f"Points above the MRI scalp: median {np.median(d):.1f} mm "
                 f"(10-90%: {np.quantile(d, 0.1):.1f} to {np.quantile(d, 0.9):.1f} mm)"]
        if self.points.labels is not None:
            per = [(int(l), float(np.median(d[self.points.labels == l]))) for l in self.points.unique_labels]
            self.marker_h_label = dict(per)
            items = [f"fid{l} {v:.1f}" for l, v in per]
            lines.append("Per fiducial (mm):")
            lines += ["  " + ", ".join(items[i:i + 5]) for i in range(0, len(items), 5)]
        med = float(np.clip(np.median(d), 0.0, 25.0))
        self.height_slider.double_value = round(med, 1)
        self.height_hint.text = f"Measured on this MRI: median {np.median(d):.1f} mm (slider set to it)"
        return lines

    def _marker_offsets(self):
        """Per point, how far (mm) to move it inward before fitting the atlas."""
        mode = self.height_combo.selected_index
        n = len(self.P_head)
        if mode == 1:
            h = float(self.height_slider.double_value)
            return np.full(n, h), f"Markers moved {h:.1f} mm inward (same for all)"
        if mode == 2 and self.marker_h is not None:
            if self.points.labels is not None and self.marker_h_label:
                off = np.array([self.marker_h_label[int(l)] for l in self.points.labels])
            else:
                off = np.full(n, float(np.median(self.marker_h)))
            off = np.clip(off, 0.0, 30.0)
            return off, ("Markers moved inward by their height measured on THIS MRI "
                         "(comparison with the same MRI is optimistic)")
        return None, "No marker height correction"

    def _show_plot(self):
        img = self.plots.get(self.plot_combo.selected_index)
        if img is None:
            img = placeholder(self.plot_w, self.plot_h, "run this step first")
        set_image(self.plot_widget, img)
        self.window.set_needs_layout()

    # ==========================================================================
    # 2. Atlas
    # ==========================================================================
    def _ask_atlas_file(self, then=None):
        dlg = gui.FileDialog(gui.FileDialog.OPEN, "Choose the ATLAS mesh", self.window.theme)
        dlg.add_filter(".mat .ply .stl .obj .off", "Meshes (.mat .ply .stl .obj .off)")
        dlg.add_filter("", "All files")
        last = self.atlas_file or self.settings.get("last_atlas")
        if last and os.path.isdir(os.path.dirname(last)):
            dlg.set_path(os.path.dirname(last))
        dlg.set_on_cancel(self.window.close_dialog)

        def done(path):
            self.window.close_dialog()
            if path != self.atlas_file:
                self.atlas, self.atlas_scalp = None, None
            self.atlas_file = path
            self.settings["last_atlas"] = path
            _save_settings(last_atlas=path)
            self.atlas_label.text = self._atlas_text()
            self.window.set_needs_layout()
            if then:
                then()
        dlg.set_on_done(done)
        self.window.show_dialog(dlg)

    def _on_deform(self):
        if self.P_head is None:
            self._status("Run the alignment first (choose a subject folder).")
            return
        if not self.atlas_file or not os.path.exists(self.atlas_file):
            self._ask_atlas_file(then=self._on_deform)
            return
        masks = self._masks()
        tol = float(self.tol_edit.double_value)
        max_iter = int(self.maxit_edit.int_value)
        offsets, height_txt = self._marker_offsets()
        params = dict(scale_mode=("affine", "uniform", "none")[self.scale_combo.selected_index],
                      point_offsets=offsets, affine_reg=float(self.affreg_slider.double_value),
                      sigma=float(self.sigma_slider.double_value),
                      stiffness=float(10 ** self.stiff_slider.double_value),
                      max_disp=float(self.maxd_slider.double_value), n_levels=int(self.levels_slider.int_value))
        region = float(self.region_slider.double_value)
        P_head, head = self.P_head.copy(), self.head

        def work():
            if self.atlas is None:
                self._post_status(f"Reading atlas {os.path.basename(self.atlas_file)} ...")
                self.atlas = load_mesh(self.atlas_file)
                self.atlas_scalp = extract_scalp_surface(self.atlas.V, self.atlas.F)
            atlas = self.atlas
            self._post_status("Aligning the points to the atlas ...")
            res = align_points_to_mesh(P_head, self.atlas_scalp, tol=tol, max_iter=max_iter,
                                       allow_mirror=False, progress=self._post_status, **masks)
            P_atlas = res.transform.apply(P_head)                 # head frame -> atlas frame
            V_def, warp, st = deform_atlas_to_points(atlas.V, atlas.F, P_atlas, progress=self._post_status,
                                                     **params)
            T_ah = res.transform.inverse()                        # atlas frame -> head frame
            rigid_head, def_head = T_ah.apply(atlas.V), T_ah.apply(V_def)
            self._post_status("Comparing the deformed atlas with the head mesh ...")
            cmp = compare_atlas_with_head(rigid_head, def_head, atlas.F, head.V, head.F, P_head, region)
            plot = convergence_plot(res.history, res.tol, res.refine_start, "Points -> atlas",
                                    self.plot_w, self.plot_h)
            st["height_txt"] = height_txt
            self._post(lambda: self._deform_done(res, T_ah, rigid_head, def_head, warp, st, cmp, plot))

        self._start("Aligning and deforming the atlas ...", work)

    def _deform_done(self, res, T_ah, rigid_head, def_head, warp, st, cmp, plot):
        self._done()
        self.atlas_align, self.T_atlas_to_head = res, T_ah
        self.atlas_rigid_V, self.atlas_def_V, self.warp, self.def_stats, self.cmp = \
            rigid_head, def_head, warp, st, cmp
        self.plots[1] = plot
        self.plot_combo.selected_index = 1
        self._show_plot()

        def line(tag, s):
            return (f"{tag}: mean {s['mean_abs']:.2f} | RMS {s['rms']:.2f} | 95% {s['p95']:.2f} | "
                    f"max {s['max']:.1f} | signed {s['mean_signed']:+.2f} mm")
        txt = [f"Points -> atlas: RMSE {res.rmse:.2f} mm, {res.n_iter} iterations"
               + (" (converged)" if res.converged else " (NOT converged)"),
               f"Fit to points RMSE: rigid {st['rmse_rigid']:.2f}"
               + (f" -> scaled {st['rmse_affine']:.2f}" if "rmse_affine" in st else "")
               + f" -> deformed {st['rmse_final']:.2f} mm",
               f"95% of points within {st['p95_final']:.2f} mm, max move {st['max_vertex_disp']:.1f} mm, "
               f"flipped triangles {st['flipped_triangles']}"]
        txt.insert(0, st.get("height_txt", ""))
        if "affine_scales" in st:
            txt.append(f"{st.get('scale_mode', 'affine').capitalize()} scales: "
                       f"{np.round(st['affine_scales'], 3).tolist()}")
        txt.append(f"Atlas -> head mesh distance near the points "
                   f"({100 * cmp['near_frac']:.0f}% of atlas):")
        if "rigid_near" in cmp:
            txt += [line("  before", cmp["rigid_near"]), line("  deformed", cmp["def_near"]),
                    "  (signed + = atlas outside the MRI scalp, - = inside)"]
        self.deform_label.text = "\n".join(txt)

        self._set_mode("mesh")
        # show the deformed atlas; the original head mesh can be switched back on
        self.cb_atlas.checked = True
        self.cb_head.checked = False
        self._on_display_changed()
        self._status("Atlas deformed. Tick 'Show head mesh' to compare with the original mesh.")

    def _on_undo_deform(self):
        if self.atlas_def_V is None:
            return
        self._remove_atlas()
        self.cb_head.checked = True
        self._on_display_changed()
        self._status("Deformation removed.")

    def _remove_atlas(self):
        self.atlas_align = self.T_atlas_to_head = None
        self.atlas_rigid_V = self.atlas_def_V = self.warp = self.def_stats = self.cmp = None
        self.plots.pop(1, None)
        self.deform_label.text = ""
        sc = self.scene_widget.scene
        for name in ("Atlas", "AtlasRigid"):
            if sc.has_geometry(name):
                sc.remove_geometry(name)

    # ==========================================================================
    # Display
    # ==========================================================================
    def _clear_scene(self):
        sc = self.scene_widget.scene
        for name in MESH_VIEW_GEOMS + SCAN_VIEW_GEOMS:
            if sc.has_geometry(name):
                sc.remove_geometry(name)
        for l in self.label_objs:
            self.scene_widget.remove_3d_label(l)
        self.label_objs = []

    def _points_o3d(self):
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(self.P_head))
        pcd.paint_uniform_color(RECON_COLOR)
        return pcd

    @staticmethod
    def _rings(X, radius=3.0, color=SCAN_COLOR, n=32):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        c, s_ = np.cos(a) * radius, np.sin(a) * radius
        z = np.zeros(n)
        circles = [np.column_stack(v) for v in ((c, s_, z), (c, z, s_), (z, c, s_))]
        pts, lines = [], []
        for x in np.asarray(X, float):
            for circ in circles:
                base = len(pts)
                pts.extend(circ + x)
                lines.extend([base + i, base + (i + 1) % n] for i in range(n))
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.array(pts)),
                                  o3d.utility.Vector2iVector(np.array(lines)))
        ls.paint_uniform_color(color)
        return ls

    def _scan_o3d(self, X, radius=3.0, color=SCAN_COLOR):

        mesh = o3d.geometry.TriangleMesh()
        for x in np.asarray(X, float):
            sph = o3d.geometry.TriangleMesh.create_sphere(radius, 12)
            sph.translate(x)
            mesh += sph
        mesh.compute_vertex_normals()
        mesh.paint_uniform_color(color)
        return mesh

    def _update_points_geometry(self):
        sc = self.scene_widget.scene
        if sc.has_geometry("Points"):
            sc.remove_geometry("Points")
        sc.add_geometry("Points", self._points_o3d(), self.pcd_mat)

    def _atlas_o3d(self):
        F = self.atlas.F
        m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(self.atlas_def_V),
                                      o3d.utility.Vector3iVector(F.astype(np.int32)))
        mode = self.color_combo.selected_index
        if mode == 1:
            d = np.linalg.norm(self.atlas_def_V - self.atlas_rigid_V, axis=1)
            m.vertex_colors = o3d.utility.Vector3dVector(colormap(d / max(d.max(), 1e-6)))
        elif mode == 2 and self.cmp is not None:
            m.vertex_colors = o3d.utility.Vector3dVector(diverging_colormap(self.cmp["d_def"], self._dist_clim()))
        else:
            m.paint_uniform_color(ATLAS_COLOR)
        m.compute_vertex_normals()
        return m

    def _dist_clim(self):
        if self.cmp is None:
            return 5.0
        d = np.abs(self.cmp["d_def"][self.cmp["near_mask"]])
        return float(max(3.0, np.quantile(d, 0.95))) if len(d) else 5.0

    def _on_display_changed(self, render_views=True):
        sc = self.scene_widget.scene
        if self.view_mode == "scan" and self.scan_cmp is not None:
            self._show_scan_view(reset_camera=False)
            if render_views and self.head is not None and self.P_head is not None:
                self._render_views()
            return
        for name in SCAN_VIEW_GEOMS:
            if sc.has_geometry(name):
                sc.remove_geometry(name)
        if self.head is None:
            return
        self.head_mat.base_color = HEAD_COLOR + [float(self.head_opacity.double_value)]
        if sc.has_geometry("Head"):
            sc.remove_geometry("Head")
        sc.add_geometry("Head", self.head.to_o3d(HEAD_COLOR), self.head_mat)
        sc.show_geometry("Head", self.cb_head.checked)

        for name in ("Atlas", "AtlasRigid"):
            if sc.has_geometry(name):
                sc.remove_geometry(name)
        if self.atlas_def_V is not None:
            self.atlas_mat.base_color = [1.0, 1.0, 1.0, float(self.atlas_opacity.double_value)]
            sc.add_geometry("Atlas", self._atlas_o3d(), self.atlas_mat)
            sc.show_geometry("Atlas", self.cb_atlas.checked)
            rigid = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(self.atlas_rigid_V),
                                              o3d.utility.Vector3iVector(self.atlas.F.astype(np.int32)))
            sc.add_geometry("AtlasRigid", o3d.geometry.LineSet.create_from_triangle_mesh(rigid), self.line_mat)
            sc.show_geometry("AtlasRigid", self.cb_atlas_rigid.checked)

        if sc.has_geometry("Points"):
            sc.show_geometry("Points", self.cb_points.checked)
        if sc.has_geometry("ScanPts"):
            sc.remove_geometry("ScanPts")
        if self.scan_in_head is not None:
            sc.add_geometry("ScanPts", self._scan_o3d(self.scan_in_head), self.scan_mat)
            sc.show_geometry("ScanPts", self.cb_scan.checked)
        sc.show_axes(self.cb_axes.checked)
        self._refresh_labels()
        if render_views:
            self._render_views()

    def _refresh_labels(self):
        for l in self.label_objs:
            self.scene_widget.remove_3d_label(l)
        self.label_objs = []
        if self.P_head is None or self.points.labels is None or not self.cb_labels.checked:
            return
        for fid in self.points.unique_labels:
            c = self.P_head[self.points.labels == fid].mean(0)
            self.label_objs.append(self.scene_widget.add_3d_label(c, f"fid{int(fid)}"))

    # ==========================================================================
    # 0. 3-D scan vs reconstruction
    # ==========================================================================
    def _on_svd(self):
        if not self.folder:
            self._error("No folder", "Choose a folder first.")
            return
        try:
            sf = find_scan_folder(self.folder)
        except ScanFolderError as ex:
            self._error("Cannot align by SVD", str(ex))
            return

        def work():
            cmp = compare_scan_folder(sf)
            recon_all = None                                # all .ply points are drawn only if the
            if sf.recon_file.lower().endswith(".ply"):       # SVD itself used the .ply
                recon_all = load_points(sf.recon_file).xyz
            plot = error_bar_plot(cmp, self.err_plot_w, self.err_plot_h)
            self._post(lambda: self._scan_done(cmp, recon_all, plot))

        self._start("Aligning the reconstructed points to the 3-D scan points (SVD) ...", work)

    def _scan_done(self, cmp, recon_all, plot):
        self._done()
        self.scan_cmp = cmp
        self.scan_recon_all = None if recon_all is None else cmp.recon_to_scan(recon_all)
        set_image(self.err_plot, plot)
        self.err_plot.visible = self.save_scan_btn.visible = True
        # scan points on the head mesh too, if the points were already aligned to it
        if self.align is not None and self.subject is not None and \
                os.path.normpath(self.subject.folder) == os.path.normpath(cmp.folder.folder):
            self.scan_in_head = self.align.transform.apply(cmp.scan_to_recon(cmp.scan))

        st = cmp.stats
        worst = int(np.argmax(cmp.errors))
        txt = [f"{st['n']} fiducials matched by label   (scale {cmp.s:.4f})",
               f"Scan file: {os.path.basename(cmp.folder.scan_file)}",
               f"Reconstructed file: {os.path.basename(cmp.folder.recon_file)}",
               "Euclidean error (mm):",
               f"  RMSE {st['rmse']:.3f} | MAE {st['mae']:.3f} | Std {st['std']:.3f}",
               f"  Max {st['max']:.3f} ({label_name(cmp.labels[worst])}) | Min {st['min']:.3f}"]
        if cmp.only_recon:
            txt.append("Only in reconstruction: " + ", ".join(label_name(k) for k in cmp.only_recon))
        if cmp.only_scan:
            txt.append("Only in scan: " + ", ".join(label_name(k) for k in cmp.only_scan))
        txt += [f"Note: {w}" for w in cmp.folder.warnings]
        self.scan_label.text = "\n".join(txt)
        self._set_mode("scan")
        self._on_display_changed(render_views=False)
        bounds = self.scene_widget.scene.bounding_box
        self.scene_widget.setup_camera(60.0, bounds, bounds.get_center())
        self.window.set_needs_layout()
        self._status(f"SVD alignment done: RMSE {st['rmse']:.3f} mm, MAE {st['mae']:.3f} mm over "
                     f"{st['n']} fiducials. Blue = reconstructed, red = 3-D scan.")

    def _show_scan_view(self, reset_camera=False):
        """Reconstructed points (blue) after the SVD fit, scan points (red), error lines."""
        cmp = self.scan_cmp
        sc = self.scene_widget.scene
        for name in MESH_VIEW_GEOMS:                  # SVD view: no mesh, only the points
            if sc.has_geometry(name):
                sc.show_geometry(name, False)
        for name in SCAN_VIEW_GEOMS:
            if sc.has_geometry(name):
                sc.remove_geometry(name)
        # reconstructed points used in the SVD (after the fit): blue spheres;
        # when the SVD used the .ply, also its whole cloud
        rec = self._scan_o3d(cmp.aligned, radius=2.0, color=RECON_COLOR)
        if self.scan_recon_all is not None:
            cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(self.scan_recon_all))
            cloud.paint_uniform_color(RECON_COLOR)
            sc.add_geometry("ScanReconCloud", cloud, self.pcd_mat)
            sc.show_geometry("ScanReconCloud", self.cb_points.checked)
        sc.add_geometry("ScanRecon", rec, self.recon_sph_mat)
        sc.show_geometry("ScanRecon", self.cb_points.checked)
        sc.add_geometry("ScanPtsSVD", self._rings(cmp.scan, radius=3.0), self.scan_wire_mat)
        sc.show_geometry("ScanPtsSVD", self.cb_scan.checked)
        n = len(cmp.scan)
        ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.vstack([cmp.aligned, cmp.scan])),
                                  o3d.utility.Vector2iVector(np.column_stack([np.arange(n), np.arange(n) + n])))
        ls.paint_uniform_color(ERROR_LINE_COLOR)
        sc.add_geometry("ScanLines", ls, self.err_line_mat)
        sc.show_geometry("ScanLines", self.cb_err_lines.checked)
        sc.show_axes(self.cb_axes.checked)
        for l in self.label_objs:
            self.scene_widget.remove_3d_label(l)
        self.label_objs = []
        if self.cb_labels.checked:
            for k, q, e in zip(cmp.labels, cmp.scan, cmp.errors):
                self.label_objs.append(self.scene_widget.add_3d_label(q, f"{label_name(k)} {e:.1f}"))
        if reset_camera:
            bounds = sc.bounding_box
            self.scene_widget.setup_camera(60.0, bounds, bounds.get_center())
        self.scene_widget.force_redraw()

    def _on_save_scan(self):
        if self.scan_cmp is None:
            self._status("Choose a folder with 3DScanPoints and ReconstructedPoints first.")
            return
        out = os.path.join(self.scan_cmp.folder.folder, "ScanComparison")
        try:
            files = save_comparison(self.scan_cmp, out)
            from PIL import Image
            p = os.path.join(out, "scan_vs_reconstruction_errors.png")
            Image.fromarray(error_bar_plot(self.scan_cmp, 900, 560, dpi=150)).save(p)
            files.append(p)
        except Exception as ex:
            self._error("Saving failed", str(ex))
            return
        self._status(f"Saved {len(files)} files to {out}")

    # ==========================================================================
    # Photo / mesh views
    # ==========================================================================
    def _view_frame(self):
        """Center and radius of the part of the head that the photos show."""
        P = self.P_head
        if P is None:                             # not aligned yet: head without the neck
            V = self.head.V
            z0 = V[:, 2].min() + 0.25 * (V[:, 2].max() - V[:, 2].min())
            X = V[V[:, 2] >= z0]
        else:
            z0 = P[:, 2].min() - 0.35 * (P[:, 2].max() - P[:, 2].min())
            V = self.head.V[self.head.V[:, 2] >= z0]
            X = np.vstack([P, V]) if len(V) else P
        center = 0.5 * (X.min(0) + X.max(0))
        radius = float(np.linalg.norm(X - center, axis=1).max())
        return center, radius

    def _view_size(self, view, long_side):
        photo = self.photos.get(view)
        aspect = photo.shape[1] / photo.shape[0] if photo is not None else 4 / 3
        if aspect >= 1:
            return int(long_side), int(round(long_side / aspect))
        return int(round(long_side * aspect)), int(long_side)

    def _render_view(self, view, long_side):
        """The mesh (as currently displayed) seen from `view`; rendering scene must be prepared."""
        center, radius = self._view_frame()
        w, h = self._view_size(view, long_side)
        return self.view_renderer.render(self.app, view, center, radius, w, h)

    def _render_views(self):
        try:
            self._prepare_view_scene()
            self.renders = {}
            for view in VIEW_NAMES:
                self.renders[view] = self._render_view(view, 720)
                _, rw = self.thumbs[view]
                set_image(rw, fit_into(self.renders[view], self.thumb_w, self.thumb_h))
            self._preview_cache.clear()
            if self._preview_view:
                self._show_preview(self._preview_view)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            self._status(f"Could not render the views: {ex}")

    def _prepare_view_scene(self):
        """Put what is currently ticked under 'Display' into the snapshot scene."""
        if self.view_renderer is None:
            self.view_renderer = ViewRenderer(self.window.renderer)
        items = []
        both = self.cb_head.checked and self.atlas_def_V is not None and self.cb_atlas.checked
        if self.cb_head.checked:
            mat = rendering.MaterialRecord()
            mat.shader = "defaultLitTransparency" if both else "defaultLit"
            mat.base_color = HEAD_COLOR + [0.45 if both else 1.0]
            items.append(("Head", self.head.to_o3d(HEAD_COLOR), mat))
        if self.atlas_def_V is not None and self.cb_atlas.checked:
            mat = rendering.MaterialRecord()
            mat.shader = "defaultLit"
            items.append(("Atlas", self._atlas_o3d(), mat))
        if self.cb_points.checked and self.P_head is not None:
            mat = rendering.MaterialRecord()
            mat.shader = "defaultUnlit"
            mat.point_size = 5.0
            items.append(("Points", self._points_o3d(), mat))
        if self.cb_scan.checked and self.scan_in_head is not None:
            mat = rendering.MaterialRecord()
            mat.shader = "defaultLit"
            items.append(("ScanPts", self._scan_o3d(self.scan_in_head), mat))
        self.view_renderer.set_geometries(items)

    def _preview_image(self, view):
        w, h = self.preview_size
        key = (view, w, h)
        if key not in self._preview_cache:
            self._preview_cache[key] = side_by_side(view, self.photos.get(view), self.renders.get(view), w, h)
        return self._preview_cache[key]

    def _show_preview(self, view):
        if not hasattr(self, "preview_size"):
            return
        if self._preview_view != view or not self.preview.visible:
            self._preview_view = view
            set_image(self.preview, self._preview_image(view))
            self.preview.visible = True
            self.window.set_needs_layout()
            self.window.post_redraw()

    def _hide_preview(self):
        if self._pinned:                      # a clicked view stays open until 'Close'
            return
        if self.preview.visible:
            self.preview.visible = False
            self._preview_view = None
            self.window.post_redraw()

    def _pin(self, view):
        self._pinned = None
        self._show_preview(view)
        self._pinned = view
        self.preview_bar_label.text = f"{view}:"
        self.preview_bar.visible = True
        self.window.set_needs_layout()
        self.window.post_redraw()

    def _unpin(self):
        self._pinned = None
        self.preview_bar.visible = False
        self._hide_preview()
        self.window.set_needs_layout()

    def _turn_to(self, view):
        if view and self.head is not None:
            self._look_from(*VIEW_DIRECTIONS[view])
            self._status(f"3-D view turned to: {view}")

    def _on_thumb_mouse(self, view, event):
        if self.subject is None:
            return gui.Widget.EventCallbackResult.IGNORED
        if event.type == gui.MouseEvent.Type.MOVE:
            if not self._pinned:
                self._show_preview(view)
            return gui.Widget.EventCallbackResult.HANDLED
        if event.type == gui.MouseEvent.Type.BUTTON_DOWN:
            self._pin(view)
            return gui.Widget.EventCallbackResult.HANDLED
        return gui.Widget.EventCallbackResult.IGNORED

    def _look_from(self, direction, up):
        """Turn the interactive 3-D view so the camera looks at the head from `direction`."""
        center, radius = self._view_frame()
        sr = self.scene_rect
        aspect = sr.width / max(sr.height, 1)
        half = np.deg2rad(30.0)
        dist = radius / np.sin(min(half, np.arctan(np.tan(half) * aspect))) * 1.1
        d = np.asarray(direction, float) / np.linalg.norm(direction)
        self.scene_widget.look_at(center, center + d * dist, up)
        self.scene_widget.force_redraw()
        self.window.post_redraw()

    def _on_preview_mouse(self, event):
        self._hide_preview()
        return gui.Widget.EventCallbackResult.HANDLED

    def _on_scene_mouse(self, event):
        if self.preview.visible:
            self._hide_preview()
        return gui.Widget.EventCallbackResult.IGNORED

    # ==========================================================================
    # Save
    # ==========================================================================
    # ==========================================================================
    # Save photo / mesh view images
    # ==========================================================================
    def _view_dir(self):
        if getattr(self, "view_dir", None):
            return self.view_dir
        return os.path.join(self.subject.folder, "ViewImages") if self.subject else None

    def _ask_view_dir(self):
        dlg = gui.FileDialog(gui.FileDialog.OPEN_DIR, "Folder for the view images", self.window.theme)
        d = self._view_dir()
        if d:
            dlg.set_path(d if os.path.isdir(d) else os.path.dirname(d))
        dlg.set_on_cancel(self.window.close_dialog)

        def done(path):
            self.window.close_dialog()
            self.view_dir = path
            self.view_dir_label.text = f"Folder: {path}"
            self.window.set_needs_layout()
        dlg.set_on_done(done)
        self.window.show_dialog(dlg)

    def _save_view_images(self, views, photo, mesh, pair=None):

        import shutil
        from PIL import Image
        views = [v for v in views if v]
        if self.head is None or not views:
            self._status("Open a subject folder first.")
            return
        if pair is None:
            pair = self.cb_save_pair.checked
        long_side = int(self.view_res_combo.selected_text)
        out = self._view_dir()
        saved, missing = [], []
        try:
            os.makedirs(out, exist_ok=True)
            if mesh or pair:
                self._prepare_view_scene()
            for view in views:
                if photo:
                    if view in self.subject.image_files:
                        src = self.subject.image_files[view]
                        dst = os.path.join(out, f"{view}_photo{os.path.splitext(src)[1].lower()}")
                        shutil.copyfile(src, dst)
                        saved.append(dst)
                    else:
                        missing.append(view)
                mesh_img = self._render_view(view, long_side) if (mesh or pair) else None
                if mesh:
                    dst = os.path.join(out, f"{view}_mesh.png")
                    Image.fromarray(mesh_img).save(dst)
                    saved.append(dst)
                if pair:
                    dst = os.path.join(out, f"{view}_side_by_side.png")
                    Image.fromarray(side_by_side(view, self.photos.get(view), mesh_img, 2 * long_side,
                                                 int(long_side * 0.62))).save(dst)
                    saved.append(dst)
        except Exception as ex:
            import traceback
            traceback.print_exc()
            self._error("Saving images failed", str(ex))
            return
        print("Saved:\n  " + "\n  ".join(saved))
        names = "\n".join("  " + os.path.basename(p) for p in saved[:6]) + ("\n  ..." if len(saved) > 6 else "")
        msg = f"Saved {len(saved)} file(s) to {os.path.basename(out)}/:\n{names}" if saved else "Nothing saved."
        if missing:
            msg += f"\nNo photo for: {', '.join(missing)}"
        self.left_status.text = msg
        self._status(f"{msg} -> {out}")

    def _on_save(self):
        if self.align is None:
            self._status("Nothing to save yet.")
            return
        out = os.path.join(self.subject.folder, OUT_SUBFOLDER)
        snap = dict(align=self.align, P=self.P_head.copy(), points=self.points, head=self.head,
                    plots=dict(self.plots), photos=self.photos, renders=dict(self.renders),
                    atlas=self.atlas, atlas_file=self.atlas_file, atlas_align=self.atlas_align,
                    T_ah=self.T_atlas_to_head, def_V=self.atlas_def_V, rigid_V=self.atlas_rigid_V,
                    warp=self.warp, stats=self.def_stats, cmp=self.cmp, clim=self._dist_clim(),
                    align_text=self.align_label.text, deform_text=self.deform_label.text,
                    subject=self.subject, marker_heights=dict(self.marker_h_label))

        def work():
            saved = save_results(out, snap, progress=self._post_status)

            def fin():
                self._done()
                self._status(f"Saved {len(saved)} files to {out}")
            self._post(fin)

        self._start(f"Saving to {out} ...", work)

    def run(self):
        self.app.run()



# Saving

def _write_mesh(path, V, F, colors=None):
    m = o3d.geometry.TriangleMesh(o3d.utility.Vector3dVector(np.asarray(V, float)),
                                  o3d.utility.Vector3iVector(np.asarray(F, np.int32)))
    if colors is not None:
        m.vertex_colors = o3d.utility.Vector3dVector(colors)
    m.compute_vertex_normals()
    o3d.io.write_triangle_mesh(path, m)


def save_results(out, s, progress=None):
    from PIL import Image
    say = progress or (lambda *_: None)
    os.makedirs(out, exist_ok=True)
    saved = []

    # aligned points (head mesh frame), with colors and labels
    pc = o3d.t.geometry.PointCloud()
    pc.point.positions = o3d.core.Tensor(s["P"].astype(np.float32))
    if s["points"].colors is not None:
        pc.point.colors = o3d.core.Tensor((s["points"].colors * 255).round().astype(np.uint8))
    if s["points"].labels is not None:
        pc.point.label = o3d.core.Tensor(s["points"].labels.astype(np.int32).reshape(-1, 1))
    p = os.path.join(out, "aligned_points.ply")
    o3d.t.io.write_point_cloud(p, pc, write_ascii=True)
    saved.append(p)

    # convergence plots and photo / mesh views
    for key, name in ((0, "convergence_points_to_head.png"), (1, "convergence_points_to_atlas.png")):
        if key in s["plots"]:
            p = os.path.join(out, name)
            Image.fromarray(s["plots"][key]).save(p)
            saved.append(p)
    for view, render in s["renders"].items():
        p = os.path.join(out, f"view_{view}.png")
        Image.fromarray(side_by_side(view, s["photos"].get(view), render, 1600, 820)).save(p)
        saved.append(p)

    # report + transforms
    a = s["align"]
    report = {"subject_folder": s["subject"].folder, "head_mesh": s["subject"].mesh_file,
              "points_file": s["subject"].points_file,
              "points_to_head": {"matrix4": a.transform.matrix4().tolist(), "mirrored": a.mirrored,
                                 "rmse_mm": a.rmse, "iterations": a.n_iter, "search_iterations": a.n_coarse,
                                 "refine_iterations": a.n_refine, "threshold_mm": a.tol,
                                 "converged": a.converged, "rmse_history_mm": a.history},
              "marker_height_above_mri_scalp_mm": {f"fid{k}": v for k, v in s["marker_heights"].items()}}
    if s["def_V"] is not None:
        b = s["atlas_align"]
        report["atlas"] = s["atlas_file"]
        report["head_to_atlas"] = {"matrix4": b.transform.matrix4().tolist(), "rmse_mm": b.rmse,
                                   "iterations": b.n_iter, "converged": b.converged,
                                   "rmse_history_mm": b.history}
        report["atlas_to_head"] = {"matrix4": s["T_ah"].matrix4().tolist()}
        report["deformation"] = {k: v for k, v in s["stats"].items() if not isinstance(v, np.ndarray)}
    p = os.path.join(out, "alignment_report.json")
    with open(p, "w") as f:
        json.dump(report, f, indent=2)
    saved.append(p)
    p = os.path.join(out, "alignment_report.txt")
    with open(p, "w") as f:
        f.write(s["align_text"] + "\n\n" + s["deform_text"] + "\n")
    saved.append(p)

    # deformed atlas (head mesh frame)
    if s["def_V"] is not None:
        F = s["atlas"].F
        p = os.path.join(out, "deformed_atlas_surface.ply")
        _write_mesh(p, s["def_V"], F)
        saved.append(p)
        p = os.path.join(out, "atlas_rigid_surface.ply")
        _write_mesh(p, s["rigid_V"], F)
        saved.append(p)
        c = s["cmp"]
        p = os.path.join(out, "deformed_atlas_colored_by_distance.ply")
        _write_mesh(p, s["def_V"], F, diverging_colormap(c["d_def"], s["clim"]))
        saved.append(p)
        arr = np.column_stack([s["def_V"], c["d_def"], c["d_rigid"], c["near_mask"].astype(int)])
        p = os.path.join(out, "atlas_vs_head_per_vertex.csv")
        np.savetxt(p, arr, delimiter=",", header="x,y,z,dist_deformed_mm,dist_rigid_mm,near_points",
                   comments="", fmt="%.4f")
        saved.append(p)

        vol = s["atlas"].volume
        if vol is not None:
            say("Warping the atlas volume (tetrahedra) ...")
            X0 = vol["nodes_xyz"]
            X1_atlas = s["warp"].apply(X0, vol["tets"])
            n_inv = inverted_tets(X0, X1_atlas, vol["tets"])
            X1 = s["T_ah"].apply(X1_atlas)                         # into the head mesh frame
            try:
                p = os.path.join(out, "deformed_atlas_volume.mat")
                save_volume_mat(p, vol, X1)
            except Exception as ex:
                p = os.path.join(out, "deformed_atlas_volume.npz")
                np.savez(p, nodes=X1, elements=vol["tets"] + 1)
                print(f".mat save failed ({ex}); wrote {p} (1-based elements)")
            saved.append(p)
            print(f"Volume: {len(X0)} nodes warped, inverted tetrahedra: {n_inv}")

    print("Saved:\n  " + "\n  ".join(saved))
    return saved
