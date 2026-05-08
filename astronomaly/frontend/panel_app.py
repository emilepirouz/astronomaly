import io
import os
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime

import numpy as np
import panel as pn
import param
from bokeh.models import ColumnDataSource, PrintfTickFormatter, Whisker
from bokeh.plotting import figure
from PIL import Image

# Constants
GRID_SIZE = 5
GRID_PAGE_SIZE = GRID_SIZE * GRID_SIZE
GRID_GAP = 5  # px between grid cells (inner only)
DEFAULT_CACHE_MB = 500
MODE_SINGLE = "single"
MODE_GRID = "grid"
RANDOM_KEY = "__random__"
FONT = '"IBM Plex Mono", "Courier New", monospace'
PLOT_TEXT_COLOR = "#2A2A2A"
DEFAULT_SCATTER_COLORS = [
    "#1f77b4",
    "#ff7f0e",
    "#2ca02c",
    "#d62728",
    "#9467bd",
    "#8c564b",
    "#e377c2",
    "#7f7f7f",
]
# Viridis-like palette matching the JS frontend's color axis
VIS_PALETTE = ["#000004", "#2c115f", "#721f81", "#b73779", "#f1605d", "#feb078"]


def _style_axes(p: figure) -> None:
    """Apply IBM Plex Mono font and dark text color to axes."""
    for axis in [p.xaxis, p.yaxis]:
        axis.axis_label_text_font = FONT
        axis.axis_label_text_font_size = "12px"
        axis.axis_label_text_color = PLOT_TEXT_COLOR
        axis.axis_label_text_font_style = "normal"
        axis.major_label_text_font = FONT
        axis.major_label_text_font_size = "10px"
        axis.major_label_text_color = PLOT_TEXT_COLOR


def _make_light_curve_figure(display_data: dict, width: int, height: int) -> figure:
    """Build a Bokeh figure for light curve data."""
    is_thumb = width < 150

    plot_data_type = display_data["plot_data_type"][0]
    is_mag = plot_data_type == "mag"
    ylabel = "magnitude" if is_mag else "flux"

    p = figure(
        width=width,
        height=height,
        toolbar_location=None,
        y_axis_label=None if is_thumb else ylabel,
        x_axis_label=None if is_thumb else "mjd",
    )
    p.background_fill_color = None
    p.border_fill_color = None
    p.outline_line_color = "#cccccc"
    p.grid.grid_line_color = "#e0e0e0"
    p.grid.grid_line_alpha = 0.5

    if is_mag:
        p.y_range.flipped = True

    if is_thumb:
        p.axis.visible = False
        p.min_border = 2
    else:
        _style_axes(p)
        p.min_border_left = 70
        p.min_border_bottom = 50
        p.min_border_right = 30
        p.min_border_top = 50
        p.xaxis.formatter = PrintfTickFormatter(format="%7.1f")
        p.yaxis.formatter = PrintfTickFormatter(format="%7.2f")

    data_lists = display_data["data"]
    error_lists = display_data["errors"]
    filter_colors = display_data["filter_colors"]
    marker_size = 3 if is_thumb else 6

    for i, band_data in enumerate(data_lists):
        if not band_data:
            continue
        times = [pt[0] for pt in band_data]
        vals = [pt[1] for pt in band_data]
        color = (
            filter_colors[i]
            if filter_colors[i]
            else DEFAULT_SCATTER_COLORS[i % len(DEFAULT_SCATTER_COLORS)]
        )

        p.scatter(times, vals, size=marker_size, color=color, alpha=0.8)

        if i < len(error_lists) and error_lists[i]:
            err_data = error_lists[i]
            source = ColumnDataSource(
                data=dict(
                    base=[e[0] for e in err_data],
                    lower=[e[1] for e in err_data],
                    upper=[e[2] for e in err_data],
                )
            )
            whisker = Whisker(
                source=source,
                base="base",
                lower="lower",
                upper="upper",
                line_color=color,
                line_alpha=0.5,
                upper_head=None,
                lower_head=None,
            )
            p.add_layout(whisker)

    return p


def _make_raw_features_figure(display_data: dict, width: int, height: int) -> figure:
    """Build a Bokeh figure for raw features scatter."""
    is_thumb = width < 150

    categories = display_data["categories"]
    data_points = display_data["data"]
    x_vals = [pt[0] for pt in data_points]
    y_vals = [pt[1] for pt in data_points]

    p = figure(
        width=width,
        height=height,
        toolbar_location=None,
        x_axis_label=None if is_thumb else "features",
        y_axis_label=None,
    )
    p.background_fill_color = None
    p.border_fill_color = None
    p.outline_line_color = "#cccccc"
    p.grid.grid_line_color = "#e0e0e0"
    p.grid.grid_line_alpha = 0.5

    marker_size = 3 if is_thumb else 6
    p.scatter(x_vals, y_vals, size=marker_size, color="#1f77b4", alpha=0.8)

    if is_thumb:
        p.axis.visible = False
        p.min_border = 2
    else:
        # Show at most ~10 evenly spaced category labels to avoid overlap
        n = len(categories)
        step = max(1, n // 10)
        shown_ticks = list(range(0, n, step))
        p.xaxis.ticker = shown_ticks
        p.xaxis.major_label_overrides = {i: str(categories[i]) for i in shown_ticks}
        p.xaxis.major_label_orientation = 0.7
        _style_axes(p)
        p.min_border_left = 70
        p.min_border_bottom = 60
        p.min_border_right = 30
        p.min_border_top = 40
        p.yaxis.formatter = PrintfTickFormatter(format="%7.2f")

    return p


# Plot Container
def make_display_pane(display_data, data_type, width=500, height=500):
    """
    Returns the appropriate Panel pane
    """
    if data_type == "image":
        return pn.pane.PNG(display_data, width=width, height=height, margin=0)

    elif data_type == "light_curve":
        fig = _make_light_curve_figure(display_data, width, height)
        return pn.pane.Bokeh(fig, margin=0)

    elif data_type == "raw_features":
        fig = _make_raw_features_figure(display_data, width, height)
        return pn.pane.Bokeh(fig, margin=0)

    else:
        return pn.pane.Str(f"Unknown data type: {data_type}", margin=0)


# Astronomaly app
class AstronomalyApp(param.Parameterized):
    """
    Main panel application for Astronomaly
    Rendered in Jupyter notebook via .view()
    """

    # Reactive states triggered on changes
    current_index = param.Integer(default=0, bounds=(0, None))
    view_mode = param.ObjectSelector(
        default=MODE_SINGLE, objects=[MODE_SINGLE, MODE_GRID]
    )

    BOX_GAP = 4
    BOX_STYLE = {
        "border": "1px solid #2A2A2A",
        "padding": "8px 10px",
    }

    def __init__(
        self,
        controller,
        image_size=500,
        app_width=1300,
        cache_mb=DEFAULT_CACHE_MB,
        debug_timing=False,
        **params,
    ):
        super().__init__(**params)
        self.controller = controller
        self.image_size = image_size
        self.app_width = app_width
        self._right_panel_width = app_width - image_size - self.BOX_GAP - 85
        self.max_id = controller.get_max_id()
        self.data_type = controller.get_data_type()
        self.param["current_index"].bounds = (0, self.max_id - 1)
        self._image_cache = OrderedDict()
        self._cache_bytes = 0
        self._cache_max_bytes = cache_mb * 1024 * 1024
        self._thumb_cache: OrderedDict = OrderedDict()
        self._thumb_cache_bytes = 0
        self._thumb_cache_max_bytes = 50 * 1024 * 1024
        self._cache_lock = threading.RLock()
        self._prefetch_inflight: set[int] = set()
        self._prefetch_executor = ThreadPoolExecutor(
            max_workers=4, thread_name_prefix="tg7-prefetch"
        )
        self._debug_timing = debug_timing
        self._timing_buf: list[str] = []
        # Grid state
        self._grid_page = None
        self._grid_rows = []
        self._grid_cells = {}
        self._selected_local = None
        self._grid_info_id = None
        # Log state
        self._log_entries: list[str] = []
        self._log_html = pn.pane.HTML(
            "",
            width=self.app_width,
            margin=0,
            styles={
                "font-family": FONT,
                "font-size": "13px",
                "color": "#2A2A2A",
                "text-transform": "lowercase",
                "line-height": "1.5",
                "border": "1px solid #2A2A2A",
                "padding": "8px 10px",
                "max-height": "260px",
                "overflow-y": "auto",
            },
        )
        self._build_widgets()
        # Initial sort by raw anomaly score
        self.controller.sort_ml_scores("score")
        # Log pipeline summary
        self._log_pipeline_loaded()

    BTN_STYLE = [
        ".bk-btn { height: 36px; padding: 0 12px; font-size: 14px;"
        f" font-family: {FONT}; text-transform: lowercase;"
        " background-color: #787878 !important; color: white !important;"
        " border: 1px solid #2A2A2A !important; border-radius: 0 !important; }"
    ]
    LABEL_BTN_STYLE = [
        ".bk-btn { height: 36px; width: 36px; padding: 0; font-size: 14px;"
        f" font-family: {FONT};"
        " color: white !important; border: 1px solid #2A2A2A !important; border-radius: 0 !important; }"
        ".bk-btn-default { background-color: #787878 !important; }"
        ".bk-btn-danger { background-color: #2A2A2A !important; }"
    ]
    INPUT_STYLE = [
        ".bk-input { height: 36px; font-size: 14px;"
        f" font-family: {FONT};"
        " border: 1px solid #2A2A2A; border-radius: 0; }"
    ]
    INFO_STYLE = {
        "font-size": "14px",
        "line-height": "1.6",
        "font-family": FONT,
        "text-transform": "lowercase",
        "color": "#2A2A2A",
    }

    # Widget construction
    def _build_widgets(self):
        """Contruct all persistent Panel widgets"""

        # Navigation buttons
        self._btn_prev = pn.widgets.Button(
            name="<",
            width=60,
            margin=0,
            stylesheets=self.BTN_STYLE,
        )
        self._btn_next = pn.widgets.Button(
            name=">",
            width=60,
            margin=0,
            stylesheets=self.BTN_STYLE,
        )
        self._btn_prev.on_click(self._on_prev)
        self._btn_next.on_click(self._on_next)

        # Search field — accepts index number or object ID
        self._search_input = pn.widgets.TextInput(
            name="",
            placeholder="search",
            width=160,
            margin=0,
            stylesheets=self.INPUT_STYLE,
        )
        self._search_input.param.watch(self._on_search, "value")

        # View mode toggle
        self._btn_toggle = pn.widgets.Button(
            name="Grid",
            width=80,
            margin=0,
            stylesheets=self.BTN_STYLE,
        )
        self._btn_toggle.on_click(self._on_toggle)

        # Unlabelled-first toggle
        self._unlabelled_first = False
        self._btn_unlabelled = pn.widgets.Button(
            name="show all",
            width=180,
            margin=0,
            stylesheets=self.BTN_STYLE,
        )
        self._btn_unlabelled.on_click(self._on_unlabelled_toggle)

        # Label buttons (0–5)
        self._label_btns = []
        for i in range(5):
            btn = pn.widgets.Button(
                name=str(i),
                width=36,
                height=36,
                margin=0,
                button_type="default",
                stylesheets=self.LABEL_BTN_STYLE,
            )
            btn.on_click(self._make_label_cb(i))
            self._label_btns.append(btn)

        self._label_col = pn.Column(
            *self._label_btns,
            align="start",
            margin=0,
            styles={"gap": "4px"},
        )

        # --- Right panel widgets ---

        # Sort state — track by column key, not index
        self._sort_col = "score"

        # Metadata display
        _info_box_css = {
            **self.BOX_STYLE,
            "font-family": FONT,
            "font-size": "14px",
            "color": "#2A2A2A",
            "text-transform": "lowercase",
        }
        self._metadata_html = pn.pane.HTML(
            "",
            margin=0,
            styles=_info_box_css,
        )

        # Features display
        self._features_html = pn.pane.HTML(
            "",
            margin=0,
            styles=_info_box_css,
        )

    # ------------------------------------------------------------------ #
    #  Log panel                                                           #
    # ------------------------------------------------------------------ #

    _LOG_COLORS = {
        "info": "#2A2A2A",
        "success": "#2a7e2a",
        "warning": "#b8860b",
        "error": "#cc0000",
    }

    def _log(self, msg: str, level: str = "info") -> None:
        """Append a timestamped message to the log panel."""
        ts = datetime.now().strftime("%H:%M:%S")
        color = self._LOG_COLORS.get(level, "#2A2A2A")
        entry = (
            f'<div style="color:{color};">'
            f'<span style="opacity:0.5;">{ts}</span> {msg}</div>'
        )
        self._log_entries.append(entry)
        self._log_html.object = (
            "\n".join(self._log_entries) + "<script>{"
            "let e=document.currentScript.parentElement;"
            "e.scrollTop=e.scrollHeight;"
            "}</script>"
        )

    @contextmanager
    def _time(self, label: str):
        """Append `label=Xms` to the timing buffer when debug_timing is on.

        No-op (just yields) when debug_timing is off, so leaving these blocks
        in production code costs effectively nothing.
        """
        if not self._debug_timing:
            yield
            return
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt_ms = (time.perf_counter() - t0) * 1000
            self._timing_buf.append(f"{label}={dt_ms:.1f}ms")

    _TIMING_FILE = os.path.expanduser("~/workspace/tg7_timings.log")

    def _flush_timings(self, op: str) -> None:
        """Append accumulated timings to a file. No log-panel update here.

        Writing to self._log triggers a Bokeh model attachment that conflicts
        with other documents in the same JupyterLab page (e.g. Panel Preview),
        raising "Models must be owned by only a single document". The file is
        the safe surface; tail it via `tail -F ~/workspace/tg7_timings.log`
        from a terminal if you want live output.
        """
        if not self._debug_timing or not self._timing_buf:
            return
        line = f"[timing] {op}: " + " ".join(self._timing_buf)
        try:
            with open(self._TIMING_FILE, "a") as fh:
                fh.write(
                    f"{datetime.now().isoformat(timespec='milliseconds')} {line}\n"
                )
        except OSError:
            pass
        self._timing_buf = []

    def _label_count(self) -> int:
        """Return the number of objects with a human label applied."""
        scores = self.controller.anomaly_scores
        if "human_label" not in scores.columns:
            return 0
        return int((scores["human_label"] != -1).sum())

    def _log_pipeline_loaded(self) -> None:
        """Log a summary of the loaded pipeline."""
        n = self.max_id
        dtype = self.data_type
        cols = list(self.controller.get_active_learning_columns())
        col_names = ", ".join(self.SORT_DISPLAY_NAMES.get(c, c) for c in cols)
        self._log(
            f"pipeline loaded — {n} objects, data type: {dtype}, "
            f"score columns: {col_names}"
        )

    def log_panel(self):
        """Return the log panel widget for display in a notebook cell."""
        return self._log_html

    # Label helpers
    def _make_label_cb(self, label_value):
        """Return a click callback that applies the given label to the current object."""

        def cb(_event):
            if self._debug_timing:
                self._timing_buf = []
            with self._time("label_total"):
                obj_id = self._get_object_id(self.current_index)
                with self._time("set_label"):
                    self.controller.set_human_label(obj_id, label_value)
                with self._time("highlight"):
                    self._update_label_highlight()
                count = self._label_count()
                self._log(
                    f"label {label_value} → {obj_id} ({count}/{self.max_id} labelled)"
                )
            self._flush_timings(f"label({label_value})")

        return cb

    def _get_current_label(self):
        """Return the human label for the current object, or -1 if unlabelled."""
        scores = self.controller.anomaly_scores
        if "human_label" not in scores.columns:
            return -1
        obj_id = self._get_object_id(self.current_index)
        if obj_id in scores.index:
            return int(scores.loc[obj_id, "human_label"])
        return -1

    def _update_label_highlight(self):
        """Highlight the button matching the current object's label, or clear all."""
        label = self._get_current_label()
        for i, btn in enumerate(self._label_btns):
            btn.button_type = "danger" if i == label else "default"

    # Sort helpers
    SORT_DISPLAY_NAMES = {
        "score": "raw anomaly score",
        "trained_score": "active learning score",
        "predicted_user_score": "predicted user score",
        "acquisition": "acquisition",
        "human_label": "human applied labels",
    }

    def _get_sort_options(self):
        """Return only currently available sort options as {display_name: column_key}"""
        cols = self.controller.get_active_learning_columns()
        options = {}
        for col_key in cols:
            label = self.SORT_DISPLAY_NAMES.get(col_key, col_key)
            options[label] = col_key
        options["random"] = RANDOM_KEY
        return options

    def _reset_to_start(self):
        """Reset to index 0 and force a view rebuild."""
        if self.current_index == 0:
            self._update_view()
        else:
            self.current_index = 0

    def _apply_sort(self, col):
        """Sort by the given column key, update state, clear cache, and reset."""
        self._sort_col = col
        self._image_cache.clear()
        self._thumb_cache.clear()
        self._cache_bytes = 0
        self._thumb_cache_bytes = 0
        self._cache_bytes = 0
        self._grid_page = None
        if col == RANDOM_KEY:
            self.controller.randomise_ml_scores(self._unlabelled_first)
        else:
            self.controller.sort_ml_scores(col, self._unlabelled_first)
        self._reset_to_start()

    def _on_sort_change(self, event):
        """Handle sort dropdown selection change."""
        col = event.new
        display_name = (
            "random" if col == RANDOM_KEY else self.SORT_DISPLAY_NAMES.get(col, col)
        )
        self._log(f"sorted by {display_name}")
        self._apply_sort(col)

    def _on_unlabelled_toggle(self, event):
        """Toggle unlabelled-first sorting."""
        self._unlabelled_first = not self._unlabelled_first
        self._btn_unlabelled.name = (
            "unlabelled first" if self._unlabelled_first else "show all"
        )
        self._apply_sort(self._sort_col)

    def _on_retrain(self, event):
        """Run active learning and update sort."""
        n_labels = self._label_count()
        # Capture pre-retrain top-10 scores for comparison
        scores_before = self.controller.anomaly_scores["score"].values.copy()
        top10_before = np.sort(scores_before)[-10:]

        self._log("retraining active learning...", level="info")
        t0 = time.time()
        result = self.controller.run_active_learning()
        elapsed = time.time() - t0

        if result.get("status") == "success":
            sort_col = result.get("column_to_sort_by", "score")

            # Post-retrain stats
            new_col = (
                sort_col
                if sort_col in self.controller.anomaly_scores.columns
                else "score"
            )
            scores_after = self.controller.anomaly_scores[new_col].values
            top10_after = np.sort(scores_after)[-10:]
            self._log(
                f"retrain complete — {n_labels} labels used, "
                f"{elapsed:.1f}s, sorted by {self.SORT_DISPLAY_NAMES.get(sort_col, sort_col)}, "
                f"top-10 mean: {top10_before.mean():.3f} → {top10_after.mean():.3f}",
                level="success",
            )
            self._apply_sort(sort_col)
        else:
            self._log(
                "retrain failed — no labels have been applied",
                level="error",
            )

    def _on_delete_labels(self, event):
        """Delete all labels immediately."""
        count = self._label_count()
        self.controller.delete_labels()
        self._sort_col = "score"
        self._apply_sort("score")
        if count > 0:
            self._log(
                f"deleted {count} labels, reset to raw anomaly score", level="warning"
            )
        else:
            self._log("delete labels — no labels to remove", level="info")

    # Right panel content builders
    _CHAR_PX = 7.8  # approximate width of one character at 14px monospace

    def _format_kv_html(self, data_dict, title, columns=1):
        """Format a dict as a boxed HTML key-value block.

        Parameters
        ----------
        columns : int
            Number of key-value columns to display side by side.
        """
        if not data_dict:
            return ""
        items = list(data_dict.items())
        if columns <= 1:
            max_key = max(len(str(k)) for k in data_dict.keys())
            key_w = int(max_key * self._CHAR_PX) + 12
            rows = "".join(
                f'<tr><td style="padding:1px 6px 1px 0; opacity:0.6;">{k}</td>'
                f'<td style="padding:1px 0; overflow-wrap:break-word; word-break:break-all;">{v}</td></tr>'
                for k, v in items
            )
            return (
                f'<div style="line-height:1.6;">'
                f'<div style="margin-bottom:6px; font-weight:bold;">{title}</div>'
                f'<table style="font-size:inherit; font-family:inherit; width:100%; table-layout:fixed;">'
                f'<col style="width:{key_w}px;"><col>'
                f"{rows}</table></div>"
            )
        else:
            rows = ""
            for i in range(0, len(items), columns):
                cells = ""
                for j in range(columns):
                    if i + j < len(items):
                        k, v = items[i + j]
                        cells += (
                            f'<td style="padding:1px 6px 1px 0; opacity:0.6;">{k}</td>'
                            f'<td style="padding:1px 12px 1px 0;">{v}</td>'
                        )
                    else:
                        cells += "<td></td><td></td>"
                rows += f"<tr>{cells}</tr>"
            return (
                f'<div style="line-height:1.6;">'
                f'<div style="margin-bottom:6px; font-weight:bold;">{title}</div>'
                f'<table style="font-size:inherit; font-family:inherit; width:100%;">'
                f"{rows}</table></div>"
            )

    def _choose_feature_columns(self, features: dict, available_width: int) -> int:
        """Fit as many kv-columns as possible into available_width.

        Estimates the pixel width of a single column from the longest
        key and value strings, using ~7.8px per character at 13px
        monospace plus padding.
        """
        if not features:
            return 1
        char_px = 7.8  # approximate width of one character at 13px monospace
        pad_px = 24  # padding between key, value, and next column
        max_key = max(len(str(k)) for k in features.keys())
        max_val = max(len(str(v)) for v in features.values())
        col_width = (max_key + max_val) * char_px + pad_px
        n_cols = max(1, int(available_width / col_width))
        return n_cols

    def _update_right_panel(self):
        """Update metadata and features for the current object."""
        obj_id = self._get_object_id(self.current_index)
        with self._time("get_metadata"):
            metadata = self.controller.get_metadata(obj_id)
        with self._time("get_features"):
            features = self.controller.get_features(obj_id)
        with self._time("format_html"):
            self._metadata_html.object = self._format_kv_html(metadata, "metadata")
            feat_cols = self._choose_feature_columns(features, self._right_panel_width)
            self._features_html.object = self._format_kv_html(
                features, "features", columns=feat_cols
            )

    def _build_right_panel(self):
        """Build the right-side column with info panels."""
        self._update_right_panel()
        return pn.Column(
            self._metadata_html,
            self._features_html,
            width=self._right_panel_width,
            margin=(0, 0, 0, self.BOX_GAP),
            styles={"gap": f"{self.BOX_GAP}px"},
        )

    def _build_controls_row(self):
        """Build the sort/retrain/delete controls row."""

        def _fixed_btn(name, width):
            ss = [
                self.BTN_STYLE[0] + f" .bk-btn {{ max-width: {width}px !important;"
                "  overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }}"
            ]
            return pn.widgets.Button(
                name=name,
                width=width,
                margin=0,
                stylesheets=ss,
            )

        sort_options = self._get_sort_options()
        available_values = list(sort_options.values())
        sort_value = self._sort_col if self._sort_col in available_values else "score"
        sort_select = pn.widgets.Select(
            name="",
            options=sort_options,
            value=sort_value,
            width=210,
            height=36,
            margin=0,
            stylesheets=[self.INPUT_STYLE[0] + " label { display: none !important; }"],
        )
        sort_select.param.watch(self._on_sort_change, "value")
        btn_retrain = _fixed_btn("retrain", 100)
        btn_delete = _fixed_btn("delete labels", 140)
        btn_retrain.on_click(self._on_retrain)
        btn_delete.on_click(self._on_delete_labels)
        return pn.Row(
            sort_select,
            btn_retrain,
            btn_delete,
            margin=0,
            styles={"gap": "4px"},
        )

    # Navigation callbacks
    def _on_prev(self, event):
        """Move to previous object, wrapping to end"""
        if self.current_index > 0:
            self.current_index -= 1
        else:
            self.current_index = self.max_id - 1

    def _on_next(self, event):
        """Move to next object, wrapping to start"""
        if self.current_index < self.max_id - 1:
            self.current_index += 1
        else:
            self.current_index = 0

    def _on_search(self, event):
        """Jump to index (1-based) if numeric, or search by object ID"""
        query = event.new.strip() if event.new else ""
        if not query:
            return
        # Try as 1-based index first
        try:
            val = int(query)
            if 1 <= val <= self.max_id:
                self.current_index = val - 1
                self._search_input.value = ""
                return
        except ValueError:
            pass
        # Try as object ID
        idx = self.controller.get_index_from_original_id(query)
        if idx >= 0:
            self.current_index = idx
            self._search_input.value = ""

    # View toggle callback
    def _on_toggle(self, event):
        """Toggle between single and grid view"""
        if self.view_mode == MODE_SINGLE:
            self.view_mode = MODE_GRID
            self._btn_toggle.name = "Single"
        else:
            self.view_mode = MODE_SINGLE
            self._btn_toggle.name = "Grid"

    # Calculating grid start position
    def _current_page(self):
        return self.current_index // GRID_PAGE_SIZE

    def _page_start(self):
        return self._current_page() * GRID_PAGE_SIZE

    # Display helpers
    def _get_object_id(self, index):
        """Return the object ID string"""
        return str(self.controller.get_original_id_from_index(index))

    def _get_display_data(self, index):
        """Return display data for object, using LRU cache with byte budget.

        Foreground fetches block on a cache miss. Background prefetch threads
        share the same cache via _cache_lock; the disk read itself happens
        outside the lock so other threads can make progress.
        """
        with self._cache_lock:
            if index in self._image_cache:
                with self._time("cache_hit"):
                    self._image_cache.move_to_end(index)
                    return self._image_cache[index]
        with self._time("cache_miss_fetch"):
            obj_id = self._get_object_id(index)
            data = self.controller.get_display_data(obj_id)
            with self._cache_lock:
                self._image_cache[index] = data
                self._image_cache.move_to_end(index)
                self._cache_bytes += sys.getsizeof(data)
                while (
                    self._cache_bytes > self._cache_max_bytes
                    and len(self._image_cache) > 1
                ):
                    _, evicted = self._image_cache.popitem(last=False)
                    self._cache_bytes -= sys.getsizeof(evicted)
                return self._image_cache[index]

    def _get_thumbnail_data(self, index: int, thumb_size: int):
        """Return resized PNG bytes for grid-cell display.

        For image data, decodes the full PNG, resizes to thumb_size with
        Lanczos resampling, and re-encodes. The result is cached in a
        separate LRU keyed by (index, thumb_size). Avoids shipping
        full-resolution images down the wire when the grid only renders
        96x96 thumbnails — and avoids the equivalent upload that Bokeh's
        bidirectional state sync would otherwise produce.

        For non-image data types (light_curve, raw_features) the data is
        already small structured payloads, so we pass through.
        """
        if self.data_type != "image":
            return self._get_display_data(index)

        cache_key = (index, thumb_size)
        with self._cache_lock:
            if cache_key in self._thumb_cache:
                with self._time("thumb_hit"):
                    self._thumb_cache.move_to_end(cache_key)
                    return self._thumb_cache[cache_key]
        with self._time("thumb_build"):
            full_data = self._get_display_data(index)
            raw = (
                full_data.getvalue()
                if hasattr(full_data, "getvalue")
                else bytes(full_data)
            )
            img = Image.open(io.BytesIO(raw))
            img.thumbnail((thumb_size, thumb_size), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            thumb_bytes = buf.getvalue()
            with self._cache_lock:
                self._thumb_cache[cache_key] = thumb_bytes
                self._thumb_cache.move_to_end(cache_key)
                self._thumb_cache_bytes += sys.getsizeof(thumb_bytes)
                while (
                    self._thumb_cache_bytes > self._thumb_cache_max_bytes
                    and len(self._thumb_cache) > 1
                ):
                    _, evicted = self._thumb_cache.popitem(last=False)
                    self._thumb_cache_bytes -= sys.getsizeof(evicted)
                return thumb_bytes

    def _get_display_pane(self, index, width=None, height=None):
        """Return the display pane for object"""
        w = width or self.image_size
        h = height or self.image_size
        data = self._get_display_data(index)
        return make_display_pane(data, self.data_type, width=w, height=h)

    def _make_cell(self, obj_pos, thumb, is_selected):
        """Build a single grid cell with an invisible button overlaid."""
        data = self._get_thumbnail_data(obj_pos, thumb)
        img_styles = (
            {"outline": "3px solid #CC0000", "outline-offset": "-3px"}
            if is_selected
            else {}
        )
        img = make_display_pane(data, self.data_type, width=thumb, height=thumb)
        if img_styles:
            img.styles = img_styles

        def make_click_cb(pos):
            def cb(_event):
                if pos == self.current_index:
                    self.view_mode = MODE_SINGLE
                    self._btn_toggle.name = "Grid"
                else:
                    self.current_index = pos

            return cb

        btn = pn.widgets.Button(
            name="",
            width=thumb,
            height=thumb,
            margin=0,
            stylesheets=[
                ".bk-btn { opacity: 0; cursor: pointer; width: 100%;"
                " height: 100%; }"
                " :host { position: absolute; top: 0; left: 0;"
                " z-index: 10; }"
            ],
        )
        btn.on_click(make_click_cb(obj_pos))

        cell = pn.Column(
            img,
            btn,
            margin=0,
            width=thumb,
            height=thumb,
            styles={"position": "relative"},
        )
        return cell

    # View builders
    def _build_single_view(self):
        """Build the single object view — boxed layout."""
        image_pane = self._get_display_pane(self.current_index)
        info_id = pn.pane.HTML(
            f"{self._get_object_id(self.current_index)}"
            f" | {self.current_index + 1} / {self.max_id}",
            margin=(4, 0, 0, 0),
            styles=self.INFO_STYLE,
        )
        # Image box: image + object ID
        image_box = pn.Column(
            image_pane,
            info_id,
            margin=0,
            styles=self.BOX_STYLE,
        )
        # Controls box: nav + sort + unlabelled
        nav_row = pn.Row(
            self._btn_prev,
            self._search_input,
            self._btn_next,
            self._btn_toggle,
            margin=0,
            styles={"gap": "4px"},
        )
        controls_row = self._build_controls_row()
        controls_box = pn.Column(
            nav_row,
            controls_row,
            self._btn_unlabelled,
            margin=0,
            styles={**self.BOX_STYLE, "gap": "4px"},
        )
        # Left column: image box + controls box stacked
        left_col = pn.Column(
            image_box,
            controls_box,
            margin=0,
            styles={"gap": f"{self.BOX_GAP}px"},
        )
        # Label box
        label_box = pn.Column(
            self._label_col,
            margin=0,
            styles=self.BOX_STYLE,
        )
        self._update_label_highlight()
        return pn.Row(
            left_col,
            label_box,
            margin=0,
            styles={"gap": f"{self.BOX_GAP}px"},
        )

    def _build_grid_view(self):
        """
        Full grid build. Stores row/cell references for partial updates.
        Each cell contains its own invisible click button (position: absolute
        inside the cell's position: relative container).
        """
        total_gap = GRID_GAP * (GRID_SIZE - 1)
        thumb = (self.image_size - total_gap) // GRID_SIZE
        start = self._page_start()
        self._grid_page = self._current_page()
        self._grid_rows = []
        self._grid_cells = {}
        self._selected_local = self.current_index - start

        rows = []
        for row in range(GRID_SIZE):
            cells = []
            for col in range(GRID_SIZE):
                obj_pos = start + row * GRID_SIZE + col
                local_i = row * GRID_SIZE + col

                if obj_pos >= self.max_id:
                    cells.append(pn.pane.Str("", width=thumb, height=thumb))
                    continue

                is_selected = obj_pos == self.current_index
                cell = self._make_cell(obj_pos, thumb, is_selected)
                self._grid_cells[local_i] = (cell, obj_pos)
                cells.append(cell)

            row_widget = pn.Row(
                *cells,
                margin=0,
                styles={"gap": f"{GRID_GAP}px"},
            )
            self._grid_rows.append(row_widget)
            rows.append(row_widget)

        grid = pn.Column(
            *rows,
            margin=0,
            width=self.image_size,
            height=self.image_size,
            styles={"gap": f"{GRID_GAP}px"},
        )

        self._grid_info_id = pn.pane.HTML(
            f"{self._get_object_id(self.current_index)}"
            f" | {self.current_index + 1} / {self.max_id}",
            margin=(4, 0, 0, 0),
            styles=self.INFO_STYLE,
        )
        # Grid box: grid + object ID
        grid_box = pn.Column(
            grid,
            self._grid_info_id,
            margin=0,
            styles=self.BOX_STYLE,
        )
        # Controls box: nav + sort + unlabelled
        nav_row = pn.Row(
            self._btn_prev,
            self._search_input,
            self._btn_next,
            self._btn_toggle,
            margin=0,
            styles={"gap": "4px"},
        )
        controls_row = self._build_controls_row()
        controls_box = pn.Column(
            nav_row,
            controls_row,
            self._btn_unlabelled,
            margin=0,
            styles={**self.BOX_STYLE, "gap": "4px"},
        )
        # Left column: grid box + controls box stacked
        left_col = pn.Column(
            grid_box,
            controls_box,
            margin=0,
            styles={"gap": f"{self.BOX_GAP}px"},
        )
        # Label box
        label_box = pn.Column(
            self._label_col,
            margin=0,
            styles=self.BOX_STYLE,
        )
        self._update_label_highlight()
        return pn.Row(
            left_col,
            label_box,
            margin=0,
            styles={"gap": f"{self.BOX_GAP}px"},
        )

    def _grid_nav(self):
        """
        Partial update: replace only the two changed cells in their rows.
        Falls back to full rebuild on page turn.
        """
        if self._grid_page != self._current_page():
            self._display.objects = [self._build_grid_view()]
            return

        total_gap = GRID_GAP * (GRID_SIZE - 1)
        thumb = (self.image_size - total_gap) // GRID_SIZE
        start = self._page_start()
        new_local = self.current_index - start
        old_local = self._selected_local

        # Rebuild old cell without selection
        if old_local is not None and old_local in self._grid_cells:
            old_obj_pos = self._grid_cells[old_local][1]
            if old_obj_pos < self.max_id:
                new_old_cell = self._make_cell(old_obj_pos, thumb, False)
                old_row, old_col = divmod(old_local, GRID_SIZE)
                row_widget = self._grid_rows[old_row]
                objs = list(row_widget.objects)
                objs[old_col] = new_old_cell
                row_widget.objects = objs
                self._grid_cells[old_local] = (new_old_cell, old_obj_pos)

        # Rebuild new cell with selection
        if 0 <= new_local < GRID_PAGE_SIZE:
            new_obj_pos = start + new_local
            if new_obj_pos < self.max_id:
                new_cell = self._make_cell(new_obj_pos, thumb, True)
                new_row, new_col = divmod(new_local, GRID_SIZE)
                row_widget = self._grid_rows[new_row]
                objs = list(row_widget.objects)
                objs[new_col] = new_cell
                row_widget.objects = objs
                self._grid_cells[new_local] = (new_cell, new_obj_pos)

        self._selected_local = new_local

        # Update info bar
        if self._grid_info_id is not None:
            self._grid_info_id.object = (
                f"{self._get_object_id(self.current_index)}"
                f" | {self.current_index + 1} / {self.max_id}"
            )

        self._update_label_highlight()

    # Prefetching
    PREFETCH_SINGLE_RADIUS = 2
    PREFETCH_INFLIGHT_CAP = 100

    def _grid_thumb_size(self) -> int:
        """Return the per-cell pixel size used in the grid view."""
        total_gap = GRID_GAP * (GRID_SIZE - 1)
        return (self.image_size - total_gap) // GRID_SIZE

    def _prefetch(self):
        """Submit a small set of nearby fetches to background threads.

        Returns immediately; foreground click handlers never wait on the
        submitted futures. Items land in the LRU cache when each worker is
        done; the next click that needs them sees a cache hit.

        Single mode prefetches a few neighbours of the current index AND
        the current grid page (so a toggle to grid hits a fully warm
        thumbnail cache). Grid mode prefetches the previous and next full
        grid pages.
        """
        if self.view_mode == MODE_SINGLE:
            targets = [
                (self.current_index + d) % self.max_id
                for d in range(
                    -self.PREFETCH_SINGLE_RADIUS, self.PREFETCH_SINGLE_RADIUS + 1
                )
                if d != 0
            ]
            page_start = self._page_start()
            page_end = min(page_start + GRID_PAGE_SIZE, self.max_id)
            targets.extend(range(page_start, page_end))
        else:
            last_page = (self.max_id - 1) // GRID_PAGE_SIZE
            page = self._current_page()
            targets = []
            for adj_page in (page - 1, page + 1):
                adj_page = adj_page % (last_page + 1)
                start = adj_page * GRID_PAGE_SIZE
                end = min(start + GRID_PAGE_SIZE, self.max_id)
                targets.extend(range(start, end))
        with self._cache_lock:
            if len(self._prefetch_inflight) >= self.PREFETCH_INFLIGHT_CAP:
                return
            for idx in targets:
                if idx in self._prefetch_inflight:
                    continue
                self._prefetch_inflight.add(idx)
                self._prefetch_executor.submit(self._prefetch_one, idx)

    def _prefetch_one(self, idx: int) -> None:
        """Worker run on a prefetch thread. Idempotent and exception-safe.

        Ensures the full image is cached (cheap if already there) and then
        builds the grid-cell thumbnail so a future toggle-to-grid renders
        without per-cell PIL work on the foreground thread.
        """
        try:
            with self._cache_lock:
                full_present = idx in self._image_cache
            if not full_present:
                obj_id = self._get_object_id(idx)
                data = self.controller.get_display_data(obj_id)
                with self._cache_lock:
                    if idx not in self._image_cache:
                        self._image_cache[idx] = data
                        self._cache_bytes += sys.getsizeof(data)
                        while (
                            self._cache_bytes > self._cache_max_bytes
                            and len(self._image_cache) > 1
                        ):
                            _, evicted = self._image_cache.popitem(last=False)
                            self._cache_bytes -= sys.getsizeof(evicted)
            if self.data_type == "image":
                self._get_thumbnail_data(idx, self._grid_thumb_size())
        finally:
            with self._cache_lock:
                self._prefetch_inflight.discard(idx)

    # Reactive update
    def _update_view(self):
        """Rebuild the current view and push it to the display container"""
        if self._debug_timing:
            self._timing_buf = []
        with self._time("update_view"):
            if self.view_mode == MODE_SINGLE:
                self._grid_page = None
                with self._time("build_single"):
                    self._display.objects = [self._build_single_view()]
            else:
                if self._grid_page != self._current_page():
                    with self._time("build_grid"):
                        self._display.objects = [self._build_grid_view()]
                else:
                    with self._time("grid_nav"):
                        self._grid_nav()
            with self._time("right_panel"):
                self._update_right_panel()
            with self._time("schedule_prefetch"):
                pn.state.execute(self._prefetch)
        self._flush_timings(f"nav→{self.current_index}")

    # Public interface
    def view(self):
        """Build and return the full Panel application layout.

        Submits the first prefetch immediately so that the thumbnail cache
        for the current grid page is warm by the time the user toggles —
        without this, the first toggle pays a cold ~9 s fetch+resize cost.
        """
        self._display = pn.Column(self._build_single_view())
        self._right_panel = self._build_right_panel()
        self.param.watch(lambda e: self._update_view(), ["current_index", "view_mode"])
        self._prefetch()
        return pn.Row(
            self._display,
            self._right_panel,
            align="start",
            width=self.app_width,
            styles={"margin": "0"},
        )

    # ------------------------------------------------------------------ #
    #  Visualisation panel — separate cell output                          #
    # ------------------------------------------------------------------ #

    def _get_vis_dataframe(self, color_col: str):
        """Build a DataFrame with x, y, color, id for the scatter plot.

        Works directly from controller.visualisation and anomaly_scores
        rather than the JSON-serialised get_visualisation_data().
        """
        vis = self.controller.visualisation
        if vis is None or vis.empty or vis.shape[1] < 2:
            return None
        df = vis.iloc[:, :2].copy()
        df.columns = ["x", "y"]
        df["id"] = df.index.astype(str)

        if color_col and color_col in self.controller.anomaly_scores.columns:
            colors = self.controller.anomaly_scores.loc[df.index, color_col].astype(
                float
            )
            if color_col == "acquisition":
                cmin, cmax = colors.min(), colors.max()
                if cmax > cmin:
                    colors = (colors - cmin) / (cmax - cmin) * 5
            df["color"] = colors.values
        else:
            df["color"] = 0.5
        return df

    def _build_vis_points(self, df):
        """Build an hv.Points element from the visualisation DataFrame."""
        import holoviews as hv

        return hv.Points(df, kdims=["x", "y"], vdims=["color", "id"])

    def _vis_plot_opts(self, width: int, height: int):
        """Return the standard opts dict for the visualisation scatter."""
        return dict(
            color="color",
            cmap=VIS_PALETTE,
            clim=(0, 5),
            colorbar=True,
            size=5,
            alpha=0.7,
            width=width,
            height=height,
            tools=["tap"],
            active_tools=["tap"],
            toolbar="above",
            xlabel="",
            ylabel="",
            fontscale=0.9,
        )

    def visualization(self):
        """Build and return the visualisation panel for a separate notebook cell.

        Returns a Panel layout with a scatter plot (left) and a clicked-object
        display area (right). Clicking a point in the scatter shows that
        object's data, ID, and score.  Uses Selection1D stream + DynamicMap
        for reliable click handling in JupyterLab.
        """
        import holoviews as hv
        from holoviews import streams

        hv.extension("bokeh", logo=False)

        # Initial data
        color_col = "score"
        df = self._get_vis_dataframe(color_col)
        if df is None:
            return pn.pane.HTML(
                "<p>No visualisation data available. " "Run the pipeline first.</p>"
            )

        vis_w = self.image_size
        vis_h = vis_w  # square
        detail_w = self._right_panel_width

        # Build points and apply opts
        points = self._build_vis_points(df)
        styled_points = points.opts(**self._vis_plot_opts(vis_w, vis_h))

        # Selection stream — fires when TapTool selects a point
        sel_stream = streams.Selection1D(source=styled_points)

        # Right-side detail column — image + info below
        detail_info = pn.pane.HTML(
            "",
            visible=False,
            margin=(2, 0, 0, 0),
            styles=self.INFO_STYLE,
        )
        detail_image = pn.Column(width=self.image_size, height=0)
        detail_col = pn.Column(
            detail_image,
            detail_info,
            width=detail_w,
            margin=(0, 0, 0, self.BOX_GAP),
        )

        # DynamicMap callback — updates detail panel and returns a
        # highlight marker overlay on the selected point.
        def on_select(index):
            if not index:
                return hv.Points([], kdims=["x", "y"])

            i = index[0]
            if i >= len(df):
                return hv.Points([], kdims=["x", "y"])

            row = df.iloc[i]
            obj_id = str(row["id"])

            # Update detail panel (side effect)
            display_data = self.controller.get_display_data(obj_id)
            pane = make_display_pane(
                display_data,
                self.data_type,
                width=self.image_size,
                height=self.image_size,
            )
            score_val = ""
            if obj_id in self.controller.anomaly_scores.index:
                score_val = self.controller.anomaly_scores.loc[obj_id, "score"]
                score_val = f"{float(score_val):.3f}"
            detail_info.object = f"{obj_id} | score: {score_val}"
            detail_info.visible = True
            detail_image.objects = [pane]
            detail_image.height = self.image_size

            # Return a red ring marker on the selected point
            return hv.Points([(row["x"], row["y"])], kdims=["x", "y"]).opts(
                color="none",
                line_color="#CC0000",
                line_width=2,
                size=12,
                marker="circle",
            )

        highlight = hv.DynamicMap(on_select, streams=[sel_stream])
        overlay = styled_points * highlight
        plot_pane = pn.pane.HoloViews(overlay, sizing_mode="fixed")

        # Color-by dropdown
        col_options = {}
        for col_key, display_name in self.controller.column_name_dict.items():
            if col_key in self.controller.anomaly_scores.columns:
                col_options[display_name] = col_key

        color_select = pn.widgets.Select(
            name="",
            options=col_options,
            value=color_col,
            width=210,
            stylesheets=[self.INPUT_STYLE[0] + " label { display: none !important; }"],
        )

        def on_color_change(event):
            nonlocal df
            df = self._get_vis_dataframe(event.new)
            new_points = self._build_vis_points(df)
            new_styled = new_points.opts(**self._vis_plot_opts(vis_w, vis_h))
            sel_stream.source = new_styled
            new_highlight = hv.DynamicMap(on_select, streams=[sel_stream])
            plot_pane.object = new_styled * new_highlight

        color_select.param.watch(on_color_change, "value")

        left_col = pn.Column(
            plot_pane,
            pn.Row(color_select, align="center", margin=(4, 0)),
            width=vis_w,
        )

        return pn.Row(
            left_col,
            detail_col,
            align="start",
            width=self.app_width,
            styles={"margin": "0"},
        )
