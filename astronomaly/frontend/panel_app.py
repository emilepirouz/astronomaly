import io
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import panel as pn
import param
from bokeh.models import ColumnDataSource, PrintfTickFormatter, Whisker
from bokeh.plotting import figure
from PIL import Image

from astronomaly.preprocessing.image_preprocessing import DISPLAY_STRETCHES

# Constants
GRID_SIZE = 5
GRID_PAGE_SIZE = GRID_SIZE * GRID_SIZE
GRID_GAP = 5  # px between grid cells (inner only)
IMAGE_SIZE = 500  # px, the single image and the grid as a whole
APP_WIDTH = 1300
CACHE_MB = 500
MODE_SINGLE = "single"
MODE_GRID = "grid"
MODE_CONTEXT = "context"
RANDOM_KEY = "__random__"
FONT = '"IBM Plex Mono", "Courier New", monospace'
PLOT_TEXT_COLOR = "#2A2A2A"
# Magma, as on the JS frontend's colour axis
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


def _new_figure(size: int, **labels) -> figure:
    """A borderless square Bokeh figure in the app's plot style."""
    p = figure(width=size, height=size, toolbar_location=None, **labels)
    p.background_fill_color = None
    p.border_fill_color = None
    p.outline_line_color = "#cccccc"
    p.grid.grid_line_color = "#e0e0e0"
    p.grid.grid_line_alpha = 0.5
    return p


def _make_light_curve_figure(display_data: dict, size: int) -> figure:
    """Build a Bokeh figure for light curve data."""
    is_thumb = size < 150

    plot_data_type = display_data["plot_data_type"][0]
    is_mag = plot_data_type == "mag"
    ylabel = "magnitude" if is_mag else "flux"

    p = _new_figure(
        size,
        y_axis_label=None if is_thumb else ylabel,
        x_axis_label=None if is_thumb else "mjd",
    )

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

    marker_size = 3 if is_thumb else 6
    bands = zip(
        display_data["data"], display_data["errors"], display_data["filter_colors"]
    )
    for points, errors, color in bands:
        color = color or PLOT_TEXT_COLOR
        p.scatter(
            [pt[0] for pt in points],
            [pt[1] for pt in points],
            size=marker_size,
            color=color,
            alpha=0.8,
        )
        if errors:
            source = ColumnDataSource(
                data=dict(
                    base=[e[0] for e in errors],
                    lower=[e[1] for e in errors],
                    upper=[e[2] for e in errors],
                )
            )
            p.add_layout(
                Whisker(
                    source=source,
                    base="base",
                    lower="lower",
                    upper="upper",
                    line_color=color,
                    line_alpha=0.5,
                    upper_head=None,
                    lower_head=None,
                )
            )

    return p


def _make_raw_features_figure(display_data: dict, size: int) -> figure:
    """Build a Bokeh figure for raw features scatter."""
    is_thumb = size < 150

    categories = display_data["categories"]
    data_points = display_data["data"]
    x_vals = [pt[0] for pt in data_points]
    y_vals = [pt[1] for pt in data_points]

    p = _new_figure(size, x_axis_label=None if is_thumb else "features")

    marker_size = 3 if is_thumb else 6
    p.scatter(x_vals, y_vals, size=marker_size, color=PLOT_TEXT_COLOR, alpha=0.8)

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


def make_display_pane(display_data, data_type: str, size: int):
    """Return the square Panel pane appropriate for the given data_type."""
    if data_type == "image":
        return pn.pane.PNG(display_data, width=size, height=size, margin=0)
    if data_type == "light_curve":
        fig = _make_light_curve_figure(display_data, size)
    else:
        fig = _make_raw_features_figure(display_data, size)
    return pn.pane.Bokeh(fig, margin=0)


class AstronomalyApp(param.Parameterized):
    """Panel-based interactive frontend for an Astronomaly pipeline.

    Renders three notebook cells:

    - view() — scoring interface with image/light-curve/raw-features
      display, navigation, label buttons, sort, retrain, a single/grid/
      context view cycle and a linear/asinh/log stretch cycle (the last
      two for FITS image datasets only).
    - visualisation() — UMAP scatter with click-to-detail.
    - log_panel() — timestamped activity log.
    """

    # Reactive states triggered on changes
    current_index = param.Integer(default=0)
    view_mode = param.ObjectSelector(
        default=MODE_SINGLE, objects=[MODE_SINGLE, MODE_GRID, MODE_CONTEXT]
    )
    stretch = param.ObjectSelector(default="linear", objects=list(DISPLAY_STRETCHES))

    BOX_GAP = 4
    BOX_STYLE = {
        "border": "1px solid #2A2A2A",
        "padding": "8px 10px",
    }

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self._right_panel_width = APP_WIDTH - IMAGE_SIZE - self.BOX_GAP - 85
        self.max_id = controller.get_max_id()
        self.data_type = controller.get_data_type()
        # Context view and stretch selection need the FITS-backed ImageDataset
        self._has_fits = controller.check_if_fits_file()
        modes = [MODE_SINGLE, MODE_GRID] + ([MODE_CONTEXT] if self._has_fits else [])
        self._next_mode = dict(zip(modes, modes[1:] + modes[:1]))
        self._image_cache: OrderedDict = OrderedDict()
        self._cache_bytes = 0
        self._cache_max_bytes = CACHE_MB * 1024 * 1024
        self._cache_lock = threading.RLock()
        self._prefetch_inflight: set[int] = set()
        self._prefetch_executor = ThreadPoolExecutor(max_workers=12)
        self._grid_page = None
        self._grid_rows = []
        self._selected_local = None
        self._log_entries: list[str] = []
        self._log_html = pn.pane.HTML(
            "",
            width=APP_WIDTH,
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
        self.controller.sort_ml_scores("score")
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
    def _button(self, name: str, width: int, on_click) -> pn.widgets.Button:
        btn = pn.widgets.Button(
            name=name, width=width, margin=0, stylesheets=self.BTN_STYLE
        )
        btn.on_click(on_click)
        return btn

    def _build_widgets(self):
        """Construct all persistent Panel widgets."""
        self._btn_prev = self._button("<", 60, lambda e: self._step(-1))
        self._btn_next = self._button(">", 60, lambda e: self._step(1))

        # Search field — accepts index number or object ID
        self._search_input = pn.widgets.TextInput(
            name="",
            placeholder="search",
            width=160,
            margin=0,
            stylesheets=self.INPUT_STYLE,
        )
        self._search_input.param.watch(self._on_search, "value")

        # View mode cycle; the label names the next mode ("context" needs the width)
        self._btn_toggle = self._button(
            self._next_mode[self.view_mode], 100, self._on_toggle
        )
        # Display stretch cycle; the label names the current stretch
        self._btn_stretch = self._button(self.stretch, 80, self._on_stretch)

        self._unlabelled_first = False
        self._btn_unlabelled = self._button("show all", 180, self._on_unlabelled_toggle)

        self._label_btns = []
        for i in range(1, 6):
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

        self._sort_col = "score"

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

        self._features_html = pn.pane.HTML(
            "",
            margin=0,
            styles=_info_box_css,
        )

    # Log panel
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

    def _label_count(self) -> int:
        scores = self.controller.anomaly_scores
        if "human_label" not in scores.columns:
            return 0
        return int((scores["human_label"] != -1).sum())

    def _log_pipeline_loaded(self) -> None:
        names = self.controller.get_active_learning_columns().values()
        self._log(
            f"pipeline loaded — {self.max_id} objects, data type: {self.data_type}, "
            f"score columns: {', '.join(n.lower() for n in names)}"
        )

    def log_panel(self):
        """Return the log panel widget for display in a notebook cell."""
        return self._log_html

    # Label helpers
    def _make_label_cb(self, label_value: int):
        """Return a click callback that applies label_value to the current object."""

        def cb(_event):
            obj_id = self._get_object_id(self.current_index)
            self.controller.set_human_label(obj_id, label_value)
            self._update_label_highlight()
            count = self._label_count()
            self._log(
                f"label {label_value} → {obj_id} ({count}/{self.max_id} labelled)"
            )
            self.current_index = (self.current_index + 1) % self.max_id

        return cb

    def _get_current_label(self):
        """Return the human label for the current object, or -1 if unlabelled."""
        scores = self.controller.anomaly_scores
        if "human_label" not in scores.columns:
            return -1
        obj_id = self._get_object_id(self.current_index)
        return int(scores.loc[obj_id, "human_label"])

    def _update_label_highlight(self):
        """Highlight the button matching the current object's label, or clear all."""
        label = self._get_current_label()
        for i, btn in enumerate(self._label_btns, start=1):
            btn.button_type = "danger" if i == label else "default"

    # Sort helpers
    def _column_name(self, col: str) -> str:
        if col == RANDOM_KEY:
            return "random"
        return self.controller.column_name_dict[col].lower()

    def _get_sort_options(self):
        """Return the available sort options as {display_name: column_key}."""
        cols = list(self.controller.get_active_learning_columns()) + [RANDOM_KEY]
        return {self._column_name(c): c for c in cols}

    def _reset_to_start(self):
        """Reset to index 0 and force a view rebuild."""
        if self.current_index == 0:
            self._update_view()
        else:
            self.current_index = 0

    def _apply_sort(self, col):
        """Sort by the given column key, update state, clear cache, and reset."""
        self._sort_col = col
        with self._cache_lock:
            self._image_cache.clear()
            self._cache_bytes = 0
        self._grid_page = None
        if col == RANDOM_KEY:
            self.controller.randomise_ml_scores(self._unlabelled_first)
        else:
            self.controller.sort_ml_scores(col, self._unlabelled_first)
        # Refresh sort options in case new columns appeared (e.g. after retrain)
        new_options = self._get_sort_options()
        if list(new_options.values()) != list(self._sort_select.options.values()):
            self._sort_select.options = new_options
        # Sync the dropdown value without re-triggering _on_sort_change
        if self._sort_select.value != col:
            with param.parameterized.discard_events(self._sort_select):
                self._sort_select.value = col
        self._reset_to_start()

    def _on_sort_change(self, event):
        self._log(f"sorted by {self._column_name(event.new)}")
        self._apply_sort(event.new)

    def _on_unlabelled_toggle(self, event):
        self._unlabelled_first = not self._unlabelled_first
        self._btn_unlabelled.name = (
            "unlabelled first" if self._unlabelled_first else "show all"
        )
        self._apply_sort(self._sort_col)

    def _on_retrain(self, event):
        n_labels = self._label_count()
        self._log("retraining active learning...")
        t0 = time.time()
        result = self.controller.run_active_learning()
        if result["status"] == "success":
            sort_col = result["column_to_sort_by"]
            self._log(
                f"retrain complete — {n_labels} labels used, {time.time() - t0:.1f}s, "
                f"sorted by {self._column_name(sort_col)}",
                level="success",
            )
            self._apply_sort(sort_col)
        else:
            self._log("retrain failed — no labels have been applied", level="error")

    def _on_delete_labels(self, event):
        count = self._label_count()
        self.controller.delete_labels()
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
        """Format a dict as an HTML key-value table, `columns` pairs per row."""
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
        """Fit as many key-value columns as possible into available_width."""
        if not features:
            return 1
        pad_px = 24  # padding between key, value, and next column
        max_key = max(len(str(k)) for k in features.keys())
        max_val = max(len(str(v)) for v in features.values())
        col_width = (max_key + max_val) * self._CHAR_PX + pad_px
        n_cols = max(1, int(available_width / col_width))
        return n_cols

    def _update_right_panel(self):
        obj_id = self._get_object_id(self.current_index)
        metadata = self.controller.get_metadata(obj_id)
        features = self.controller.get_features(obj_id)
        self._metadata_html.object = self._format_kv_html(metadata, "metadata")
        feat_cols = self._choose_feature_columns(features, self._right_panel_width)
        self._features_html.object = self._format_kv_html(
            features, "features", columns=feat_cols
        )

    def _build_right_panel(self):
        self._update_right_panel()
        return pn.Column(
            self._metadata_html,
            self._features_html,
            width=self._right_panel_width,
            margin=(0, 0, 0, self.BOX_GAP),
            styles={"gap": f"{self.BOX_GAP}px"},
        )

    def _build_controls_row(self):
        self._sort_select = pn.widgets.Select(
            name="",
            options=self._get_sort_options(),
            value=self._sort_col,
            width=210,
            height=36,
            margin=0,
            stylesheets=[self.INPUT_STYLE[0] + " label { display: none !important; }"],
        )
        self._sort_select.param.watch(self._on_sort_change, "value")
        return pn.Row(
            self._sort_select,
            self._button("retrain", 100, self._on_retrain),
            self._button("delete labels", 140, self._on_delete_labels),
            margin=0,
            styles={"gap": "4px"},
        )

    # Navigation callbacks
    def _step(self, direction: int):
        """Move by one object, or by one page in grid mode."""
        step = GRID_PAGE_SIZE if self.view_mode == MODE_GRID else 1
        self.current_index = (self.current_index + direction * step) % self.max_id

    def _on_search(self, event):
        """Jump to index (1-based) if numeric, or search by object ID"""
        query = event.new.strip()
        if not query:
            return
        try:
            val = int(query)
            if 1 <= val <= self.max_id:
                self.current_index = val - 1
                self._search_input.value = ""
                return
        except ValueError:
            pass
        idx = self.controller.get_index_from_original_id(query)
        if idx >= 0:
            self.current_index = idx
            self._search_input.value = ""

    # View mode and stretch cycle callbacks
    def _on_toggle(self, event):
        self.view_mode = self._next_mode[self.view_mode]

    def _on_stretch(self, event):
        names = list(DISPLAY_STRETCHES)
        self.stretch = names[(names.index(self.stretch) + 1) % len(names)]

    def _on_stretch_change(self, event):
        """Relabel the stretch button and re-render everything on screen."""
        self._btn_stretch.name = self.stretch
        self._grid_page = None
        self._update_view()

    # Calculating grid start position
    def _current_page(self):
        return self.current_index // GRID_PAGE_SIZE

    def _page_start(self):
        return self._current_page() * GRID_PAGE_SIZE

    # Display helpers
    def _get_object_id(self, index: int) -> str:
        return str(self.controller.get_original_id_from_index(index))

    def _cached(self, key: tuple, fetch: Callable[[], object]) -> object:
        """Return fetch() through the LRU image cache under key.

        Foreground fetches block on a cache miss. Background prefetch threads
        share the cache via _cache_lock; the disk read happens outside
        the lock so other threads can progress.
        """
        with self._cache_lock:
            if key in self._image_cache:
                self._image_cache.move_to_end(key)
                return self._image_cache[key]
        data = fetch()
        with self._cache_lock:
            if key not in self._image_cache:
                self._image_cache[key] = data
                self._cache_bytes += sys.getsizeof(data)
                while (
                    self._cache_bytes > self._cache_max_bytes
                    and len(self._image_cache) > 1
                ):
                    _, evicted = self._image_cache.popitem(last=False)
                    self._cache_bytes -= sys.getsizeof(evicted)
            return self._image_cache[key]

    def _get_display_data(self, index: int, stretch: str):
        """Return the display cutout for index, cached per stretch."""
        kwargs = {"stretch": stretch} if self._has_fits else {}
        return self._cached(
            (MODE_SINGLE, stretch, index),
            lambda: self.controller.get_display_data(
                self._get_object_id(index), **kwargs
            ),
        )

    def _get_context_data(self, index: int):
        """Return the context field for index, cached per stretch."""
        stretch = self.stretch
        return self._cached(
            (MODE_CONTEXT, stretch, index),
            lambda: self.controller.get_context_data(
                self._get_object_id(index), stretch=stretch
            ),
        )

    def _get_cell_data(self, index: int):
        """Return the grid-cell payload for index: for images a Lanczos
        thumbnail cached per stretch, otherwise the full display payload."""
        stretch = self.stretch
        if self.data_type != "image":
            return self._get_display_data(index, stretch)

        def thumbnail():
            full = self._get_display_data(index, stretch).getvalue()
            img = Image.open(io.BytesIO(full))
            size = self._grid_thumb_size()
            img.thumbnail((size, size), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            return buf.getvalue()

        return self._cached((MODE_GRID, stretch, index), thumbnail)

    def _make_cell(self, obj_pos: int, thumb: int, is_selected: bool):
        """Build a single grid cell with an invisible button overlaid."""
        data = self._get_cell_data(obj_pos)
        img = make_display_pane(data, self.data_type, thumb)
        if is_selected:
            img.styles = {"outline": "3px solid #CC0000", "outline-offset": "-3px"}

        def cb(_event):
            if obj_pos == self.current_index:
                self.view_mode = MODE_SINGLE
            else:
                self.current_index = obj_pos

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
        btn.on_click(cb)

        return pn.Column(
            img,
            btn,
            margin=0,
            width=thumb,
            height=thumb,
            styles={"position": "relative"},
        )

    # View builders — return only the inner content; surrounding structure
    # is built once in view() and never reparented.
    def _build_single_content(self):
        return make_display_pane(
            self._get_display_data(self.current_index, self.stretch),
            self.data_type,
            IMAGE_SIZE,
        )

    def _build_context_content(self):
        return make_display_pane(
            self._get_context_data(self.current_index), "image", IMAGE_SIZE
        )

    def _build_grid_content(self):
        """Return the grid Column, keeping its rows for _grid_nav."""
        thumb = self._grid_thumb_size()
        start = self._page_start()
        self._grid_page = self._current_page()
        self._grid_rows = []
        self._selected_local = self.current_index - start

        for row in range(GRID_SIZE):
            cells = []
            for col in range(GRID_SIZE):
                obj_pos = start + row * GRID_SIZE + col

                if obj_pos >= self.max_id:
                    cells.append(pn.pane.Str("", width=thumb, height=thumb))
                    continue

                is_selected = obj_pos == self.current_index
                cells.append(self._make_cell(obj_pos, thumb, is_selected))

            self._grid_rows.append(
                pn.Row(*cells, margin=0, styles={"gap": f"{GRID_GAP}px"})
            )

        return pn.Column(
            *self._grid_rows,
            margin=0,
            width=IMAGE_SIZE,
            height=IMAGE_SIZE,
            styles={"gap": f"{GRID_GAP}px"},
        )

    def _grid_nav(self):
        """Partial update within a page: replace the two changed cells."""
        thumb = self._grid_thumb_size()
        start = self._page_start()
        new_local = self.current_index - start
        for local, selected in ((self._selected_local, False), (new_local, True)):
            row, col = divmod(local, GRID_SIZE)
            objs = list(self._grid_rows[row].objects)
            objs[col] = self._make_cell(start + local, thumb, selected)
            self._grid_rows[row].objects = objs
        self._selected_local = new_local

    # Prefetching
    PREFETCH_SINGLE_RADIUS = 2
    PREFETCH_INFLIGHT_CAP = 100

    def _grid_thumb_size(self) -> int:
        total_gap = GRID_GAP * (GRID_SIZE - 1)
        return (IMAGE_SIZE - total_gap) // GRID_SIZE

    def _prefetch(self) -> None:
        """Submit nearby fetches to the background executor.

        Single mode targets ±PREFETCH_SINGLE_RADIUS neighbours plus the
        current grid page; context mode the neighbours' context fields;
        grid mode the previous and next pages.
        Returns immediately; submission is non-blocking and idempotent —
        already-inflight or already-cached items are skipped.

        Inflight is tracked by idx alone: the worker reads the current
        mode and stretch itself, so a stale submission at worst warms a
        variant that is no longer on screen.
        """
        if self.view_mode == MODE_GRID:
            last_page = (self.max_id - 1) // GRID_PAGE_SIZE
            page = self._current_page()
            targets = []
            for adj_page in (page - 1, page + 1):
                adj_page = adj_page % (last_page + 1)
                start = adj_page * GRID_PAGE_SIZE
                end = min(start + GRID_PAGE_SIZE, self.max_id)
                targets.extend(range(start, end))
        else:
            targets = [
                (self.current_index + d) % self.max_id
                for d in range(
                    -self.PREFETCH_SINGLE_RADIUS, self.PREFETCH_SINGLE_RADIUS + 1
                )
                if d != 0
            ]
            if self.view_mode == MODE_SINGLE:
                page_start = self._page_start()
                page_end = min(page_start + GRID_PAGE_SIZE, self.max_id)
                targets.extend(range(page_start, page_end))
        with self._cache_lock:
            if len(self._prefetch_inflight) >= self.PREFETCH_INFLIGHT_CAP:
                return
            for idx in targets:
                if idx in self._prefetch_inflight:
                    continue
                self._prefetch_inflight.add(idx)
                self._prefetch_executor.submit(self._prefetch_one, idx)

    def _prefetch_one(self, idx: int) -> None:
        """Worker: warm the cache for idx in the current view mode.

        Idempotent and exception-safe. Outside context mode both the full
        image and, for image data, the grid thumbnail are cached.
        """
        try:
            if self.view_mode == MODE_CONTEXT:
                self._get_context_data(idx)
            else:
                self._get_display_data(idx, self.stretch)
                if self.data_type == "image":
                    self._get_cell_data(idx)
        finally:
            with self._cache_lock:
                self._prefetch_inflight.discard(idx)

    def _update_info_id(self):
        """Refresh the per-object id label below the image/grid box."""
        self._info_id.object = (
            f"{self._get_object_id(self.current_index)}"
            f" | {self.current_index + 1} / {self.max_id}"
        )

    # Reactive update
    def _update_view(self):
        """Swap inner content between single, grid and context; refresh side state."""
        self._btn_toggle.name = self._next_mode[self.view_mode]
        self._btn_prev.name = "<<" if self.view_mode == MODE_GRID else "<"
        self._btn_next.name = ">>" if self.view_mode == MODE_GRID else ">"
        if self.view_mode == MODE_GRID:
            if self._grid_page != self._current_page():
                self._content.objects = [self._build_grid_content()]
            else:
                self._grid_nav()
        else:
            self._grid_page = None
            if self.view_mode == MODE_SINGLE:
                self._content.objects = [self._build_single_content()]
            else:
                self._content.objects = [self._build_context_content()]
        self._update_info_id()
        self._update_label_highlight()
        self._update_right_panel()
        pn.state.execute(self._prefetch)

    # Public interface
    def view(self):
        """Build and return the full Panel application layout.

        The surrounding structure (nav row, controls, label column,
        image/grid box wrapper) is built once and never reparented.
        Only the inner image-or-grid content swaps via `_content.objects`.

        Triggers an initial prefetch so the thumbnail cache for the
        current grid page is warm before the first toggle.
        """
        self._content = pn.Column(self._build_single_content())
        self._info_id = pn.pane.HTML("", margin=(4, 0, 0, 0), styles=self.INFO_STYLE)
        self._update_info_id()
        image_box = pn.Column(
            self._content,
            self._info_id,
            margin=0,
            styles=self.BOX_STYLE,
        )
        nav_widgets = [
            self._btn_prev,
            self._search_input,
            self._btn_next,
            self._btn_toggle,
        ]
        if self._has_fits:
            nav_widgets.append(self._btn_stretch)
        nav_row = pn.Row(*nav_widgets, margin=0, styles={"gap": "4px"})
        controls_row = self._build_controls_row()
        controls_box = pn.Column(
            nav_row,
            controls_row,
            self._btn_unlabelled,
            margin=0,
            styles={**self.BOX_STYLE, "gap": "4px"},
        )
        left_col = pn.Column(
            image_box,
            controls_box,
            margin=0,
            styles={"gap": f"{self.BOX_GAP}px"},
        )
        label_box = pn.Column(
            pn.Column(
                *self._label_btns, align="start", margin=0, styles={"gap": "4px"}
            ),
            margin=0,
            styles=self.BOX_STYLE,
        )
        self._update_label_highlight()
        right_panel = self._build_right_panel()
        self.param.watch(lambda e: self._update_view(), ["current_index", "view_mode"])
        self.param.watch(self._on_stretch_change, "stretch")
        self._prefetch()
        return pn.Row(
            pn.Row(
                left_col,
                label_box,
                margin=0,
                styles={"gap": f"{self.BOX_GAP}px"},
            ),
            right_panel,
            align="start",
            width=APP_WIDTH,
            styles={"margin": "0"},
        )

    # Visualisation panel — separate cell output
    def _get_vis_dataframe(self, color_col: str):
        """Build a DataFrame with x, y, color, id for the scatter plot."""
        df = self.controller.visualisation.iloc[:, :2].copy()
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

    def visualisation(self):
        """Build and return the visualisation panel for a separate notebook cell.

        Returns a Panel layout with a scatter plot (left) and a clicked-object
        display area (right). Clicking a point in the scatter shows that
        object's data, ID, and score.
        """
        import holoviews as hv
        from holoviews import streams

        hv.extension("bokeh", logo=False)

        def points(df):
            return hv.Points(df, kdims=["x", "y"], vdims=["color", "id"]).opts(
                color="color",
                cmap=VIS_PALETTE,
                clim=(0, 5),
                colorbar=True,
                size=5,
                alpha=0.7,
                width=IMAGE_SIZE,
                height=IMAGE_SIZE,
                tools=["tap"],
                active_tools=["tap"],
                toolbar="above",
                xlabel="",
                ylabel="",
                fontscale=0.9,
            )

        color_col = "score"
        df = self._get_vis_dataframe(color_col)
        styled_points = points(df)

        sel_stream = streams.Selection1D(source=styled_points)

        detail_info = pn.pane.HTML(
            "",
            visible=False,
            margin=(2, 0, 0, 0),
            styles=self.INFO_STYLE,
        )
        detail_image = pn.Column(width=IMAGE_SIZE, height=0)
        detail_col = pn.Column(
            detail_image,
            detail_info,
            width=self._right_panel_width,
            margin=(0, 0, 0, self.BOX_GAP),
        )

        # DynamicMap callback — updates detail panel and returns a
        # highlight marker overlay on the selected point.
        def on_select(index):
            if not index:
                return hv.Points([], kdims=["x", "y"])

            row = df.iloc[index[0]]
            obj_id = str(row["id"])

            pane = make_display_pane(
                self.controller.get_display_data(obj_id), self.data_type, IMAGE_SIZE
            )
            score_val = float(self.controller.anomaly_scores.loc[obj_id, "score"])
            detail_info.object = f"{obj_id} | score: {score_val:.3f}"
            detail_info.visible = True
            detail_image.objects = [pane]
            detail_image.height = IMAGE_SIZE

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

        col_options = {
            self._column_name(c): c
            for c in self.controller.get_active_learning_columns()
        }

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
            new_styled = points(df)
            sel_stream.source = new_styled
            new_highlight = hv.DynamicMap(on_select, streams=[sel_stream])
            plot_pane.object = new_styled * new_highlight

        color_select.param.watch(on_color_change, "value")

        left_col = pn.Column(
            plot_pane,
            pn.Row(color_select, align="center", margin=(4, 0)),
            width=IMAGE_SIZE,
        )

        return pn.Row(
            left_col,
            detail_col,
            align="start",
            width=APP_WIDTH,
            styles={"margin": "0"},
        )
