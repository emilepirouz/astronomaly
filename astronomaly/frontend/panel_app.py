import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from datetime import datetime
from functools import cache, lru_cache

import holoviews as hv
import pandas as pd
import panel as pn
import param
from holoviews import streams
from matplotlib import colormaps
from matplotlib.colors import LinearSegmentedColormap, to_hex
from PIL import Image

from astronomaly.preprocessing.image_preprocessing import DISPLAY_STRETCHES

COLD = LinearSegmentedColormap.from_list(
    "cold",
    [(0, "black"), (0.35, "#3d0a7a"), (0.6, "#2f5cff"), (0.8, "#26e5ff"), (1, "white")],
)
CMAPS = {  # colormap, outline colour
    "magma": (colormaps["magma"], "#0097a7"),
    "cold": (COLD, "#ff0000"),
    "afmhot": (colormaps["afmhot"], "#0057ff"),
    "cubehelix": (colormaps["cubehelix"], "#e6007a"),
    "gray": (colormaps["gray"], "#ff0000"),
}
PREFS = {
    "cmap": "colourmap",
    "outline": "outline colour",
    "grid": "grid size",
    "interpolation": "interpolation",
}

GRID_GAP = 5
IMAGE_SIZE = 500  # px, the single image and the whole grid
VIS_POINTS = 50_000  # the most the UMAP draws
BOX_GAP = 4
HALF = (IMAGE_SIZE - BOX_GAP) // 2
FONT = '"IBM Plex Mono", "Courier New", monospace'
INK = "#2A2A2A"
TEXT_STYLE = {
    "font-family": FONT,
    "font-size": "14px",
    "color": INK,
    "text-transform": "lowercase",
}
INFO_STYLE = {**TEXT_STYLE, "line-height": "1.6"}
BOX_STYLE = {"border": f"1px solid {INK}", "padding": "10px"}
CARD_BODY = {**INFO_STYLE, "padding": "6px 10px 10px"}
INPUT_CSS = [
    f".bk-input {{ height: 36px; font-size: 14px; font-family: {FONT};"
    f" border: 1px solid {INK}; border-radius: 0; }}"
]
SELECT_CSS = [INPUT_CSS[0] + " label { display: none !important; }"]
SLIDER_CSS = [
    f".noUi-target, .noUi-handle {{ border: 1px solid {INK}; border-radius: 0;"
    " background: white; box-shadow: none; }"
    " .noUi-connects { border-radius: 0; }"
    " .noUi-handle:before, .noUi-handle:after { display: none; }"
]
BUTTON_CSS = (
    f".bk-btn {{ height: 36px; padding: 0 12px; font-size: 14px; font-family: {FONT};"
    f" text-transform: lowercase; color: {INK} !important;"
    f" background-color: white !important; border: 1px solid {INK} !important;"
    " border-radius: 0 !important; box-shadow: none !important; }"
    " .bk-btn:hover { background-color: #eeeeee !important; }"
    " .bk-btn.bk-active, :host(.active) .bk-btn"
    f" {{ background-color: {INK} !important; color: white !important; }}"
)
CARD_CSS = (
    f":host(.card) {{ border: 1px solid {INK}; border-radius: 0; outline: none;"
    " box-shadow: none; }"
    " .card-header { background-color: white; border-radius: 0;"
    " padding: 10px 10px 0; }"
    " .card-header:hover { box-shadow: none; }"
    f" .card-title {{ font-family: {FONT}; font-size: 14px; color: {INK}; }}"
)


def _row(*objects):
    return pn.Row(
        *objects, margin=0, styles={"gap": f"{BOX_GAP}px", "align-items": "center"}
    )


def _col(*objects, **kwargs):
    """Column with the box gap; Panel's scroll button is hidden as it adds a gap."""
    kwargs.setdefault("margin", 0)
    kwargs["styles"] = {"gap": f"{BOX_GAP}px", **kwargs.get("styles", {})}
    return pn.Column(
        *objects, stylesheets=[".scroll-button { display: none; }"], **kwargs
    )


def _png(data, size):
    return pn.pane.PNG(data, width=size, height=size, margin=0)


def _kv_html(data, multi_column=False):
    """Key-value pairs, as many per row as fit if multi_column."""
    if not data:
        return ""
    key_ch = max(len(str(k)) for k in data) + 2
    pair_ch = key_ch + max(len(str(v)) for v in data.values()) + 1
    columns = f"repeat(auto-fill, minmax({pair_ch}ch, 1fr))" if multi_column else "1fr"
    value_style = "white-space:pre" if multi_column else "overflow-wrap:anywhere"
    pairs = "".join(
        f'<div style="display:grid; grid-template-columns:{key_ch}ch 1fr;">'
        f"<span>{k}:</span>"
        f'<span style="{value_style};">{v}</span></div>'
        for k, v in data.items()
    )
    return f'<div style="display:grid; grid-template-columns:{columns};">{pairs}</div>'


def _body():
    return pn.pane.HTML("", margin=0, sizing_mode="stretch_width", styles=CARD_BODY)


def _card(body, title):
    return pn.Card(
        body,
        title=title,
        collapsed=True,
        margin=0,
        sizing_mode="stretch_width",
        stylesheets=[CARD_CSS],
    )


class AstronomalyApp(param.Parameterized):
    """Notebook frontend: view() for scoring, visualisation() and log_panel()."""

    current_index = param.Integer(default=0)
    view_mode = param.Selector(default="single", objects=["single", "grid", "field"])
    stretch = param.Selector(default="linear", objects=list(DISPLAY_STRETCHES))
    cmap = param.Selector(default="magma", objects=list(CMAPS))
    outline = param.Selector(
        default="automatic", objects=["automatic", "red", "green", "blue", "white"]
    )
    grid = param.Selector(default=5, objects={"3 × 3": 3, "5 × 5": 5, "7 × 7": 7})
    interpolation = param.Selector(default="bicubic", objects=["bicubic", "nearest"])
    extent = param.Integer(default=10, bounds=(1, 20))
    cold_start = param.Boolean(default=False)
    retrained = param.Event()

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        # The field view and the stretches need FITS images
        self._has_fits = controller.check_if_fits_file()
        self._lock = threading.Lock()
        self._prefetching = set()
        self._prefetch_executor = ThreadPoolExecutor(max_workers=12)
        self._grid_page = None
        self._grid_rows = []
        self._selected_local = None
        self._sort_col = "score"
        self._unlabelled_first = False
        self._log_entries = []
        self._log_html = pn.pane.HTML(
            "",
            sizing_mode="stretch_width",
            margin=0,
            styles={
                **BOX_STYLE,
                **TEXT_STYLE,
                "font-size": "13px",
                "line-height": "1.5",
                "max-height": "260px",
                "overflow-y": "auto",
            },
        )
        self._build_widgets()
        self._log(f"pipeline loaded — {len(controller.anomaly_scores)} objects")
        if controller.seeds is None:
            self._apply_sort("score")
        else:
            self._enter_cold_start()
            if self._label_count() == self.max_id:  # restored from an earlier session
                self._on_retrain(None)

    @property
    def max_id(self):
        return len(self._ids)

    @property
    def _page_size(self):
        return self.grid**2

    @property
    def _thumb(self):
        return (IMAGE_SIZE - GRID_GAP * (self.grid - 1)) // self.grid

    def _button(self, name, width, on_click):
        btn = pn.widgets.Button(
            name=name, width=width, margin=0, stylesheets=[BUTTON_CSS]
        )
        btn.on_click(on_click)
        return btn

    def _select(self, options, on_change):
        select = pn.widgets.Select(
            options=options, width=HALF, height=36, margin=0, stylesheets=SELECT_CSS
        )
        select.param.watch(on_change, "value")
        return select

    def _build_widgets(self):
        self._btn_prev = self._button("<", 60, lambda e: self._step(-1))
        self._btn_next = self._button(">", 60, lambda e: self._step(1))
        self._search_input = pn.widgets.TextInput(
            placeholder="search",
            width=IMAGE_SIZE - 2 * 60 - 2 * BOX_GAP,
            margin=0,
            stylesheets=INPUT_CSS,
        )
        self._search_input.param.watch(self._on_search, "value")
        modes = ["single", "grid"] + (["field"] if self._has_fits else [])
        self._view_group = pn.widgets.RadioButtonGroup.from_param(
            self.param.view_mode,
            options=modes,
            width=HALF,
            margin=0,
            stylesheets=[BUTTON_CSS],
        )
        self._stretch_group = pn.widgets.RadioButtonGroup.from_param(
            self.param.stretch, width=HALF, margin=0, stylesheets=[BUTTON_CSS]
        )
        self._prefs = {
            name: pn.widgets.Select.from_param(
                self.param[name], width=180, margin=0, stylesheets=SELECT_CSS
            )
            for name in PREFS
        }
        self._extent_slider = pn.widgets.IntSlider(
            name="",
            show_value=False,
            tooltips=False,
            start=1,
            end=20,
            value=self.extent,
            width=IMAGE_SIZE - 60 - 24 - 2 * BOX_GAP,
            margin=0,
            bar_color=INK,
            stylesheets=SLIDER_CSS,
        )
        extent_value = pn.pane.HTML(
            str(self.extent),
            width=24,
            margin=0,
            styles={**TEXT_STYLE, "text-align": "right"},
        )
        self._extent_slider.param.watch(
            lambda e: extent_value.param.update(object=str(e.new)), "value"
        )
        self._extent_slider.param.watch(
            lambda e: setattr(self, "extent", e.new), "value_throttled"
        )
        self._extent_row = _row(
            pn.pane.HTML("extent", width=60, margin=0, styles=TEXT_STYLE),
            self._extent_slider,
            extent_value,
        )
        self._extent_row.visible = False
        self._sort_select = self._select(self._get_sort_options(), self._on_sort_change)
        self._order_select = self._select(
            {"show all": False, "unlabelled first": True}, self._on_order_change
        )
        self._btn_retrain = self._button("retrain", HALF, self._on_retrain)
        self._btn_continue = self._button("continue", HALF, self._on_retrain)
        self._btn_continue.visible = False
        self._btn_delete = self._button("delete labels", HALF, self._on_delete_labels)
        self._label_btns = []
        for i in range(1, 6):
            btn = pn.widgets.Button(
                name=str(i),
                width=36,
                height=36,
                margin=0,
                stylesheets=[BUTTON_CSS, ".bk-btn { width: 36px; padding: 0; }"],
            )
            btn.on_click(self._make_label_cb(i))
            self._label_btns.append(btn)
        self._metadata_html, self._features_html = _body(), _body()

    def _log(self, msg, level="info"):
        color = {
            "info": INK,
            "success": "#2a7e2a",
            "warning": "#b8860b",
            "error": "#cc0000",
        }[level]
        ts = datetime.now().strftime("%H:%M:%S")
        self._log_entries.append(
            f'<div style="color:{color};">'
            f'<span style="opacity:0.5;">{ts}</span> {msg}</div>'
        )
        self._log_html.object = (
            "\n".join(self._log_entries) + "<script>{"
            "let e=document.currentScript.parentElement;"
            "e.scrollTop=e.scrollHeight;"
            "}</script>"
        )

    def log_panel(self):
        return self._log_html

    def _label_count(self):
        """Labelled objects among those on view."""
        scores = self.controller.anomaly_scores
        if "human_label" not in scores.columns:
            return 0
        labels = scores["human_label"]
        if self.cold_start:
            labels = labels.loc[self._ids]
        return int((labels != -1).sum())

    def _make_label_cb(self, label_value):
        def cb(_event):
            obj_id = self._get_object_id(self.current_index)
            removed = self._current_label() == label_value  # clicked again
            self.controller.set_human_label(obj_id, -1 if removed else label_value)
            self._update_label_highlight()
            count = self._label_count()
            self._log(
                f"label {'removed' if removed else label_value} → {obj_id}"
                f" ({count}/{self.max_id} labelled)"
            )
            ready = self.cold_start and count == self.max_id
            if ready and not self._btn_continue.visible:
                self._log("cold start complete — continue", level="success")
            self._btn_continue.visible = ready
            if not removed:
                self.current_index = (self.current_index + 1) % self.max_id

        return cb

    def _current_label(self):
        scores = self.controller.anomaly_scores
        if "human_label" not in scores.columns:
            return -1
        return int(scores.loc[self._get_object_id(self.current_index), "human_label"])

    def _update_label_highlight(self):
        label = self._current_label()
        for i, btn in enumerate(self._label_btns, start=1):
            btn.css_classes = ["active"] if i == label else []

    def _column_name(self, col):
        if col == "random":
            return col
        return self.controller.column_name_dict[col].lower()

    def _score_columns(self):
        scores = self.controller.anomaly_scores
        cols = [c for c in self.controller.column_name_dict if c in scores]
        if self.controller.seeds is not None:
            cols.remove("score")  # zero, then a copy of trained_score
        return cols

    def _get_sort_options(self):
        cols = self._score_columns() + ["random"]
        return {self._column_name(c): c for c in cols}

    def _show_first(self):
        self._grid_page = None
        if self.current_index == 0:
            self.param.trigger("current_index")
        else:
            self.current_index = 0

    def _apply_sort(self, col):
        self._sort_col = col
        if col == "random":
            self.controller.randomise_ml_scores(self._unlabelled_first)
        else:
            self.controller.sort_ml_scores(col, self._unlabelled_first)
        self._ids = [str(i) for i in self.controller.anomaly_scores.index]
        self._order_select.value = self._unlabelled_first
        new_options = self._get_sort_options()  # a retrain adds score columns
        if list(new_options.values()) != list(self._sort_select.options.values()):
            self._sort_select.options = new_options
        self._sort_select.value = col
        self._show_first()

    def _on_sort_change(self, event):
        if event.new != self._sort_col:  # chosen in the dropdown
            self._log(f"sorted by {self._column_name(event.new)}")
            self._apply_sort(event.new)

    def _on_order_change(self, event):
        if event.new != self._unlabelled_first:  # chosen in the dropdown
            self._unlabelled_first = event.new
            self._apply_sort(self._sort_col)

    def _enter_cold_start(self):
        self._ids = list(self.controller.seeds)
        self._btn_continue.visible = False
        self.cold_start = True
        self._log(f"cold start — {self._label_count()}/{self.max_id} seeds labelled")
        self._show_first()

    def _on_retrain(self, _event):
        self._log("retraining active learning...")
        t0 = time.time()
        with redirect_stdout(io.StringIO()):
            result = self.controller.run_active_learning()
        if result["status"] == "success":
            seconds = time.time() - t0
            self._unlabelled_first = result["show_unlabelled_first"]
            self.cold_start = False
            self._apply_sort(result["column_to_sort_by"])
            self._log(
                f"retrain complete — {self._label_count()} labels used, "
                f"{seconds:.1f}s, sorted by {self._column_name(self._sort_col)}",
                level="success",
            )
            self.param.trigger("retrained")
        else:
            self._log("retrain failed — no labels have been applied", level="error")

    def _disarm_delete(self):
        self._btn_delete.name = "delete labels"
        self._btn_delete.css_classes = []

    def _on_delete_labels(self, _event):
        if self._btn_delete.name == "delete labels":  # first click arms
            self._btn_delete.name = "confirm delete"
            self._btn_delete.css_classes = ["active"]
            return
        self._disarm_delete()
        count = self._label_count()
        self.controller.delete_labels()
        if count > 0:
            self._log(f"deleted {count} labels", level="warning")
        else:
            self._log("delete labels — no labels to remove")
        if self.controller.seeds is None:
            self._apply_sort("score")
        else:
            self._enter_cold_start()

    def _pref_pairs(self):
        pairs = [
            _row(
                pn.pane.HTML(
                    f"{label}:",
                    width=130,
                    margin=0,
                    styles={**TEXT_STYLE, "line-height": "36px"},
                ),
                self._prefs[name],
            )
            for name, label in PREFS.items()
        ]
        return _col(*pairs, margin=(6, 10, 10, 10))

    def _describe(self, obj_id):
        """An object's metadata and features as HTML."""
        meta = self.controller.get_metadata(obj_id)
        if self.controller.seeds is not None:
            del meta["score"]
        features = self.controller.features.loc[obj_id]
        return _kv_html(meta), _kv_html(
            {k: f"{v:6.2f}" for k, v in features.items()}, multi_column=True
        )

    def _update_right_panel(self):
        obj_id = self._get_object_id(self.current_index)
        self._metadata_html.object, self._features_html.object = self._describe(obj_id)

    def _step(self, direction):
        step = self._page_size if self.view_mode == "grid" else 1
        self.current_index = (self.current_index + direction * step) % self.max_id

    def _on_search(self, event):
        """Jump to a 1-based position or to an object ID."""
        query = event.new.strip()
        if query.isdigit() and 1 <= int(query) <= self.max_id:
            self.current_index = int(query) - 1
        elif query in self._ids:
            self.current_index = self._ids.index(query)
        else:
            return
        self._search_input.value = ""

    def _on_display_change(self, _event):
        self._grid_page = None
        self._update_view()

    def _current_page(self):
        return self.current_index // self._page_size

    def _page_start(self):
        return self._current_page() * self._page_size

    def _get_object_id(self, index):
        return self._ids[index]

    @lru_cache(maxsize=1000)
    def _render(self, obj_id, view, stretch, cmap, interpolation, **opts):
        """The PNG of an object in a view; opts: thumb (grid) or extent (field)."""
        colormap = CMAPS[cmap][0]
        if view == "field":
            return self.controller.get_field_data(
                obj_id,
                stretch=stretch,
                cmap=colormap,
                interpolation=interpolation,
                **opts,
            )
        if view == "grid":
            full = self._render(obj_id, "single", stretch, cmap, interpolation)
            img = Image.open(io.BytesIO(full.getvalue()))
            img.thumbnail((opts["thumb"], opts["thumb"]), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            return buf.getvalue()
        if not self._has_fits:
            return self.controller.get_display_data(obj_id)
        return self.controller.get_display_data(
            obj_id, stretch=stretch, cmap=colormap, interpolation=interpolation
        )

    def _outline_colour(self):
        return CMAPS[self.cmap][1] if self.outline == "automatic" else self.outline

    def _image(self, index, view):
        opts = {}
        if view == "grid":
            opts["thumb"] = self._thumb
        if view == "field":
            opts["extent"] = self.extent
        return self._render(
            self._get_object_id(index),
            view,
            self.stretch,
            self.cmap,
            self.interpolation,
            **opts,
        )

    def _make_cell(self, obj_pos, is_selected):
        img = _png(self._image(obj_pos, "grid"), self._thumb)
        if is_selected:
            img.styles = {
                "outline": f"3px solid {self._outline_colour()}",
                "outline-offset": "-3px",
            }

        def cb(_event):
            if obj_pos == self.current_index:
                self.view_mode = "single"
            else:
                self.current_index = obj_pos

        btn = pn.widgets.Button(
            name="",
            width=self._thumb,
            height=self._thumb,
            margin=0,
            stylesheets=[
                ".bk-btn { opacity: 0; cursor: pointer; width: 100%; height: 100%; }"
                " :host { position: absolute; top: 0; left: 0; z-index: 10; }"
            ],
        )
        btn.on_click(cb)
        return pn.Column(
            img,
            btn,
            margin=0,
            width=self._thumb,
            height=self._thumb,
            styles={"position": "relative"},
        )

    def _build_grid_content(self):
        start = self._page_start()
        self._grid_page = self._current_page()
        self._selected_local = self.current_index - start
        self._grid_rows = []
        for row in range(self.grid):
            cells = []
            for col in range(self.grid):
                obj_pos = start + row * self.grid + col
                if obj_pos >= self.max_id:
                    cells.append(pn.pane.Str("", width=self._thumb, height=self._thumb))
                else:
                    cells.append(
                        self._make_cell(obj_pos, obj_pos == self.current_index)
                    )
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
        """Within a page, replace only the two cells whose selection changed."""
        start = self._page_start()
        new_local = self.current_index - start
        for local, selected in ((self._selected_local, False), (new_local, True)):
            row, col = divmod(local, self.grid)
            objs = list(self._grid_rows[row].objects)
            objs[col] = self._make_cell(start + local, selected)
            self._grid_rows[row].objects = objs
        self._selected_local = new_local

    def _prefetch(self):
        if self.view_mode == "grid":  # the adjacent pages
            n_pages = (self.max_id - 1) // self._page_size + 1
            targets = []
            for page in (self._current_page() - 1, self._current_page() + 1):
                start = page % n_pages * self._page_size
                targets.extend(range(start, min(start + self._page_size, self.max_id)))
        else:  # the neighbours, and in single view the grid page
            targets = [(self.current_index + d) % self.max_id for d in (-2, -1, 1, 2)]
            if self.view_mode == "single":
                start = self._page_start()
                targets.extend(range(start, min(start + self._page_size, self.max_id)))
        with self._lock:
            if len(self._prefetching) >= 100:
                return
            for idx in targets:
                if idx not in self._prefetching:
                    self._prefetching.add(idx)
                    self._prefetch_executor.submit(self._prefetch_one, idx)

    def _prefetch_one(self, idx):
        # Reads the view and stretch when it runs, not when it was queued
        try:
            self._image(idx, "field" if self.view_mode == "field" else "grid")
        finally:
            with self._lock:
                self._prefetching.discard(idx)

    def _update_info_id(self):
        self._info_id.object = (
            f"{self._get_object_id(self.current_index)}"
            f" | {self.current_index + 1} / {self.max_id}"
        )

    def _update_view(self):
        self._disarm_delete()
        self._extent_row.visible = self.view_mode == "field"
        self._btn_prev.name = "<<" if self.view_mode == "grid" else "<"
        self._btn_next.name = ">>" if self.view_mode == "grid" else ">"
        if self.view_mode == "grid":
            if self._grid_page != self._current_page():
                self._content.objects = [self._build_grid_content()]
            else:
                self._grid_nav()
        else:
            self._grid_page = None
            image = self._image(self.current_index, self.view_mode)
            self._content.objects = [_png(image, IMAGE_SIZE)]
        self._update_info_id()
        self._update_label_highlight()
        self._update_right_panel()
        pn.state.execute(self._prefetch)

    def _show_controls(self, _event=None):
        if self.cold_start:
            rows = [_row(self._btn_delete, self._btn_continue)]
        else:
            rows = [
                _row(self._sort_select, self._order_select),
                _row(self._btn_delete, self._btn_retrain),
            ]
        self._controls.objects = rows

    @cache
    def view(self):
        # Built once; afterwards only self._content is swapped
        self._content = pn.Column(
            _png(self._image(self.current_index, "single"), IMAGE_SIZE)
        )
        self._info_id = pn.pane.HTML("", margin=(4, 0, 0, 0), styles=INFO_STYLE)
        self._update_info_id()
        image_box = pn.Column(self._content, self._info_id, margin=0, styles=BOX_STYLE)
        display = [self._view_group]
        if self._has_fits:
            display.append(self._stretch_group)
        self._controls = _col()
        self._show_controls()
        controls_box = _col(
            _row(self._btn_prev, self._search_input, self._btn_next),
            _row(*display),
            self._extent_row,
            self._controls,
            styles=BOX_STYLE,
        )
        left_col = _col(image_box, controls_box)
        label_box = _col(*self._label_btns, styles=BOX_STYLE)
        self._update_label_highlight()
        self._update_right_panel()
        right_panel = _col(
            _card(self._metadata_html, "metadata"),
            _card(self._features_html, "features"),
            _card(self._pref_pairs(), "preferences"),
            sizing_mode="stretch_width",
            margin=(0, 0, 0, BOX_GAP),
        )
        self.param.watch(lambda e: self._update_view(), ["current_index", "view_mode"])
        self.param.watch(
            self._on_display_change,
            ["stretch", "cmap", "outline", "grid", "interpolation", "extent"],
        )
        self.param.watch(self._show_controls, "cold_start")
        self._prefetch()
        return pn.Row(
            _row(left_col, label_box),
            right_panel,
            align="start",
            sizing_mode="stretch_width",
            styles={"margin": "0"},
        )

    def _get_vis_dataframe(self, color_col):
        df = self.controller.visualisation.iloc[:, :2]
        if self.cold_start:
            df = df.loc[self._ids]
        elif len(df) > VIS_POINTS:  # a sample, plus the labelled and the queue's head
            scores = self.controller.anomaly_scores
            top = pd.Index(self._ids[:100])
            if "human_label" in scores:
                top = top.append(scores.index[scores["human_label"] != -1])
            df = df.loc[self._vis_sample.append(top).unique()]
        df = df.copy()
        df.columns = ["x", "y"]
        df["id"] = df.index.astype(str)
        if color_col in self.controller.anomaly_scores.columns:
            colors = self.controller.anomaly_scores.loc[df.index, color_col].astype(
                float
            )
            if color_col == "acquisition":  # rescaled onto the 0-5 colour bar
                cmin, cmax = colors.min(), colors.max()
                if cmax > cmin:
                    colors = (colors - cmin) / (cmax - cmin) * 5
            df["color"] = colors.values
        else:
            df["color"] = 0.5
        return df

    @cache
    def visualisation(self):
        """The UMAP panel: its own Bokeh document, other cells only update its models."""
        hv.extension("bokeh", logo=False)
        xy = self.controller.visualisation.iloc[:, :2]
        self._vis_sample = xy.sample(min(VIS_POINTS, len(xy)), random_state=0).index
        pad = 0.05 * (xy.max() - xy.min())
        xlim, ylim = zip(xy.min() - pad, xy.max() + pad)  # all objects, cold start too

        def dot_size(x_range):
            """Grows with the square root of the zoom, so dots stay clickable."""
            if x_range is None:
                return 5
            zoom = (xlim[1] - xlim[0]) / (x_range[1] - x_range[0])
            return min(5 * max(zoom, 1) ** 0.5, 20)

        def points(data, x_range, y_range):
            return hv.Points(data, kdims=["x", "y"], vdims=["color", "id"]).opts(
                color="color",
                cmap=[to_hex(CMAPS[self.cmap][0](i / 5)) for i in range(6)],
                clim=(0, 5),
                colorbar=True,
                size=dot_size(x_range),
                alpha=1,
                width=IMAGE_SIZE,
                height=IMAGE_SIZE,
                tools=["tap"],
                active_tools=["tap"],
                toolbar="right",
                hooks=[lambda plot, _: setattr(plot.state.toolbar, "logo", None)],
                xlim=xlim,
                ylim=ylim,
                xlabel="",
                ylabel="",
                fontscale=0.9,
            )

        df = self._get_vis_dataframe(None)
        clicked = None
        pipe = streams.Pipe(data=df)
        rangexy = streams.RangeXY()
        scatter = hv.DynamicMap(points, streams=[pipe, rangexy])
        sel_stream = streams.Selection1D(source=scatter)
        image = pn.pane.PNG(None, width=IMAGE_SIZE, height=IMAGE_SIZE, margin=0)
        info = pn.pane.HTML("", margin=(4, 0, 0, 0), styles=INFO_STYLE)
        count = pn.pane.HTML("", margin=(4, 0, 0, 0), styles=INFO_STYLE)

        def show(obj_id):
            score = float(self.controller.anomaly_scores.loc[obj_id, "score"])
            info.object = (
                obj_id if self.cold_start else f"{obj_id} | score: {score:.3f}"
            )
            image.object = self._render(
                obj_id, "single", self.stretch, self.cmap, self.interpolation
            )

        def on_select(index, x_range, y_range):
            """Show the clicked object and return its highlight marker."""
            nonlocal clicked
            if not index:
                return hv.Points([], kdims=["x", "y"])
            row = df.iloc[index[0]]
            clicked = str(row["id"])
            show(clicked)
            return hv.Points([(row["x"], row["y"])], kdims=["x", "y"]).opts(
                fill_alpha=0,
                line_color=self._outline_colour(),
                line_width=2,
                size=dot_size(x_range) + 7,
                marker="circle",
            )

        plot_pane = pn.pane.HoloViews(
            scatter * hv.DynamicMap(on_select, streams=[sel_stream, rangexy]),
            sizing_mode="fixed",
            margin=0,
        )

        def redraw(_event=None):
            nonlocal df
            new = self._get_vis_dataframe(color_select.value)
            if not new.index.equals(df.index):
                sel_stream.reset()  # the old selection indexes the old points
            df = new
            total = len(xy)
            count.object = (
                f"{len(df)} objects"
                if len(df) == total
                else f"{len(df)} of {total} objects"
            )
            pipe.send(df)

        color_select = self._select({}, redraw)
        search = pn.widgets.TextInput(
            placeholder="search", width=HALF, margin=0, stylesheets=INPUT_CSS
        )

        def on_search(event):
            query = event.new.strip()
            if query in df.index:
                sel_stream.event(index=[df.index.get_loc(query)])
                search.value = ""

        search.param.watch(on_search, "value")

        def on_cold_start(_event=None):
            cols = [] if self.cold_start else self._score_columns()
            color_select.options = {self._column_name(c): c for c in cols}
            color_select.value = cols[0] if cols else None
            color_select.visible = not self.cold_start
            redraw()

        self.param.watch(redraw, ["cmap", "retrained"])
        self.param.watch(
            lambda e: clicked and show(clicked), ["stretch", "cmap", "interpolation"]
        )
        self.param.watch(on_cold_start, "cold_start")
        on_cold_start()
        plot_box = pn.Column(plot_pane, count, margin=0, styles=BOX_STYLE)
        controls_box = _col(_row(search, color_select), styles=BOX_STYLE)
        image_box = pn.Column(image, info, margin=0, styles=BOX_STYLE)
        return pn.Row(
            _col(plot_box, controls_box),
            image_box,
            margin=0,
            styles={"gap": f"{BOX_GAP}px"},
        )
