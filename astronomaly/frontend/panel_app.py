import io
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import holoviews as hv
import panel as pn
import pandas as pd
import param
from holoviews import streams
from param.parameterized import Event
from PIL import Image

from astronomaly.frontend.interface import Controller
from astronomaly.preprocessing.image_preprocessing import DISPLAY_STRETCHES

GRID_SIZE = 5
GRID_PAGE_SIZE = GRID_SIZE * GRID_SIZE
GRID_GAP = 5  # px between grid cells
IMAGE_SIZE = 500  # px, the single image and the grid as a whole
THUMB_SIZE = (IMAGE_SIZE - GRID_GAP * (GRID_SIZE - 1)) // GRID_SIZE
APP_WIDTH = 1300
BOX_GAP = 4
RIGHT_WIDTH = APP_WIDTH - IMAGE_SIZE - BOX_GAP - 85  # 85 px for the label column
CACHE_MB = 500
PREFETCH_RADIUS = 2
PREFETCH_INFLIGHT_CAP = 100
MODE_SINGLE, MODE_GRID, MODE_CONTEXT = "single", "grid", "context"
RANDOM_KEY = "__random__"

FONT = '"IBM Plex Mono", "Courier New", monospace'
INK = "#2A2A2A"
GREY = "#787878"
# Magma, as on the JS frontend's colour axis
VIS_PALETTE = ["#000004", "#2c115f", "#721f81", "#b73779", "#f1605d", "#feb078"]
LOG_COLORS = {
    "info": INK,
    "success": "#2a7e2a",
    "warning": "#b8860b",
    "error": "#cc0000",
}

TEXT_STYLE = {
    "font-family": FONT,
    "font-size": "14px",
    "color": INK,
    "text-transform": "lowercase",
}
INFO_STYLE = {**TEXT_STYLE, "line-height": "1.6"}
BOX_STYLE = {"border": f"1px solid {INK}", "padding": "8px 10px"}
LOG_STYLE = {
    **BOX_STYLE,
    **TEXT_STYLE,
    "font-size": "13px",
    "line-height": "1.5",
    "max-height": "260px",
    "overflow-y": "auto",
}
BUTTON_CSS = [
    f".bk-btn {{ height: 36px; padding: 0 12px; font-size: 14px; font-family: {FONT};"
    f" text-transform: lowercase; background-color: {GREY} !important;"
    f" color: white !important; border: 1px solid {INK} !important;"
    " border-radius: 0 !important; }"
]
LABEL_BUTTON_CSS = [
    f".bk-btn {{ height: 36px; width: 36px; padding: 0; font-size: 14px;"
    f" font-family: {FONT}; color: white !important;"
    f" border: 1px solid {INK} !important; border-radius: 0 !important; }}"
    f" .bk-btn-default {{ background-color: {GREY} !important; }}"
    f" .bk-btn-danger {{ background-color: {INK} !important; }}"
]
INPUT_CSS = [
    f".bk-input {{ height: 36px; font-size: 14px; font-family: {FONT};"
    f" border: 1px solid {INK}; border-radius: 0; }}"
]
SELECT_CSS = [INPUT_CSS[0] + " label { display: none !important; }"]
CELL_BUTTON_CSS = [
    ".bk-btn { opacity: 0; cursor: pointer; width: 100%; height: 100%; }"
    " :host { position: absolute; top: 0; left: 0; z-index: 10; }"
]


def _png(data: io.BytesIO | bytes, size: int) -> pn.pane.PNG:
    return pn.pane.PNG(data, width=size, height=size, margin=0)


def _kv_html(title: str, data: dict, multi_column: bool = False) -> str:
    """A titled key-value list, with as many pairs per row as fit if
    multi_column."""
    if not data:
        return ""
    key_ch = max(len(str(k)) for k in data) + 1
    pair_ch = key_ch + max(len(str(v)) for v in data.values()) + 1
    columns = f"repeat(auto-fill, minmax({pair_ch}ch, 1fr))" if multi_column else "1fr"
    pairs = "".join(
        f'<div style="display:grid; grid-template-columns:{key_ch}ch 1fr;">'
        f'<span style="opacity:0.6;">{k}</span>'
        f'<span style="overflow-wrap:anywhere;">{v}</span></div>'
        for k, v in data.items()
    )
    return (
        f'<div style="margin-bottom:6px; font-weight:bold;">{title}</div>'
        f'<div style="display:grid; grid-template-columns:{columns};">{pairs}</div>'
    )


class AstronomalyApp(param.Parameterized):
    """Panel frontend for an Astronomaly image pipeline, in three notebook
    cells: view() the scoring interface, visualisation() the UMAP scatter
    and log_panel() the activity log. The context view and the display
    stretch cycle need a FITS-backed ImageDataset."""

    current_index = param.Integer(default=0)
    view_mode = param.Selector(
        default=MODE_SINGLE, objects=[MODE_SINGLE, MODE_GRID, MODE_CONTEXT]
    )
    stretch = param.Selector(default="linear", objects=list(DISPLAY_STRETCHES))

    def __init__(self, controller: Controller) -> None:
        super().__init__()
        self.controller = controller
        self.max_id = controller.get_max_id()
        self._has_fits = controller.check_if_fits_file()
        modes = [MODE_SINGLE, MODE_GRID] + ([MODE_CONTEXT] if self._has_fits else [])
        self._next_mode = dict(zip(modes, modes[1:] + modes[:1]))
        self._image_cache: OrderedDict[tuple, object] = OrderedDict()
        self._cache_bytes = 0
        self._cache_lock = threading.RLock()
        self._prefetch_inflight: set[int] = set()
        self._prefetch_executor = ThreadPoolExecutor(max_workers=12)
        self._grid_page: int | None = None
        self._grid_rows: list[pn.Row] = []
        self._selected_local: int | None = None
        self._sort_col = "score"
        self._unlabelled_first = False
        self._log_entries: list[str] = []
        self._log_html = pn.pane.HTML("", width=APP_WIDTH, margin=0, styles=LOG_STYLE)
        self._build_widgets()
        self.controller.sort_ml_scores("score")
        self._log_pipeline_loaded()

    # Widget construction
    def _button(
        self, name: str, width: int, on_click: Callable[[Event], None]
    ) -> pn.widgets.Button:
        btn = pn.widgets.Button(
            name=name, width=width, margin=0, stylesheets=BUTTON_CSS
        )
        btn.on_click(on_click)
        return btn

    def _build_widgets(self) -> None:
        self._btn_prev = self._button("<", 60, lambda e: self._step(-1))
        self._btn_next = self._button(">", 60, lambda e: self._step(1))
        self._search_input = pn.widgets.TextInput(
            placeholder="search", width=160, margin=0, stylesheets=INPUT_CSS
        )
        self._search_input.param.watch(self._on_search, "value")
        # The view button names the next mode, the stretch button the current
        # stretch
        self._btn_toggle = self._button(
            self._next_mode[self.view_mode], 100, self._on_toggle
        )
        self._btn_stretch = self._button(self.stretch, 80, self._on_stretch)
        self._btn_unlabelled = self._button("show all", 180, self._on_unlabelled_toggle)
        self._label_btns = []
        for i in range(1, 6):
            btn = pn.widgets.Button(
                name=str(i), width=36, height=36, margin=0, stylesheets=LABEL_BUTTON_CSS
            )
            btn.on_click(self._make_label_cb(i))
            self._label_btns.append(btn)
        box = {**BOX_STYLE, **INFO_STYLE}
        self._metadata_html = pn.pane.HTML(
            "", margin=0, sizing_mode="stretch_width", styles=box
        )
        self._features_html = pn.pane.HTML(
            "", margin=0, sizing_mode="stretch_width", styles=box
        )

    # Log panel
    def _log(self, msg: str, level: str = "info") -> None:
        """Append a timestamped message to the log panel."""
        ts = datetime.now().strftime("%H:%M:%S")
        self._log_entries.append(
            f'<div style="color:{LOG_COLORS[level]};">'
            f'<span style="opacity:0.5;">{ts}</span> {msg}</div>'
        )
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
            f"pipeline loaded — {self.max_id} objects, "
            f"score columns: {', '.join(n.lower() for n in names)}"
        )

    def log_panel(self) -> pn.pane.HTML:
        return self._log_html

    # Labels
    def _make_label_cb(self, label_value: int) -> Callable[[Event], None]:
        def cb(_event: Event) -> None:
            obj_id = self._get_object_id(self.current_index)
            self.controller.set_human_label(obj_id, label_value)
            self._update_label_highlight()
            count = self._label_count()
            self._log(
                f"label {label_value} → {obj_id} ({count}/{self.max_id} labelled)"
            )
            self.current_index = (self.current_index + 1) % self.max_id

        return cb

    def _get_current_label(self) -> int:
        """The current object's human label, -1 if unlabelled."""
        scores = self.controller.anomaly_scores
        if "human_label" not in scores.columns:
            return -1
        obj_id = self._get_object_id(self.current_index)
        return int(scores.loc[obj_id, "human_label"])

    def _update_label_highlight(self) -> None:
        label = self._get_current_label()
        for i, btn in enumerate(self._label_btns, start=1):
            btn.button_type = "danger" if i == label else "default"

    # Sorting and retraining
    def _column_name(self, col: str) -> str:
        if col == RANDOM_KEY:
            return "random"
        return self.controller.column_name_dict[col].lower()

    def _get_sort_options(self) -> dict[str, str]:
        cols = list(self.controller.get_active_learning_columns()) + [RANDOM_KEY]
        return {self._column_name(c): c for c in cols}

    def _reset_to_start(self) -> None:
        """Go to index 0, rebuilding the view even if already there."""
        if self.current_index == 0:
            self._update_view()
        else:
            self.current_index = 0

    def _apply_sort(self, col: str) -> None:
        self._sort_col = col
        with self._cache_lock:
            self._image_cache.clear()
            self._cache_bytes = 0
        self._grid_page = None
        if col == RANDOM_KEY:
            self.controller.randomise_ml_scores(self._unlabelled_first)
        else:
            self.controller.sort_ml_scores(col, self._unlabelled_first)
        # A retrain can add score columns
        new_options = self._get_sort_options()
        if list(new_options.values()) != list(self._sort_select.options.values()):
            self._sort_select.options = new_options
        if self._sort_select.value != col:
            with param.parameterized.discard_events(self._sort_select):
                self._sort_select.value = col
        self._reset_to_start()

    def _on_sort_change(self, event: Event) -> None:
        self._log(f"sorted by {self._column_name(event.new)}")
        self._apply_sort(event.new)

    def _on_unlabelled_toggle(self, _event: Event) -> None:
        self._unlabelled_first = not self._unlabelled_first
        self._btn_unlabelled.name = (
            "unlabelled first" if self._unlabelled_first else "show all"
        )
        self._apply_sort(self._sort_col)

    def _on_retrain(self, _event: Event) -> None:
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

    def _on_delete_labels(self, _event: Event) -> None:
        count = self._label_count()
        self.controller.delete_labels()
        self._apply_sort("score")
        if count > 0:
            self._log(
                f"deleted {count} labels, reset to raw anomaly score", level="warning"
            )
        else:
            self._log("delete labels — no labels to remove")

    # Layout pieces
    def _update_right_panel(self) -> None:
        obj_id = self._get_object_id(self.current_index)
        self._metadata_html.object = _kv_html(
            "metadata", self.controller.get_metadata(obj_id)
        )
        self._features_html.object = _kv_html(
            "features", self.controller.get_features(obj_id), multi_column=True
        )

    def _build_right_panel(self) -> pn.Column:
        self._update_right_panel()
        return pn.Column(
            self._metadata_html,
            self._features_html,
            width=RIGHT_WIDTH,
            margin=(0, 0, 0, BOX_GAP),
            styles={"gap": f"{BOX_GAP}px"},
        )

    def _build_controls_row(self) -> pn.Row:
        self._sort_select = pn.widgets.Select(
            options=self._get_sort_options(),
            value=self._sort_col,
            width=210,
            height=36,
            margin=0,
            stylesheets=SELECT_CSS,
        )
        self._sort_select.param.watch(self._on_sort_change, "value")
        return pn.Row(
            self._sort_select,
            self._button("retrain", 100, self._on_retrain),
            self._button("delete labels", 140, self._on_delete_labels),
            margin=0,
            styles={"gap": "4px"},
        )

    # Navigation
    def _step(self, direction: int) -> None:
        """Move by one object, or by one page in grid mode."""
        step = GRID_PAGE_SIZE if self.view_mode == MODE_GRID else 1
        self.current_index = (self.current_index + direction * step) % self.max_id

    def _on_search(self, event: Event) -> None:
        """Jump to a 1-based position if numeric, otherwise to an object ID."""
        query = event.new.strip()
        if not query:
            return
        if query.isdigit() and 1 <= int(query) <= self.max_id:
            idx = int(query) - 1
        else:
            idx = self.controller.get_index_from_original_id(query)
        if idx >= 0:
            self.current_index = idx
            self._search_input.value = ""

    def _on_toggle(self, _event: Event) -> None:
        self.view_mode = self._next_mode[self.view_mode]

    def _on_stretch(self, _event: Event) -> None:
        names = list(DISPLAY_STRETCHES)
        self.stretch = names[(names.index(self.stretch) + 1) % len(names)]

    def _on_stretch_change(self, _event: Event) -> None:
        self._btn_stretch.name = self.stretch
        self._grid_page = None
        self._update_view()

    def _current_page(self) -> int:
        return self.current_index // GRID_PAGE_SIZE

    def _page_start(self) -> int:
        return self._current_page() * GRID_PAGE_SIZE

    # Cached rendering
    def _get_object_id(self, index: int) -> str:
        return str(self.controller.get_original_id_from_index(index))

    def _cached(self, key: tuple, fetch: Callable[[], object]) -> object:
        """fetch() through the LRU image cache; the render runs outside the
        lock so that prefetch threads proceed in parallel."""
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
                    self._cache_bytes > CACHE_MB * 1024 * 1024
                    and len(self._image_cache) > 1
                ):
                    _, evicted = self._image_cache.popitem(last=False)
                    self._cache_bytes -= sys.getsizeof(evicted)
            return self._image_cache[key]

    def _get_display_data(self, index: int, stretch: str) -> io.BytesIO:
        kwargs = {"stretch": stretch} if self._has_fits else {}
        return self._cached(
            (MODE_SINGLE, stretch, index),
            lambda: self.controller.get_display_data(
                self._get_object_id(index), **kwargs
            ),
        )

    def _get_context_data(self, index: int) -> io.BytesIO:
        stretch = self.stretch
        return self._cached(
            (MODE_CONTEXT, stretch, index),
            lambda: self.controller.get_context_data(
                self._get_object_id(index), stretch=stretch
            ),
        )

    def _get_thumbnail(self, index: int) -> bytes:
        """The grid cell's Lanczos thumbnail of the display image."""
        stretch = self.stretch

        def thumbnail() -> bytes:
            full = self._get_display_data(index, stretch).getvalue()
            img = Image.open(io.BytesIO(full))
            img.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            return buf.getvalue()

        return self._cached((MODE_GRID, stretch, index), thumbnail)

    # Views; only the content inside the image box is swapped
    def _make_cell(self, obj_pos: int, is_selected: bool) -> pn.Column:
        """A grid cell: the thumbnail under an invisible button."""
        img = _png(self._get_thumbnail(obj_pos), THUMB_SIZE)
        if is_selected:
            img.styles = {"outline": "3px solid #CC0000", "outline-offset": "-3px"}

        def cb(_event: Event) -> None:
            if obj_pos == self.current_index:
                self.view_mode = MODE_SINGLE
            else:
                self.current_index = obj_pos

        btn = pn.widgets.Button(
            name="",
            width=THUMB_SIZE,
            height=THUMB_SIZE,
            margin=0,
            stylesheets=CELL_BUTTON_CSS,
        )
        btn.on_click(cb)
        return pn.Column(
            img,
            btn,
            margin=0,
            width=THUMB_SIZE,
            height=THUMB_SIZE,
            styles={"position": "relative"},
        )

    def _build_grid_content(self) -> pn.Column:
        """The grid of the current page, its rows kept for _grid_nav."""
        start = self._page_start()
        self._grid_page = self._current_page()
        self._selected_local = self.current_index - start
        self._grid_rows = []
        for row in range(GRID_SIZE):
            cells = []
            for col in range(GRID_SIZE):
                obj_pos = start + row * GRID_SIZE + col
                if obj_pos >= self.max_id:
                    cells.append(pn.pane.Str("", width=THUMB_SIZE, height=THUMB_SIZE))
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

    def _grid_nav(self) -> None:
        """Move the selection within a page by replacing the two cells."""
        start = self._page_start()
        new_local = self.current_index - start
        for local, selected in ((self._selected_local, False), (new_local, True)):
            row, col = divmod(local, GRID_SIZE)
            objs = list(self._grid_rows[row].objects)
            objs[col] = self._make_cell(start + local, selected)
            self._grid_rows[row].objects = objs
        self._selected_local = new_local

    def _prefetch(self) -> None:
        """Queue background renders around the current view: the adjacent
        pages in grid mode, otherwise the nearest objects and, in single mode,
        the current page's thumbnails."""
        if self.view_mode == MODE_GRID:
            n_pages = (self.max_id - 1) // GRID_PAGE_SIZE + 1
            targets = []
            for page in (self._current_page() - 1, self._current_page() + 1):
                start = page % n_pages * GRID_PAGE_SIZE
                targets.extend(range(start, min(start + GRID_PAGE_SIZE, self.max_id)))
        else:
            targets = [
                (self.current_index + d) % self.max_id
                for d in range(-PREFETCH_RADIUS, PREFETCH_RADIUS + 1)
                if d != 0
            ]
            if self.view_mode == MODE_SINGLE:
                start = self._page_start()
                targets.extend(range(start, min(start + GRID_PAGE_SIZE, self.max_id)))
        # Workers read the mode and stretch when they run, so a stale
        # submission at worst warms a variant no longer on screen
        with self._cache_lock:
            if len(self._prefetch_inflight) >= PREFETCH_INFLIGHT_CAP:
                return
            for idx in targets:
                if idx not in self._prefetch_inflight:
                    self._prefetch_inflight.add(idx)
                    self._prefetch_executor.submit(self._prefetch_one, idx)

    def _prefetch_one(self, idx: int) -> None:
        try:
            if self.view_mode == MODE_CONTEXT:
                self._get_context_data(idx)
            else:
                self._get_thumbnail(idx)  # renders the display image on the way
        finally:
            with self._cache_lock:
                self._prefetch_inflight.discard(idx)

    def _update_info_id(self) -> None:
        self._info_id.object = (
            f"{self._get_object_id(self.current_index)}"
            f" | {self.current_index + 1} / {self.max_id}"
        )

    def _update_view(self) -> None:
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
                data = self._get_display_data(self.current_index, self.stretch)
            else:
                data = self._get_context_data(self.current_index)
            self._content.objects = [_png(data, IMAGE_SIZE)]
        self._update_info_id()
        self._update_label_highlight()
        self._update_right_panel()
        pn.state.execute(self._prefetch)

    # Notebook cells
    def view(self) -> pn.Row:
        """The scoring interface; its frame is built once and only the image
        box's content is swapped afterwards."""
        self._content = pn.Column(
            _png(self._get_display_data(self.current_index, self.stretch), IMAGE_SIZE)
        )
        self._info_id = pn.pane.HTML("", margin=(4, 0, 0, 0), styles=INFO_STYLE)
        self._update_info_id()
        image_box = pn.Column(self._content, self._info_id, margin=0, styles=BOX_STYLE)
        nav_widgets = [
            self._btn_prev,
            self._search_input,
            self._btn_next,
            self._btn_toggle,
        ]
        if self._has_fits:
            nav_widgets.append(self._btn_stretch)
        controls_box = pn.Column(
            pn.Row(*nav_widgets, margin=0, styles={"gap": "4px"}),
            self._build_controls_row(),
            self._btn_unlabelled,
            margin=0,
            styles={**BOX_STYLE, "gap": "4px"},
        )
        left_col = pn.Column(
            image_box, controls_box, margin=0, styles={"gap": f"{BOX_GAP}px"}
        )
        label_box = pn.Column(
            pn.Column(
                *self._label_btns, align="start", margin=0, styles={"gap": "4px"}
            ),
            margin=0,
            styles=BOX_STYLE,
        )
        self._update_label_highlight()
        right_panel = self._build_right_panel()
        self.param.watch(lambda e: self._update_view(), ["current_index", "view_mode"])
        self.param.watch(self._on_stretch_change, "stretch")
        self._prefetch()
        return pn.Row(
            pn.Row(left_col, label_box, margin=0, styles={"gap": f"{BOX_GAP}px"}),
            right_panel,
            align="start",
            width=APP_WIDTH,
            styles={"margin": "0"},
        )

    def _get_vis_dataframe(self, color_col: str) -> pd.DataFrame:
        """x, y, colour and id of every object for the scatter plot."""
        df = self.controller.visualisation.iloc[:, :2].copy()
        df.columns = ["x", "y"]
        df["id"] = df.index.astype(str)
        if color_col in self.controller.anomaly_scores.columns:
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

    def visualisation(self) -> pn.Row:
        """The UMAP scatter, coloured by a score column; clicking a point
        shows that object beside it."""
        hv.extension("bokeh", logo=False)

        def points(df: pd.DataFrame) -> hv.Points:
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
            "", visible=False, margin=(2, 0, 0, 0), styles=INFO_STYLE
        )
        detail_image = pn.Column(width=IMAGE_SIZE, height=0)
        detail_col = pn.Column(
            detail_image,
            detail_info,
            width=RIGHT_WIDTH,
            margin=(0, 0, 0, BOX_GAP),
        )

        def on_select(index: list[int]) -> hv.Points:
            """Show the selected object and return its highlight marker."""
            if not index:
                return hv.Points([], kdims=["x", "y"])
            row = df.iloc[index[0]]
            obj_id = str(row["id"])
            score = float(self.controller.anomaly_scores.loc[obj_id, "score"])
            detail_info.object = f"{obj_id} | score: {score:.3f}"
            detail_info.visible = True
            detail_image.objects = [
                _png(self.controller.get_display_data(obj_id), IMAGE_SIZE)
            ]
            detail_image.height = IMAGE_SIZE
            return hv.Points([(row["x"], row["y"])], kdims=["x", "y"]).opts(
                color="none",
                line_color="#CC0000",
                line_width=2,
                size=12,
                marker="circle",
            )

        highlight = hv.DynamicMap(on_select, streams=[sel_stream])
        plot_pane = pn.pane.HoloViews(styled_points * highlight, sizing_mode="fixed")

        color_select = pn.widgets.Select(
            options={
                self._column_name(c): c
                for c in self.controller.get_active_learning_columns()
            },
            value=color_col,
            width=210,
            stylesheets=SELECT_CSS,
        )

        def on_color_change(event: Event) -> None:
            nonlocal df
            df = self._get_vis_dataframe(event.new)
            new_points = points(df)
            sel_stream.source = new_points
            plot_pane.object = new_points * hv.DynamicMap(
                on_select, streams=[sel_stream]
            )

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
