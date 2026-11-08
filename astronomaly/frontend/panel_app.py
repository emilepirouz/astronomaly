import io
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import lru_cache

import holoviews as hv
import panel as pn
import param
from holoviews import streams
from PIL import Image

from astronomaly.preprocessing.image_preprocessing import DISPLAY_STRETCHES

GRID_SIZE = 5
GRID_PAGE_SIZE = GRID_SIZE * GRID_SIZE
GRID_GAP = 5
IMAGE_SIZE = 500  # px, the single image and the whole grid
THUMB_SIZE = (IMAGE_SIZE - GRID_GAP * (GRID_SIZE - 1)) // GRID_SIZE
APP_WIDTH = 1300
BOX_GAP = 4
RIGHT_WIDTH = APP_WIDTH - IMAGE_SIZE - BOX_GAP - 85  # minus the label column
FONT = '"IBM Plex Mono", "Courier New", monospace'
INK = "#2A2A2A"
GREY = "#787878"
TEXT_STYLE = {
    "font-family": FONT,
    "font-size": "14px",
    "color": INK,
    "text-transform": "lowercase",
}
INFO_STYLE = {**TEXT_STYLE, "line-height": "1.6"}
BOX_STYLE = {"border": f"1px solid {INK}", "padding": "8px 10px"}
INPUT_CSS = [
    f".bk-input {{ height: 36px; font-size: 14px; font-family: {FONT};"
    f" border: 1px solid {INK}; border-radius: 0; }}"
]
SELECT_CSS = [INPUT_CSS[0] + " label { display: none !important; }"]


def _png(data, size):
    return pn.pane.PNG(data, width=size, height=size, margin=0)


def _kv_html(title, data, multi_column=False):
    """Key-value pairs under a title, as many per row as fit if multi_column."""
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
    """Notebook frontend: view() for scoring, visualisation() and log_panel()."""

    current_index = param.Integer(default=0)
    view_mode = param.Selector(default="single", objects=["single", "grid", "context"])
    stretch = param.Selector(default="linear", objects=list(DISPLAY_STRETCHES))

    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.max_id = controller.get_max_id()
        # The context view and the stretches need FITS images
        self._has_fits = controller.check_if_fits_file()
        modes = ["single", "grid"] + (["context"] if self._has_fits else [])
        self._next_mode = dict(zip(modes, modes[1:] + modes[:1]))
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
            width=APP_WIDTH,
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
        self.controller.sort_ml_scores("score")
        names = controller.get_active_learning_columns().values()
        self._log(
            f"pipeline loaded — {self.max_id} objects, "
            f"score columns: {', '.join(n.lower() for n in names)}"
        )

    def _button(self, name, width, on_click):
        btn = pn.widgets.Button(
            name=name,
            width=width,
            margin=0,
            stylesheets=[
                f".bk-btn {{ height: 36px; padding: 0 12px; font-size: 14px;"
                f" font-family: {FONT}; text-transform: lowercase;"
                f" background-color: {GREY} !important; color: white !important;"
                f" border: 1px solid {INK} !important; border-radius: 0 !important; }}"
            ],
        )
        btn.on_click(on_click)
        return btn

    def _build_widgets(self):
        self._btn_prev = self._button("<", 60, lambda e: self._step(-1))
        self._btn_next = self._button(">", 60, lambda e: self._step(1))
        self._search_input = pn.widgets.TextInput(
            placeholder="search", width=160, margin=0, stylesheets=INPUT_CSS
        )
        self._search_input.param.watch(self._on_search, "value")
        self._btn_toggle = self._button(
            self._next_mode[self.view_mode], 100, self._on_toggle
        )
        self._btn_stretch = self._button(self.stretch, 80, self._on_stretch)
        self._btn_unlabelled = self._button("show all", 180, self._on_unlabelled_toggle)
        self._label_btns = []
        for i in range(1, 6):
            btn = pn.widgets.Button(
                name=str(i),
                width=36,
                height=36,
                margin=0,
                stylesheets=[
                    f".bk-btn {{ height: 36px; width: 36px; padding: 0;"
                    f" font-size: 14px; font-family: {FONT}; color: white !important;"
                    f" border: 1px solid {INK} !important;"
                    f" border-radius: 0 !important; }}"
                    f" .bk-btn-default {{ background-color: {GREY} !important; }}"
                    f" .bk-btn-danger {{ background-color: {INK} !important; }}"
                ],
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
        scores = self.controller.anomaly_scores
        if "human_label" not in scores.columns:
            return 0
        return int((scores["human_label"] != -1).sum())

    def _make_label_cb(self, label_value):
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

    def _update_label_highlight(self):
        scores = self.controller.anomaly_scores
        label = -1
        if "human_label" in scores.columns:
            obj_id = self._get_object_id(self.current_index)
            label = int(scores.loc[obj_id, "human_label"])
        for i, btn in enumerate(self._label_btns, start=1):
            btn.button_type = "danger" if i == label else "default"

    def _column_name(self, col):
        if col == "random":
            return col
        return self.controller.column_name_dict[col].lower()

    def _get_sort_options(self):
        cols = list(self.controller.get_active_learning_columns()) + ["random"]
        return {self._column_name(c): c for c in cols}

    def _apply_sort(self, col):
        self._sort_col = col
        self._grid_page = None
        if col == "random":
            self.controller.randomise_ml_scores(self._unlabelled_first)
        else:
            self.controller.sort_ml_scores(col, self._unlabelled_first)
        new_options = self._get_sort_options()  # a retrain adds score columns
        if list(new_options.values()) != list(self._sort_select.options.values()):
            self._sort_select.options = new_options
        if self._sort_select.value != col:
            with param.parameterized.discard_events(self._sort_select):
                self._sort_select.value = col
        if self.current_index == 0:
            self._update_view()
        else:
            self.current_index = 0

    def _on_sort_change(self, event):
        self._log(f"sorted by {self._column_name(event.new)}")
        self._apply_sort(event.new)

    def _on_unlabelled_toggle(self, _event):
        self._unlabelled_first = not self._unlabelled_first
        self._btn_unlabelled.name = (
            "unlabelled first" if self._unlabelled_first else "show all"
        )
        self._apply_sort(self._sort_col)

    def _on_retrain(self, _event):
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

    def _on_delete_labels(self, _event):
        count = self._label_count()
        self.controller.delete_labels()
        self._apply_sort("score")
        if count > 0:
            self._log(
                f"deleted {count} labels, reset to raw anomaly score", level="warning"
            )
        else:
            self._log("delete labels — no labels to remove")

    def _update_right_panel(self):
        obj_id = self._get_object_id(self.current_index)
        self._metadata_html.object = _kv_html(
            "metadata", self.controller.get_metadata(obj_id)
        )
        self._features_html.object = _kv_html(
            "features", self.controller.get_features(obj_id), multi_column=True
        )

    def _step(self, direction):
        step = GRID_PAGE_SIZE if self.view_mode == "grid" else 1
        self.current_index = (self.current_index + direction * step) % self.max_id

    def _on_search(self, event):
        """Jump to a 1-based position or to an object ID."""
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

    def _on_toggle(self, _event):
        self.view_mode = self._next_mode[self.view_mode]

    def _on_stretch(self, _event):
        names = list(DISPLAY_STRETCHES)
        self.stretch = names[(names.index(self.stretch) + 1) % len(names)]

    def _on_stretch_change(self, _event):
        self._btn_stretch.name = self.stretch
        self._grid_page = None
        self._update_view()

    def _current_page(self):
        return self.current_index // GRID_PAGE_SIZE

    def _page_start(self):
        return self._current_page() * GRID_PAGE_SIZE

    def _get_object_id(self, index):
        return str(self.controller.get_original_id_from_index(index))

    @lru_cache(maxsize=1000)
    def _render(self, obj_id, view, stretch):
        """The PNG of an object in the single, grid or context view."""
        if view == "context":
            return self.controller.get_context_data(obj_id, stretch=stretch)
        if view == "grid":
            full = self._render(obj_id, "single", stretch).getvalue()
            img = Image.open(io.BytesIO(full))
            img.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
            buf = io.BytesIO()
            img.save(buf, format="PNG", optimize=True)
            return buf.getvalue()
        kwargs = {"stretch": stretch} if self._has_fits else {}
        return self.controller.get_display_data(obj_id, **kwargs)

    def _image(self, index, view):
        return self._render(self._get_object_id(index), view, self.stretch)

    def _make_cell(self, obj_pos, is_selected):
        img = _png(self._image(obj_pos, "grid"), THUMB_SIZE)
        if is_selected:
            img.styles = {"outline": "3px solid #CC0000", "outline-offset": "-3px"}

        def cb(_event):
            if obj_pos == self.current_index:
                self.view_mode = "single"
            else:
                self.current_index = obj_pos

        btn = pn.widgets.Button(
            name="",
            width=THUMB_SIZE,
            height=THUMB_SIZE,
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
            width=THUMB_SIZE,
            height=THUMB_SIZE,
            styles={"position": "relative"},
        )

    def _build_grid_content(self):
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

    def _grid_nav(self):
        """Within a page, replace only the two cells whose selection changed."""
        start = self._page_start()
        new_local = self.current_index - start
        for local, selected in ((self._selected_local, False), (new_local, True)):
            row, col = divmod(local, GRID_SIZE)
            objs = list(self._grid_rows[row].objects)
            objs[col] = self._make_cell(start + local, selected)
            self._grid_rows[row].objects = objs
        self._selected_local = new_local

    def _prefetch(self):
        if self.view_mode == "grid":  # the adjacent pages
            n_pages = (self.max_id - 1) // GRID_PAGE_SIZE + 1
            targets = []
            for page in (self._current_page() - 1, self._current_page() + 1):
                start = page % n_pages * GRID_PAGE_SIZE
                targets.extend(range(start, min(start + GRID_PAGE_SIZE, self.max_id)))
        else:  # the neighbours, and in single view the grid page
            targets = [(self.current_index + d) % self.max_id for d in (-2, -1, 1, 2)]
            if self.view_mode == "single":
                start = self._page_start()
                targets.extend(range(start, min(start + GRID_PAGE_SIZE, self.max_id)))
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
            self._image(idx, "context" if self.view_mode == "context" else "grid")
        finally:
            with self._lock:
                self._prefetching.discard(idx)

    def _update_info_id(self):
        self._info_id.object = (
            f"{self._get_object_id(self.current_index)}"
            f" | {self.current_index + 1} / {self.max_id}"
        )

    def _update_view(self):
        self._btn_toggle.name = self._next_mode[self.view_mode]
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

    def view(self):
        # Built once; afterwards only self._content is swapped
        self._content = pn.Column(
            _png(self._image(self.current_index, "single"), IMAGE_SIZE)
        )
        self._info_id = pn.pane.HTML("", margin=(4, 0, 0, 0), styles=INFO_STYLE)
        self._update_info_id()
        image_box = pn.Column(self._content, self._info_id, margin=0, styles=BOX_STYLE)
        nav = [self._btn_prev, self._search_input, self._btn_next, self._btn_toggle]
        if self._has_fits:
            nav.append(self._btn_stretch)
        self._sort_select = pn.widgets.Select(
            options=self._get_sort_options(),
            value=self._sort_col,
            width=210,
            height=36,
            margin=0,
            stylesheets=SELECT_CSS,
        )
        self._sort_select.param.watch(self._on_sort_change, "value")
        controls_box = pn.Column(
            pn.Row(*nav, margin=0, styles={"gap": "4px"}),
            pn.Row(
                self._sort_select,
                self._button("retrain", 100, self._on_retrain),
                self._button("delete labels", 140, self._on_delete_labels),
                margin=0,
                styles={"gap": "4px"},
            ),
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
        self._update_right_panel()
        right_panel = pn.Column(
            self._metadata_html,
            self._features_html,
            width=RIGHT_WIDTH,
            margin=(0, 0, 0, BOX_GAP),
            styles={"gap": f"{BOX_GAP}px"},
        )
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

    def _get_vis_dataframe(self, color_col):
        df = self.controller.visualisation.iloc[:, :2].copy()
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

    def visualisation(self):
        hv.extension("bokeh", logo=False)

        def points(df):
            return hv.Points(df, kdims=["x", "y"], vdims=["color", "id"]).opts(
                color="color",
                cmap=["#000004", "#2c115f", "#721f81", "#b73779", "#f1605d", "#feb078"],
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

        df = self._get_vis_dataframe("score")
        styled_points = points(df)
        sel_stream = streams.Selection1D(source=styled_points)
        detail_info = pn.pane.HTML(
            "", visible=False, margin=(2, 0, 0, 0), styles=INFO_STYLE
        )
        detail_image = pn.Column(width=IMAGE_SIZE, height=0)

        def on_select(index):
            """Show the clicked object and return its highlight marker."""
            if not index:
                return hv.Points([], kdims=["x", "y"])
            row = df.iloc[index[0]]
            obj_id = str(row["id"])
            score = float(self.controller.anomaly_scores.loc[obj_id, "score"])
            detail_info.object = f"{obj_id} | score: {score:.3f}"
            detail_info.visible = True
            detail_image.objects = [
                _png(self._render(obj_id, "single", self.stretch), IMAGE_SIZE)
            ]
            detail_image.height = IMAGE_SIZE
            return hv.Points([(row["x"], row["y"])], kdims=["x", "y"]).opts(
                color="none",
                line_color="#CC0000",
                line_width=2,
                size=12,
                marker="circle",
            )

        plot_pane = pn.pane.HoloViews(
            styled_points * hv.DynamicMap(on_select, streams=[sel_stream]),
            sizing_mode="fixed",
        )
        color_select = pn.widgets.Select(
            options={
                self._column_name(c): c
                for c in self.controller.get_active_learning_columns()
            },
            value="score",
            width=210,
            stylesheets=SELECT_CSS,
        )

        def on_color_change(event):
            nonlocal df
            df = self._get_vis_dataframe(event.new)
            new_points = points(df)
            sel_stream.source = new_points
            plot_pane.object = new_points * hv.DynamicMap(
                on_select, streams=[sel_stream]
            )

        color_select.param.watch(on_color_change, "value")
        return pn.Row(
            pn.Column(
                plot_pane,
                pn.Row(color_select, align="center", margin=(4, 0)),
                width=IMAGE_SIZE,
            ),
            pn.Column(
                detail_image,
                detail_info,
                width=RIGHT_WIDTH,
                margin=(0, 0, 0, BOX_GAP),
            ),
            align="start",
            width=APP_WIDTH,
            styles={"margin": "0"},
        )
