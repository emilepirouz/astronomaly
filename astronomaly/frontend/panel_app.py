import sys
import param
import panel as pn
from collections import OrderedDict

# Constants
GRID_SIZE = 5
GRID_PAGE_SIZE = GRID_SIZE * GRID_SIZE
DEFAULT_CACHE_MB = 500
MODE_SINGLE = 'single'
MODE_GRID = 'grid'

# Plot Container
def make_display_pane(display_data, data_type, width=500, height=500):
    """
    Returns the appropriate Panel pane
    """
    if data_type == 'image':
        return pn.pane.PNG(display_data, width=width, height=height)

    # TODO: add in the other data types

    else:
        return pn.pane.Str(f'Unknown data type: {data_type}')

# Astronomaly app
class AstronomalyApp(param.Parameterized):
    """
    Main panel application for Astronomaly
    Rendered in Jupyter notebook via .view()
    """

    # Reactive states triggered on changes
    current_index = param.Integer(default=0, bounds=(0, None))
    view_mode = param.ObjectSelector(
        default=MODE_SINGLE,
        objects=[MODE_SINGLE, MODE_GRID]
    )

    def __init__(self, controller, image_size=500, cache_mb=DEFAULT_CACHE_MB, **params):
        super().__init__(**params)
        self.controller = controller
        self.image_size = image_size
        self.max_id = controller.get_max_id()
        self.data_type = controller.get_data_type()
        self.param['current_index'].bounds = (0, self.max_id - 1)
        self._image_cache = OrderedDict()
        self._cache_bytes = 0
        self._cache_max_bytes = cache_mb * 1024 * 1024
        # Grid state
        self._grid_page = None
        self._grid_rows = []
        self._grid_cells = {}
        self._selected_local = None
        self._grid_info_id = None
        self._grid_info_pos = None
        self._build_widgets()

    FONT = '"IBM Plex Mono", "Courier New", monospace'
    BTN_STYLE = [
        '.bk-btn { height: 36px; padding: 0 12px; font-size: 14px;'
        ' font-family: "IBM Plex Mono", "Courier New", monospace; text-transform: lowercase;'
        ' background-color: #787878 !important; color: white !important;'
        ' border: 1px solid #2A2A2A !important; border-radius: 0 !important; }'
    ]
    LABEL_BTN_STYLE = [
        '.bk-btn { height: 36px; width: 36px; padding: 0; font-size: 14px;'
        ' font-family: "IBM Plex Mono", "Courier New", monospace;'
        ' color: white !important; border: 1px solid #2A2A2A !important; border-radius: 0 !important; }'
        '.bk-btn-default { background-color: #787878 !important; }'
        '.bk-btn-danger { background-color: #2A2A2A !important; }'
    ]
    INPUT_STYLE = [
        '.bk-input { height: 36px; font-size: 14px;'
        ' font-family: "IBM Plex Mono", "Courier New", monospace;'
        ' border: 1px solid #2A2A2A; border-radius: 0; }'
    ]

    # Widget construction
    def _build_widgets(self):
        """Contruct all persistent Panel widgets"""

        # Navigation buttons
        self._btn_prev = pn.widgets.Button(
            name='<', width=60, stylesheets=self.BTN_STYLE, align='center'
        )
        self._btn_next = pn.widgets.Button(
            name='>', width=60, stylesheets=self.BTN_STYLE, align='center'
        )
        self._btn_prev.on_click(self._on_prev)
        self._btn_next.on_click(self._on_next)

        # Search field — accepts index number or object ID
        self._search_input = pn.widgets.TextInput(
            name='', placeholder='search',
            width=160, stylesheets=self.INPUT_STYLE, align='center'
        )
        self._search_input.param.watch(self._on_search, 'value')

        # View mode toggle
        self._btn_toggle = pn.widgets.Button(
            name='Grid', width=80,
            stylesheets=self.BTN_STYLE, align='center'
        )
        self._btn_toggle.on_click(self._on_toggle)

        # Label buttons (0–5)
        self._label_btns = []
        for i in range(5):
            btn = pn.widgets.Button(
                name=str(i), width=40, height=40,
                button_type='default',
                stylesheets=self.LABEL_BTN_STYLE, align='center'
            )
            btn.on_click(self._make_label_cb(i))
            self._label_btns.append(btn)

        self._label_row = pn.Row(
            *self._label_btns, align='center', margin=(3, 0),
            styles={'display': 'flex', 'justify-content': 'center', 'gap': '3px'}
        )

    # Label helpers
    def _make_label_cb(self, label_value):
        """Return a click callback that applies the given label to the current object."""
        def cb(_event):
            obj_id = self._get_object_id(self.current_index)
            self.controller.set_human_label(obj_id, label_value)
            self._update_label_highlight()
        return cb

    def _get_current_label(self):
        """Return the human label for the current object, or -1 if unlabelled."""
        scores = self.controller.anomaly_scores
        if 'human_label' not in scores.columns:
            return -1
        obj_id = self._get_object_id(self.current_index)
        if obj_id in scores.index:
            return int(scores.loc[obj_id, 'human_label'])
        return -1

    def _update_label_highlight(self):
        """Highlight the button matching the current object's label, or clear all."""
        label = self._get_current_label()
        for i, btn in enumerate(self._label_btns):
            btn.button_type = 'danger' if i == label else 'default'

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
        query = event.new.strip() if event.new else ''
        if not query:
            return
        # Try as 1-based index first
        try:
            val = int(query)
            if 1 <= val <= self.max_id:
                self.current_index = val - 1
                self._search_input.value = ''
                return
        except ValueError:
            pass
        # Try as object ID
        idx = self.controller.get_index_from_original_id(query)
        if idx >= 0:
            self.current_index = idx
            self._search_input.value = ''

    # View toggle callback
    def _on_toggle(self, event):
        """Toggle between single and grid view"""
        if self.view_mode == MODE_SINGLE:
            self.view_mode = MODE_GRID
            self._btn_toggle.name = 'Single'
        else:
            self.view_mode = MODE_SINGLE
            self._btn_toggle.name = 'Grid'
        self._update_view()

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
        """Return display data for object, using LRU cache with byte budget"""
        if index in self._image_cache:
            self._image_cache.move_to_end(index)
        else:
            obj_id = self._get_object_id(index)
            data = self.controller.get_display_data(obj_id)
            self._image_cache[index] = data
            self._cache_bytes += sys.getsizeof(data)
            while self._cache_bytes > self._cache_max_bytes and len(self._image_cache) > 1:
                _, evicted = self._image_cache.popitem(last=False)
                self._cache_bytes -= sys.getsizeof(evicted)
        return self._image_cache[index]

    def _get_display_pane(self, index, width=None, height=None):
        """Return the display pane for object"""
        w = width or self.image_size
        h = height or self.image_size
        data = self._get_display_data(index)
        return make_display_pane(data, self.data_type, width=w, height=h)

    def _make_cell(self, obj_pos, thumb, is_selected):
        """Build a single grid cell with its click button."""
        data = self._get_display_data(obj_pos)
        img_styles = {'outline': '3px solid #CC0000', 'outline-offset': '-3px'} if is_selected else {}
        img = pn.pane.PNG(data, width=thumb, height=thumb, styles=img_styles)

        def make_click_cb(pos):
            def cb(_event):
                if pos == self.current_index:
                    self.view_mode = MODE_SINGLE
                    self._btn_toggle.name = 'Grid'
                else:
                    self.current_index = pos
                self._update_view()
            return cb

        btn = pn.widgets.Button(
            name='', width=thumb, height=thumb, margin=0,
            stylesheets=['.bk-btn { opacity: 0; cursor: pointer; width: 100%; height: 100%; }']
        )
        btn.on_click(make_click_cb(obj_pos))

        cell = pn.Column(
            img,
            styles={'margin': '2px'},
            width=thumb, height=thumb
        )
        return cell, btn

    # View builders
    def _build_single_view(self):
        """Build the single object view"""
        image_pane = self._get_display_pane(self.current_index)
        image_pane.align = 'center'
        info_w = max(200, len(self._get_object_id(0)) * 12)
        info_style = 'font-size:14px; line-height:1.5; margin:0; padding:0; font-family:"IBM Plex Mono","Courier New",monospace; text-transform:lowercase; color:#2A2A2A;'
        info_id = pn.pane.HTML(
            f'<div style="{info_style} text-align:right; width:{info_w}px;">'
            f'{self._get_object_id(self.current_index)}</div>'
        )
        info_div = pn.pane.HTML(
            f'<div style="{info_style} text-align:center; width:30px;">|</div>'
        )
        info_pos = pn.pane.HTML(
            f'<div style="{info_style} text-align:left; width:{info_w}px;">'
            f'{self.current_index + 1} / {self.max_id}</div>'
        )
        info_display = pn.Row(info_id, info_div, info_pos, align='center', margin=(3, 0))
        nav_row = pn.Row(
            self._btn_prev, self._search_input, self._btn_next, self._btn_toggle,
            align='center', width=self.image_size + 30, margin=(3, 0),
            styles={'display': 'flex', 'justify-content': 'center', 'gap': '3px'}
        )
        self._update_label_highlight()
        return pn.Column(
            image_pane, info_display, nav_row, self._label_row,
            width=self.image_size + 30, align='center',
            styles={'gap': '0px'}
        )

    def _build_grid_view(self):
        """
        Full grid build. Stores row/cell references for partial updates.
        Buttons are placed in a separate absolute-positioned layer over the grid.
        """
        thumb = (self.image_size + 30) // GRID_SIZE - 4
        cell_size = thumb + 4
        start = self._page_start()
        self._grid_page = self._current_page()
        self._grid_rows = []
        self._grid_cells = {}
        self._selected_local = self.current_index - start

        rows = []
        btn_items = []

        for row in range(GRID_SIZE):
            cells = []
            for col in range(GRID_SIZE):
                obj_pos = start + row * GRID_SIZE + col
                local_i = row * GRID_SIZE + col

                if obj_pos >= self.max_id:
                    cells.append(pn.pane.Str('', width=thumb, height=thumb))
                    continue

                is_selected = (obj_pos == self.current_index)
                cell, btn = self._make_cell(obj_pos, thumb, is_selected)
                self._grid_cells[local_i] = (cell, obj_pos)

                # Position the button absolutely over this cell
                top = row * cell_size
                left = col * cell_size
                btn.stylesheets = btn.stylesheets + [
                    f':host {{ position: absolute; top: {top}px; left: {left}px; z-index: 10; }}'
                ]
                btn_items.append(btn)
                cells.append(cell)

            row_widget = pn.Row(*cells, margin=0)
            self._grid_rows.append(row_widget)
            rows.append(row_widget)

        total_width = cell_size * GRID_SIZE
        total_height = cell_size * GRID_SIZE

        # Grid image layer
        img_layer = pn.Column(*rows, margin=0,
            styles={'position': 'relative'},
            width=total_width, height=total_height
        )

        # Button overlay layer
        btn_layer = pn.Column(
            *btn_items, margin=0,
            stylesheets=[':host { position: absolute; top: 0; left: 0; }'],
            styles={'position': 'absolute', 'top': '0', 'left': '0',
                    'width': f'{total_width}px', 'height': f'{total_height}px'}
        )

        # Wrapper holds both layers
        grid = pn.Column(
            img_layer, btn_layer,
            styles={'position': 'relative', 'width': f'{total_width}px', 'height': f'{total_height}px'}
        )

        info_w = max(200, len(self._get_object_id(0)) * 12)
        info_style = 'font-size:14px; line-height:1.5; margin:0; padding:0; font-family:"IBM Plex Mono","Courier New",monospace; text-transform:lowercase; color:#2A2A2A;'
        self._grid_info_id = pn.pane.HTML(
            f'<div style="{info_style} text-align:right; width:{info_w}px;">'
            f'{self._get_object_id(self.current_index)}</div>'
        )
        info_div = pn.pane.HTML(
            f'<div style="{info_style} text-align:center; width:30px;">|</div>'
        )
        self._grid_info_pos = pn.pane.HTML(
            f'<div style="{info_style} text-align:left; width:{info_w}px;">'
            f'{self.current_index + 1} / {self.max_id}</div>'
        )
        info_display = pn.Row(self._grid_info_id, info_div, self._grid_info_pos, align='center', margin=(3, 0))

        nav_row = pn.Row(
            self._btn_prev, self._search_input, self._btn_next, self._btn_toggle,
            align='center', width=total_width, margin=(3, 0),
            styles={'display': 'flex', 'justify-content': 'center', 'gap': '3px'}
        )

        self._update_label_highlight()
        return pn.Column(
            grid, info_display, nav_row, self._label_row,
            width=total_width, align='center',
            styles={'gap': '0px'}
        )

    def _grid_nav(self):
        """
        Partial update: replace only the two changed cells in their rows.
        Falls back to full rebuild on page turn.
        """
        if self._grid_page != self._current_page():
            self._display.objects = [self._build_grid_view()]
            return

        thumb = (self.image_size + 30) // GRID_SIZE - 4
        start = self._page_start()
        new_local = self.current_index - start
        old_local = self._selected_local

        # Rebuild old cell without selection
        if old_local is not None and old_local in self._grid_cells:
            old_obj_pos = self._grid_cells[old_local][1]
            if old_obj_pos < self.max_id:
                new_old_cell, _ = self._make_cell(old_obj_pos, thumb, False)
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
                new_cell, _ = self._make_cell(new_obj_pos, thumb, True)
                new_row, new_col = divmod(new_local, GRID_SIZE)
                row_widget = self._grid_rows[new_row]
                objs = list(row_widget.objects)
                objs[new_col] = new_cell
                row_widget.objects = objs
                self._grid_cells[new_local] = (new_cell, new_obj_pos)

        self._selected_local = new_local

        # Update info bar
        if self._grid_info_id is not None:
            info_w = max(200, len(self._get_object_id(0)) * 12)
            info_style = 'font-size:14px; line-height:1.5; margin:0; padding:0; font-family:"IBM Plex Mono","Courier New",monospace; text-transform:lowercase; color:#2A2A2A;'
            self._grid_info_id.object = (
                f'<div style="{info_style} text-align:right; width:{info_w}px;">'
                f'{self._get_object_id(self.current_index)}</div>'
            )
            self._grid_info_pos.object = (
                f'<div style="{info_style} text-align:left; width:{info_w}px;">'
                f'{self.current_index + 1} / {self.max_id}</div>'
            )

        self._update_label_highlight()

    # Prefetching
    def _prefetch(self):
        """Preload adjacent objects/pages into the LRU cache."""
        # Always preload adjacent single objects
        for offset in (-1, 1):
            idx = (self.current_index + offset) % self.max_id
            if idx not in self._image_cache:
                self._get_display_data(idx)

        # Preload the current grid page (ready for toggle) and adjacent pages
        if self.view_mode == MODE_SINGLE:
            page_start = self._page_start()
            page_end = min(page_start + GRID_PAGE_SIZE, self.max_id)
            for idx in range(page_start, page_end):
                if idx not in self._image_cache:
                    self._get_display_data(idx)
        else:
            last_page = (self.max_id - 1) // GRID_PAGE_SIZE
            page = self._current_page()
            for adj_page in (page - 1, page + 1):
                adj_page = adj_page % (last_page + 1)
                start = adj_page * GRID_PAGE_SIZE
                end = min(start + GRID_PAGE_SIZE, self.max_id)
                for idx in range(start, end):
                    if idx not in self._image_cache:
                        self._get_display_data(idx)

    # Reactive update
    def _update_view(self):
        """Rebuild the current view and push it to the display container"""
        if self.view_mode == MODE_SINGLE:
            self._grid_page = None
            self._display.objects = [self._build_single_view()]
        else:
            if self._grid_page != self._current_page():
                self._display.objects = [self._build_grid_view()]
            else:
                self._grid_nav()
        pn.state.execute(self._prefetch)

    # Public interface
    def view(self):
        """Build and return the full Panel application layout"""
        self._display = pn.Column(self._build_single_view())
        self.param.watch(
            lambda e: self._update_view(),
            ['current_index', 'view_mode']
        )
        return pn.Column(
            self._display, align='center',
            styles={'margin': '0 auto'}
        )
