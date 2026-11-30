"""ModelViewer/Tiling.py: Fixed tiling of the settings window and the viewers, covering the application window."""

from imgui_bundle import imgui, imgui_ctx

from ICGui.Components.Windows import Window
from ICGui.State import PersistentState
from ICGui.State.Volatile import GlobalState
from ICGui.util.Enums import SettingsPosition, TilingLayout
from .ViewerPanel import ViewerPanel


class TilingManager:
    """Places the settings window at the left or right edge of the application window and tiles the remaining space
    with equally sized viewers of the selected layout. Window sizes are determined by the tiling settings only, the
    width of the settings window is changed by dragging the splitter between it and the viewers."""
    SPLITTER_WIDTH = 3
    MIN_WIDTH = 200  # Minimum width of the settings window and the viewer area
    SPLITTER_FLAGS = (imgui.WindowFlags_.no_decoration | imgui.WindowFlags_.no_move
                      | imgui.WindowFlags_.no_saved_settings | imgui.WindowFlags_.no_focus_on_appearing
                      | imgui.WindowFlags_.no_background)

    def __init__(self, config_window: Window):
        self.config_window = config_window
        self.viewers: list[ViewerPanel] = []  # All viewers created so far, hidden ones keep their settings
        self.sync_viewers()  # Initialize global viewer state

    @property
    def layout(self) -> TilingLayout:
        """Returns the selected tiling layout."""
        return TilingLayout[PersistentState().tiling_layout]

    @property
    def settings_position(self) -> SettingsPosition:
        """Returns the side of the application window taken up by the settings window."""
        return SettingsPosition[PersistentState().settings_position]

    @property
    def visible_viewers(self) -> list[ViewerPanel]:
        """Returns the viewers shown in the selected layout."""
        return self.viewers[:self.layout.count]

    @property
    def sidebar_width(self) -> int:
        """Returns the width taken up by the settings window and the splitter, 0 if the settings are hidden."""
        return PersistentState().settings_width + self.SPLITTER_WIDTH if self.config_window.is_open else 0

    def sync_viewers(self):
        """Creates the viewers of the selected layout that do not exist yet."""
        while len(self.viewers) < self.layout.count:
            self.viewers.append(ViewerPanel(idx=len(self.viewers)))
        if GlobalState().viewer not in self.visible_viewers:
            GlobalState().viewer = self.viewers[0]

    def render(self):
        """Positions the settings window and renders the viewers into their tiles."""
        self.sync_viewers()
        width, height = imgui.get_io().display_size
        settings_width = PersistentState().settings_width
        settings_right = self.settings_position is SettingsPosition.RIGHT
        self.config_window.force_position = (width - settings_width if settings_right else 0, 0)
        self.config_window.force_size = (settings_width, height)
        if self.config_window.is_open:
            self._render_splitter(width - self.sidebar_width if settings_right else settings_width, width, height)

        # All tiles have the same size, which is the render resolution; leftover pixels stay empty
        tile_size = self.layout.tile_size(width - self.sidebar_width, height)
        if tile_size != GlobalState().viewer_size:
            GlobalState().resize(*tile_size)

        x_offset = 0 if settings_right else self.sidebar_width
        for i, viewer in enumerate(self.visible_viewers):
            x, y = self.layout.tile_offset(i, tile_size)
            viewer.render((x_offset + x, y), tile_size)

        # The active viewer keeps its role while the focus is elsewhere, e.g. on the settings window
        if (focused := next((viewer for viewer in self.visible_viewers if viewer.is_focused), None)) is not None:
            GlobalState().viewer = focused

    def resize_viewers(self, width: int, height: int):
        """Resizes the application window such that each viewer has the given size."""
        columns, rows = self.layout.value
        GlobalState().backend_window.resize_window(self.sidebar_width + columns * width, rows * height)

    def _render_splitter(self, x: float, display_width: float, height: float):
        """Renders the splitter at the given position, which changes the width of the settings window when dragged."""
        imgui.set_next_window_pos((x, 0))
        imgui.set_next_window_size((self.SPLITTER_WIDTH, height))
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar_.window_border_size, 0.0)
        with imgui_ctx.begin('Settings Splitter', flags=self.SPLITTER_FLAGS):
            imgui.pop_style_var(2)
            imgui.invisible_button('##splitter', (self.SPLITTER_WIDTH, height))
            hovered, active = imgui.is_item_hovered(), imgui.is_item_active()
            if hovered or active:
                imgui.set_mouse_cursor(imgui.MouseCursor_.resize_ew)
            if active:
                # Keep the splitter centered under the mouse
                mouse_x, offset = imgui.get_io().mouse_pos.x, 0.5 * self.SPLITTER_WIDTH
                if self.settings_position is SettingsPosition.RIGHT:
                    settings_width = display_width - mouse_x - offset
                else:
                    settings_width = mouse_x - offset
                max_width = display_width - self.SPLITTER_WIDTH - self.MIN_WIDTH
                PersistentState().settings_width = int(max(self.MIN_WIDTH, min(settings_width, max_width)))

            color = (imgui.Col_.separator_active if active else
                     imgui.Col_.separator_hovered if hovered else imgui.Col_.separator)
            imgui.get_window_draw_list().add_rect_filled(imgui.get_item_rect_min(), imgui.get_item_rect_max(),
                                                         imgui.get_color_u32(color))
