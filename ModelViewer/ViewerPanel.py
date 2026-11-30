"""ModelViewer/ViewerPanel.py: Imgui window showing the model output in a tile of the application window, with its own
output selection, color map and overlays."""

from dataclasses import dataclass, field
from typing import Any

from imgui_bundle import imgui, imgui_ctx

from ICGui.State.Volatile import CameraState, ColorMapState, GlobalState, ResolutionScaleState, ViewerOutputState
from .Viewer import ModelViewer


@dataclass(eq=False)
class ViewerPanel:
    """Imgui window showing the model output in a fixed tile. All viewers share the camera, whose resolution is the
    tile size. The config window edits the output, color map and overlays of the active (last focused) viewer."""
    # Viewers added by a layout change must not become the active viewer, hence no_focus_on_appearing
    WINDOW_FLAGS = (imgui.WindowFlags_.no_decoration | imgui.WindowFlags_.no_move | imgui.WindowFlags_.no_saved_settings
                    | imgui.WindowFlags_.no_focus_on_appearing)

    idx: int
    output: ViewerOutputState = field(init=False)
    color_map: ColorMapState = field(init=False, default_factory=ColorMapState)
    overlays_enabled: dict[str, bool] = field(init=False, default_factory=dict)
    model_viewer: ModelViewer = field(init=False, default_factory=ModelViewer)
    image_pos: tuple[float, float] = field(init=False, default=(0.0, 0.0))  # Screen position of the image
    is_hovered: bool = field(init=False, default=False)  # Whether the mouse was over this viewer in the last frame
    is_focused: bool = field(init=False, default=False)  # Whether this viewer had the imgui focus in the last frame

    _size: tuple[int, int] = field(init=False, default=(1, 1))
    _texture: imgui.ImTextureRef = field(init=False)

    def __post_init__(self):
        # The i-th viewer shows the i-th output of the renderer by default
        self.output = ViewerOutputState(default_idx=self.idx)
        self.model_viewer.initialize()
        self._texture = imgui.ImTextureRef(self.model_viewer.resolve_texture)

    def draw(self, frame: dict[str, Any]):
        """Draws the selected output of the given frame to the viewer textures."""
        if frame['type'] == 'render':
            self.output.update_output_choices(frame)
        # GT frames only contain the outputs available in the dataset, the others show the best available GT channel
        output = self.output.selected_output if self.output.selected_output in frame else next(k for k in ('rgb', 'alpha') if k in frame)

        self.color_map.update(frame[output])
        # Don't use resolution scaling for GT frames
        interpolate = frame['type'] == 'render' and ResolutionScaleState().adaptive
        self.model_viewer.draw(frame, output, self.color_map.dict, interpolate=interpolate,
                               extras=any(self.overlays_enabled.values()))

    def render(self, position: tuple[int, int], size: tuple[int, int]):
        """Renders the viewer window into the given tile."""
        self._size = size
        self.is_hovered = self.is_focused = False
        imgui.set_next_window_pos(position)
        imgui.set_next_window_size(size)
        imgui.push_style_var(imgui.StyleVar_.window_padding, (0.0, 0.0))
        imgui.push_style_var(imgui.StyleVar_.window_border_size, 0.0)
        with imgui_ctx.begin(f'Viewer {self.idx + 1}', flags=self.WINDOW_FLAGS) as (expanded, _):
            imgui.pop_style_var(2)
            if expanded:
                self._render()

    def _render(self):
        state = GlobalState()
        self.is_focused = imgui.is_window_focused()

        # The image is drawn behind an invisible button, which captures the mouse inputs for the camera controls
        imgui.invisible_button('##image', self._size,
                               imgui.ButtonFlags_.mouse_button_left | imgui.ButtonFlags_.mouse_button_right)
        self.image_pos = tuple(imgui.get_item_rect_min())
        draw_list = imgui.get_window_draw_list()
        # OpenGL textures start with the bottom row
        draw_list.add_image(self._texture, imgui.get_item_rect_min(), imgui.get_item_rect_max(), (0.0, 1.0), (1.0, 0.0))
        self.is_hovered = imgui.is_item_hovered()
        if imgui.is_item_active():
            # Keep keyboard camera controls working while dragging
            imgui.set_next_frame_want_capture_keyboard(False)

        # Outline the viewer edited by the config window
        if state.viewer is self and len(state.tiling.visible_viewers) > 1:
            window_pos, window_size = imgui.get_window_pos(), imgui.get_window_size()
            draw_list.add_rect(window_pos, (window_pos.x + window_size.x, window_pos.y + window_size.y),
                               imgui.get_color_u32(imgui.Col_.nav_cursor), thickness=2.0)

    def render_framebuffer(self):
        """Renders the model output and the enabled overlays to the texture shown by the viewer."""
        view = None if GlobalState().launch_config.synchronize_extras else CameraState().current_view
        self.model_viewer.render(self._size, self.overlays_enabled, view)
