"""Components/ConfigSections/TilingSection.py: Viewer tiling configuration section for the config window."""

from dataclasses import dataclass

from imgui_bundle import imgui, icons_fontawesome_6 as fa

from ICGui.Components.HelpIndicator import help_indicator
from ICGui.State import PersistentState
from ICGui.State.Volatile import GlobalState
from ICGui.util.Enums import SettingsPosition, TilingLayout
from .Section import Section


@dataclass
class TilingSection(Section):
    name: str = 'Tiling'
    icon: str = fa.ICON_FA_TABLE_CELLS_LARGE
    always_open: bool = False
    default_open: bool = False

    def __post_init__(self):
        super().__post_init__()

    def _render(self):
        state = PersistentState()
        layout_label, position_label = 'Layout', 'Settings Side'
        # Align both button rows behind the wider label, keeping a gap on both sides of the longest one
        button_offset = max(imgui.calc_text_size(layout_label).x,
                            imgui.calc_text_size(position_label).x) + 2 * imgui.get_style().item_spacing.x

        imgui.text(layout_label)
        for i, layout in enumerate(TilingLayout):
            imgui.same_line(button_offset if i == 0 else 0.0)
            if self._layout_button(layout, layout.name == state.tiling_layout):
                state.tiling_layout = layout.name
            imgui.set_item_tooltip(layout.name.replace('_', ' ').title())
        help_indicator('The layout of the viewers. All viewers share the camera, but have their own output, '
                       'color map and overlay settings, which are edited for the last clicked viewer.')

        imgui.text(position_label)
        for i, position in enumerate(SettingsPosition):
            imgui.same_line(button_offset if i == 0 else 0.0)
            if self._position_button(position, position.name == state.settings_position):
                state.settings_position = position.name
            imgui.set_item_tooltip(f'Settings on the {position.name.title()}')
        help_indicator('The side of the application window taken up by the settings.')

        if imgui.button('Hide Settings'):
            GlobalState().tiling.config_window.set_open(False)
        help_indicator('Use the "Show Configuration Window" hotkey (F1 or C by default) to show the settings again.')

    @staticmethod
    def _layout_button(layout: TilingLayout, selected: bool) -> bool:
        """Renders a button showing a preview of the given layout and returns whether it was pressed."""
        columns, rows = layout.value
        height = imgui.get_frame_height()
        pressed = imgui.invisible_button(f'##{layout.name}', (1.6 * height, height))

        if selected:
            color = imgui.get_color_u32(imgui.Col_.button_active)
        elif imgui.is_item_hovered():
            color = imgui.get_color_u32(imgui.Col_.button_hovered)
        else:
            color = imgui.get_color_u32(imgui.Col_.button)
        draw_list = imgui.get_window_draw_list()
        p_min, p_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        gap = 1.0
        tile_width = (p_max.x - p_min.x + gap) / columns
        tile_height = (p_max.y - p_min.y + gap) / rows
        for column in range(columns):
            for row in range(rows):
                x, y = p_min.x + column * tile_width, p_min.y + row * tile_height
                draw_list.add_rect_filled((x, y), (x + tile_width - gap, y + tile_height - gap), color,
                                          imgui.get_style().frame_rounding)
        return pressed

    @staticmethod
    def _position_button(position: SettingsPosition, selected: bool) -> bool:
        """Renders a button previewing the settings window on the given side and returns whether it was pressed."""
        height = imgui.get_frame_height()
        pressed = imgui.invisible_button(f'##{position.name}', (1.6 * height, height))

        if selected:
            color = imgui.get_color_u32(imgui.Col_.button_active)
        elif imgui.is_item_hovered():
            color = imgui.get_color_u32(imgui.Col_.button_hovered)
        else:
            color = imgui.get_color_u32(imgui.Col_.button)
        draw_list = imgui.get_window_draw_list()
        p_min, p_max = imgui.get_item_rect_min(), imgui.get_item_rect_max()
        rounding = imgui.get_style().frame_rounding
        draw_list.add_rect_filled(p_min, p_max, color, rounding)

        # The settings bar takes up a third of the preview, rounded on the outer side only
        bar_width = (p_max.x - p_min.x) / 3.0
        if position is SettingsPosition.LEFT:
            x, corners = p_min.x, imgui.ImDrawFlags_.round_left
        else:
            x, corners = p_max.x - bar_width, imgui.ImDrawFlags_.round_right
        draw_list.add_rect_filled((x, p_min.y), (x + bar_width, p_max.y),
                                  imgui.get_color_u32(imgui.Col_.text), rounding, corners)
        return pressed
