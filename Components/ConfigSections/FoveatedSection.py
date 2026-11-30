"""Components/ConfigSections/FoveatedSection.py: Foveation settings section for the config window."""

from dataclasses import dataclass
from typing import ClassVar

from imgui_bundle import imgui, imgui_ctx, icons_fontawesome_6 as fa

from ICGui.Components.BufferedInputs import buffered_input_int
from ICGui.Components.StyledToggle import styled_toggle
from .RendererSettingsSection import RendererSettingsSection
from ..HelpIndicator import help_indicator


@dataclass
class FoveatedSection(RendererSettingsSection):
    name: str = 'Foveated Rendering'
    icon: str = fa.ICON_FA_EYE
    always_open: bool = False
    default_open: bool = False

    CLAIMED_PREFIXES: ClassVar[tuple[str, ...]] = ('Renderer.FOVEATION_',)
    REQUIRED_KEY: ClassVar[str] = 'Renderer.FOVEATION_ENABLED'

    def _render_foveation_section(self):
        settings = self.settings
        changed, val = styled_toggle('Enable Foveation', settings['Renderer.FOVEATION_ENABLED'])
        if changed:
            self._set('Renderer.FOVEATION_ENABLED', val)
        if not settings['Renderer.FOVEATION_ENABLED']:
            return

        # Visibility Mask Selection
        if 'Renderer.FOVEATION_VISIBILITY_MASK_INDEX' in settings:
            changed, val = buffered_input_int('Visibility Mask Index', settings['Renderer.FOVEATION_VISIBILITY_MASK_INDEX'])
            help_indicator('Use the visibility mask from the visibility_masks subdirectory of the Method folder. '
                           'Generates a circular mask if index < 0 or no masks exist in the expected directory.')
            if changed:
                # Only allow non-negative integers and -1 (implies mask disabled)
                self._set('Renderer.FOVEATION_VISIBILITY_MASK_INDEX', max(val, -1))

    def _render_visualization_section(self):
        settings = self.settings
        if not settings['Renderer.FOVEATION_ENABLED']:
            return

        if 'Renderer.FOVEATION_VISUALIZE_TILE_GRID' in settings:
            changed, val = styled_toggle('Visualize Tile Grid', settings['Renderer.FOVEATION_VISUALIZE_TILE_GRID'])
            if changed:
                self._set('Renderer.FOVEATION_VISUALIZE_TILE_GRID', val)
        if 'Renderer.FOVEATION_VISUALIZE_GAZE' in settings:
            changed, val = styled_toggle('Visualize Gaze', settings['Renderer.FOVEATION_VISUALIZE_GAZE'])
            if changed:
                self._set('Renderer.FOVEATION_VISUALIZE_GAZE', val)
        if not settings.get('Renderer.FOVEATION_VISUALIZE_GAZE', False):
            return

        if 'Renderer.FOVEATION_VISUALIZATION_TYPE' in settings:
            changed, val = imgui.combo('Gaze Indicator', settings['Renderer.FOVEATION_VISUALIZATION_TYPE'],
                                       ['Circle', 'Square', 'Crosshair'])
            if changed:
                self._set('Renderer.FOVEATION_VISUALIZATION_TYPE', val)
        if 'Renderer.FOVEATION_VISUALIZATION_SIZE' in settings:
            changed, val = buffered_input_int('Gaze Indicator Size', settings['Renderer.FOVEATION_VISUALIZATION_SIZE'])
            if changed:
                self._set('Renderer.FOVEATION_VISUALIZATION_SIZE', max(val, 1))
        if 'Renderer.FOVEATION_VISUALIZATION_COLOR' in settings:
            changed, val = imgui.color_edit3('Gaze Indicator Color', settings['Renderer.FOVEATION_VISUALIZATION_COLOR'])
            if changed:
                self._set('Renderer.FOVEATION_VISUALIZATION_COLOR', val)

    def _render(self):
        with imgui_ctx.push_id('foveated_section'):
            self._render_foveation_section()
            self._render_visualization_section()
