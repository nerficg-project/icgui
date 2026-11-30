"""Components/ConfigSections/RendererSettingsSection.py: Base class for sections with custom widgets for renderer
settings."""

from dataclasses import dataclass
from typing import Any, ClassVar

from ICGui.State.Volatile import RendererSettingsState
from .Section import Section


@dataclass
class RendererSettingsSection(Section):
    """Section with custom widgets for renderer settings, which are hidden from the Advanced Settings section."""
    CLAIMED_PREFIXES: ClassVar[tuple[str, ...]] = ()  # e.g. ('Renderer.FOVEATION_',)
    REQUIRED_KEY: ClassVar[str] = ''  # The section is not rendered while the renderer does not advertise this key

    def __post_init__(self):
        super().__post_init__()
        RendererSettingsState().claimed += self.CLAIMED_PREFIXES

    @property
    def settings(self) -> dict[str, Any]:
        """Returns the latest renderer settings."""
        return RendererSettingsState().values

    @staticmethod
    def _set(key: str, value: Any):
        RendererSettingsState().set(key, value)

    def render(self):
        if self.REQUIRED_KEY not in self.settings:
            return
        super().render()
