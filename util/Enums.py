"""util/Enums.py: Enum definitions for various actions and states in the GUI."""

from enum import Enum, auto


class Action(Enum):
    """Enum for keyboard / mouse actions."""
    FORWARD = auto()
    BACKWARD = auto()
    LEFT = auto()
    RIGHT = auto()
    UP = auto()
    DOWN = auto()
    SCREENSHOT = auto()
    TILE_WINDOWS = auto()
    SPEED_UP = auto()
    SPEED_DOWN = auto()
    CYCLE_CAMERA_CONTROLS = auto()
    FULLSCREEN = auto()
    EXIT_FULLSCREEN = auto()
    CAPTURE_MOUSE = auto()
    CANCEL_MOUSE_CAPTURE = auto()
    ROTATE_VIEW = auto()
    PAN_VIEW = auto()
    ZOOM = auto()
    ANIMATE = auto()
    NEXT_POSE = auto()
    PREVIOUS_POSE = auto()
    NEXT_DATASET_SPLIT = auto()
    PREVIOUS_DATASET_SPLIT = auto()


class Modifier(Enum):
    """Enum for keyboard modifiers."""
    SHIFT = auto()
    CTRL = auto()
    ALT = auto()
    NONE = auto()


class TilingLayout(Enum):
    """Enum for viewer tiling layouts, values are (columns, rows)."""
    SINGLE = (1, 1)
    VERTICAL_SPLIT = (2, 1)
    GRID = (2, 2)

    @property
    def count(self) -> int:
        """Returns the number of viewers in this layout."""
        columns, rows = self.value
        return columns * rows

    def tile_size(self, width: float, height: float) -> tuple[int, int]:
        """Returns the size of one tile when an area of the given size is split by this layout."""
        columns, rows = self.value
        return max(1, int(width) // columns), max(1, int(height) // rows)

    def tile_offset(self, idx: int, tile_size: tuple[int, int]) -> tuple[int, int]:
        """Returns the position of the idx-th tile relative to the top left corner of the tiled area."""
        columns = self.value[0]
        return idx % columns * tile_size[0], idx // columns * tile_size[1]


class SettingsPosition(Enum):
    """Enum for the side of the application window taken up by the settings window."""
    LEFT = auto()
    RIGHT = auto()


class CallbackType(Enum):
    """Enum for GUI backend callback types."""
    RESIZE = auto()
