"""ModelViewer/Overlays/TrajectoryFrustum.py: Camera frustum overlay showing trajectory keyframe and interpolated poses in the scene."""

import math
from ctypes import c_void_p
from enum import Enum
from typing import Any

import numpy as np
import OpenGL.GL as gl
from imgui_bundle import imgui
from OpenGL.arrays.vbo import VBO
from OpenGL.GL.shaders import ShaderProgram

from .Base import BaseOverlay
from Cameras.Equirectangular import EquirectangularCamera
from Cameras.Perspective import PerspectiveCamera
from Datasets.utils import View
from ICGui.Components.StyledToggle import styled_toggle
from ICGui.ModelViewer.Shaders import get_point_shader, get_frustum_shader, get_line_shader
from ICGui.ModelViewer.Shaders.ContextManagers import bind_shader_program, bind_textures, bind_vertex_buffer, bind_vertex_attributes
from ICGui.ModelViewer.Shaders.utils import fill_uniforms
from ICGui.State.Volatile import CameraState, GlobalState, OverlayState
from Logging import Logger


class InterpolatedFramesVisualization(Enum):
    NONE = 0
    FRUSTUMS = 1
    LINES = 2


class TrajectoryFrustums(BaseOverlay):
    """OpenGL component that renders trajectory frustums into the scene."""
    def __init__(self, initial_scale: float = 0.1):
        super().__init__()
        self._point_shader_program: ShaderProgram = get_point_shader()
        self._frustum_shader_program: ShaderProgram = get_frustum_shader()
        self._line_shader_program: ShaderProgram = get_line_shader()
        self._vao_location: int = gl.glGenVertexArrays(1)

        # Points and frustums of all poses share one buffer each. Interpolated poses come first, so that keyframes are
        # on top and they can be skipped when drawing, followed by the keyframes and the selected keyframes.
        self._point_vertices: VBO | None = None
        self._frustum_vertices: VBO | None = None
        self._frustum_indices: VBO | None = None
        self._path_vertices: VBO | None = None
        self._point_counts: tuple[int, int, int] = (0, 0, 0)
        self._frustum_counts: tuple[int, int, int] = (0, 0, 0)
        self._buffer_colors: np.ndarray | None = None  # Colors currently stored in the vertex buffers
        self._vis_version = -1  # Counter to identify changes in the visualization state

        # gl uniform functions don't accept their arguments as kwargs, so specify additional ones (e.g. transpose) in order
        self._uniform_locations: dict[str, dict[str, tuple[int, str, tuple]]] = {
            'point': {
                'view': (gl.glGetUniformLocation(self._point_shader_program, 'view'), 'mat4', (True, )),  # transpose=True
                'projection': (gl.glGetUniformLocation(self._point_shader_program, 'projection'), 'mat4', (True, )),  # transpose=True
                'pointSize': (gl.glGetUniformLocation(self._point_shader_program, 'pointSize'), 'float', tuple()),
                'viewportSize': (gl.glGetUniformLocation(self._point_shader_program, 'viewportSize'), 'vec2', tuple()),
                'near': (gl.glGetUniformLocation(self._point_shader_program, 'near'), 'float', tuple()),
                'far': (gl.glGetUniformLocation(self._point_shader_program, 'far'), 'float', tuple()),
            },
            'frustum': {
                'view': (gl.glGetUniformLocation(self._frustum_shader_program, 'viewMatrix'), 'mat4', (True,)),  # transpose=True
                'projection': (gl.glGetUniformLocation(self._frustum_shader_program, 'projectionMatrix'), 'mat4', (True,)),  # transpose=True
                'lineWidth': (gl.glGetUniformLocation(self._frustum_shader_program, 'lineWidth'), 'float', tuple()),
                'frustumScale': (gl.glGetUniformLocation(self._frustum_shader_program, 'frustumScale'), 'float', tuple()),
                'viewportSize': (gl.glGetUniformLocation(self._frustum_shader_program, 'viewportSize'), 'vec2', tuple()),
                'focalAspectScale': (gl.glGetUniformLocation(self._frustum_shader_program, 'focalAspectScale'), 'vec2', tuple()),
                'near': (gl.glGetUniformLocation(self._frustum_shader_program, 'near'), 'float', tuple()),
                'far': (gl.glGetUniformLocation(self._frustum_shader_program, 'far'), 'float', tuple()),
            },
            'line': {
                'view': (gl.glGetUniformLocation(self._line_shader_program, 'viewMatrix'), 'mat4', (True, )),  # transpose=True
                'projection': (gl.glGetUniformLocation(self._line_shader_program, 'projectionMatrix'), 'mat4', (True, )),  # transpose=True
                'lineWidth': (gl.glGetUniformLocation(self._line_shader_program, 'lineWidth'), 'float', tuple()),
                'frustumScale': (gl.glGetUniformLocation(self._line_shader_program, 'frustumScale'), 'float', tuple()),
                'viewportSize': (gl.glGetUniformLocation(self._line_shader_program, 'viewportSize'), 'vec2', tuple()),
                'focalAspectScale': (gl.glGetUniformLocation(self._line_shader_program, 'focalAspectScale'), 'vec2', tuple()),
                'near': (gl.glGetUniformLocation(self._line_shader_program, 'near'), 'float', tuple()),
                'far': (gl.glGetUniformLocation(self._line_shader_program, 'far'), 'float', tuple()),
            }
        }

        self._point_size: float = 0.005 * initial_scale
        self._frustum_line_width: float = 0.00125 * initial_scale
        self._frustum_scale: float = 0.1 * initial_scale
        self._interpolated_frames_vis = InterpolatedFramesVisualization.FRUSTUMS
        self._interpolated_line_width: float = 0.0005 * initial_scale
        self._color_keyframes = np.array([0.9, 0.9, 0.9, 1.0], dtype=np.float32)
        self._color_interpolated = np.array([0.6, 0.6, 0.8, 0.7], dtype=np.float32)
        self._highlight_color = np.array([1.0, 0.0, 0.0, 0.8], dtype=np.float32)
        self._highlight: bool = True

        self._warning_camera_type = None

    @property
    def name(self) -> str:
        """Returns the name of the extra"""
        return 'Trajectory Frustums'

    @property
    def help(self) -> str | None:
        return ('Renders camera frustums (and an optional trajectory path) for the current trajectory defined in the '
                '"Trajectory Renderer" section.')

    @staticmethod
    def _generate_frustum(poses: list[np.ndarray]) -> tuple[VBO, VBO]:
        # Each frustum is a rectangular pyramid: 5 vertices (camera center + 4 corners) and 8 edges
        model_transform = GlobalState().input_manager.control_scheme.model_transform

        # Put corner positions
        line_vertices = np.zeros((5 * len(poses), 4 + 16 + 4), dtype=np.float32)  # 4 for corner position, 16 for the c2w matrix, 4 for the color
        line_vertices[0::5, 0:4] = np.array([ 0,  0,  0, 1], dtype=np.float32)
        line_vertices[1::5, 0:4] = np.array([-1, -1, -1, 1], dtype=np.float32)
        line_vertices[2::5, 0:4] = np.array([-1,  1, -1, 1], dtype=np.float32)
        line_vertices[3::5, 0:4] = np.array([ 1, -1, -1, 1], dtype=np.float32)
        line_vertices[4::5, 0:4] = np.array([ 1,  1, -1, 1], dtype=np.float32)

        # Put edge indices (camera center to corners + between corners)
        indices = np.array([
            [0, 1],
            [0, 2],
            [0, 3],
            [0, 4],
            [1, 2],
            [2, 4],
            [4, 3],
            [3, 1],
        ], dtype=np.uint32).ravel()
        offsets = 5 * np.arange(len(poses), dtype=np.uint32)
        line_indices = (indices + offsets[:, None]).flatten()

        # Put c2w matrices
        for i, camera_pose in enumerate(poses):
            c2w = (model_transform @ camera_pose @ model_transform.T).T.ravel()
            line_vertices[i*5:(i+1)*5, 4:20] = c2w

        vertex_vbo = VBO(line_vertices, gl.GL_STATIC_DRAW)
        index_vbo = VBO(line_indices, target=gl.GL_ELEMENT_ARRAY_BUFFER)
        return vertex_vbo, index_vbo

    @staticmethod
    def _generate_trajectory_paths(frames: list[list[np.ndarray]], loop: bool) -> VBO | None:
        model_transform = GlobalState().input_manager.control_scheme.model_transform[:3, :3]
        poses = [pose for frame in frames for pose in frame]
        if len(poses) < 2:
            return None  # Not enough frames to form a trajectory
        if loop:
            poses.append(poses[0])  # Connect last frame to first frame for looping trajectory
        vertices = np.zeros((len(poses), 3 + 4), dtype=np.float32)
        vertices[:, :3] = np.stack(poses, axis=0)[..., :3, 3] @ model_transform.T
        return VBO(vertices, gl.GL_STATIC_DRAW)

    def _generate_trajectory_buffers(self) -> None:
        model_transform = GlobalState().input_manager.control_scheme.model_transform[:3, :3]
        overlay_data = OverlayState().additional_overlay_data.get(self.name, {})
        vis_version = overlay_data.get('_vis_version', -1)
        if vis_version <= self._vis_version:
            return  # No new data available, skip regeneration
        self._vis_version = vis_version

        keyframe_poses: list[np.ndarray] = overlay_data.get('keyframe_poses', [])
        selected_keyframe_poses: list[np.ndarray] = overlay_data.get('selected_keyframe_poses', [])
        interpolated_poses: list[list[np.ndarray]] = overlay_data.get('interpolated_poses', [])
        loop: bool = overlay_data.get('does_loop', False)

        # Each point consists of 6 vertices (to form a billboard quad), colors are filled in by _update_colors
        interpolated_point_poses = [pose for pose_set in interpolated_poses for pose in pose_set]
        point_poses = interpolated_point_poses + keyframe_poses + selected_keyframe_poses
        self._point_counts = (6 * len(interpolated_point_poses), 6 * len(keyframe_poses), 6 * len(selected_keyframe_poses))
        self._point_vertices = None
        if len(point_poses) > 0:
            # Get camera positions and transform to model space
            vertices = np.zeros((6 * len(point_poses), 3 + 4), dtype=np.float32)
            vertices[:, :3] = np.repeat(np.stack(point_poses, axis=0)[..., :3, 3] @ model_transform.T, repeats=6, axis=0)
            self._point_vertices = VBO(vertices, gl.GL_STATIC_DRAW)

        # Generate camera frustums
        interpolated_poses_flattened = [pose for pose_set in interpolated_poses for pose in pose_set[1:]] # Flatten, and remove first pose (which is the initial keyframe)
        frustum_poses = interpolated_poses_flattened + keyframe_poses + selected_keyframe_poses
        self._frustum_counts = (len(interpolated_poses_flattened), len(keyframe_poses), len(selected_keyframe_poses))
        self._frustum_vertices, self._frustum_indices = self._generate_frustum(frustum_poses) if len(frustum_poses) > 0 else (None, None)

        # Generate trajectory line strip
        self._path_vertices = self._generate_trajectory_paths(interpolated_poses, loop=loop)
        self._buffer_colors = None

    def _update_colors(self):
        """Writes the current colors to the vertex buffers if they changed."""
        selected_color = self._color_keyframes
        if self._highlight:
            # Alpha blend color with highlight color
            selected_color = (
                    self._highlight_color * self._highlight_color[3]
                    + self._color_keyframes * (1 - self._highlight_color[3])
            )
            selected_color[3] = self._highlight_color[3] + self._color_keyframes[3] * (1 - self._highlight_color[3])
        colors = np.stack([self._color_interpolated, self._color_keyframes, selected_color])

        if np.array_equal(colors, self._buffer_colors):
            return
        self._buffer_colors = colors
        if self._point_vertices is not None:
            self._point_vertices.data[:, 3:7] = np.repeat(colors, self._point_counts, axis=0)
            self._point_vertices.set_array(self._point_vertices.data)
        if self._frustum_vertices is not None:
            self._frustum_vertices.data[:, 20:24] = np.repeat(colors, [5 * count for count in self._frustum_counts], axis=0)
            self._frustum_vertices.set_array(self._frustum_vertices.data)
        if self._path_vertices is not None:
            self._path_vertices.data[:, 3:7] = self._color_interpolated
            self._path_vertices.set_array(self._path_vertices.data)

    def render_options(self):
        """Renders imgui inputs for the options of the extra."""
        # Point Size
        min_point_size, max_point_size = 1e-9, 0.1
        changed, point_size = imgui.drag_float(
            f'Point Size##{self.name}', self._point_size,
            v_speed=0.0001, v_min=min_point_size, v_max=max_point_size, format='%.5f',
        )
        if changed:
            self._point_size = max(min_point_size, min(point_size, max_point_size))

        # Line Width
        min_line_width, max_line_width = 1e-9, 0.1
        changed, line_width = imgui.drag_float(
            f'Frustum Line Width##{self.name}', self._frustum_line_width,
            v_speed=0.000025, v_min=min_line_width, v_max=max_line_width, format='%.5f',
        )
        if changed:
            self._frustum_line_width = max(min_line_width, min(line_width, max_line_width))

        # Frustum scaling factor
        min_frustum_scale, max_frustum_scale = 1e-9, 100.0
        changed, frustum_scale = imgui.drag_float(
            f'Frustum Scale##{self.name}', self._frustum_scale,
            v_speed=0.0001, v_min=min_frustum_scale, v_max=max_frustum_scale, format='%.5f',
        )
        if changed:
            self._frustum_scale = max(min_frustum_scale, min(frustum_scale, max_frustum_scale))

        # Interpolated frames visualization mode
        changed, vis_mode = imgui.combo(
            f'Interpolated Frames Visualization##{self.name}',
            self._interpolated_frames_vis.value,
            ['None', 'Frustums', 'Lines']
        )
        if changed:
            self._interpolated_frames_vis = InterpolatedFramesVisualization(vis_mode)

        if self._interpolated_frames_vis == InterpolatedFramesVisualization.LINES:
            changed, line_width = imgui.drag_float(
                f'Trajectory Line Width##{self.name}', self._interpolated_line_width,
                v_speed=0.000025, v_min=min_line_width, v_max=max_line_width, format='%.5f',
            )
            if changed:
                self._interpolated_line_width = max(min_line_width, min(line_width, max_line_width))

        # Color and highlight options
        changed, color = imgui.color_edit4(f'Keyframe Color##{self.name}', self._color_keyframes.tolist())
        if changed:
            self._color_keyframes = np.array(color, dtype=np.float32)

        if self._interpolated_frames_vis != InterpolatedFramesVisualization.NONE:
            label = (f'{"Interpolated Frustums" if self._interpolated_frames_vis == InterpolatedFramesVisualization.FRUSTUMS else "Trajectory Line"}'
                     f' Color##{self.name}')
            changed, color = imgui.color_edit4(label, self._color_interpolated.tolist())
            if changed:
                self._color_interpolated = np.array(color, dtype=np.float32)

        _, self._highlight = styled_toggle(f'Highlight Selected Keyframe##{self.name}', self._highlight)
        if self._highlight:
            changed, color = imgui.color_edit4(f'Highlight Color##{self.name}', self._highlight_color.tolist())
            if changed:
                self._highlight_color = np.array(color, dtype=np.float32)

    def _render_points(self, first: int, count: int, uniform_values: dict[str, Any], model_tex_locations: dict[str, int]):
        with (
            bind_shader_program(self._point_shader_program),
            bind_textures(model_tex_locations['depth'], model_tex_locations['alpha']),
            bind_vertex_buffer(self._vao_location, self._point_vertices),
            bind_vertex_attributes([3, 4], gl.GL_FLOAT, 28, [0, 12])
        ):
            fill_uniforms(self._uniform_locations['point'], uniform_values)
            gl.glDrawArrays(gl.GL_TRIANGLES, first, count)

    def _render_line_strip(self, uniform_values: dict[str, Any], model_tex_locations: dict[str, int]):
        with (
            bind_shader_program(self._line_shader_program),
            bind_textures(model_tex_locations['depth'], model_tex_locations['alpha']),
            bind_vertex_buffer(self._vao_location, self._path_vertices),
            bind_vertex_attributes([3, 4], gl.GL_FLOAT, 28, [0, 12])
        ):
            fill_uniforms(self._uniform_locations['line'], uniform_values)
            gl.glDrawArrays(gl.GL_LINE_STRIP, 0, len(self._path_vertices.data))

    def _render_frustum_lines(self, first: int, count: int, uniform_values: dict[str, Any], model_tex_locations: dict[str, int]):
        with (
            bind_shader_program(self._frustum_shader_program),
            bind_textures(model_tex_locations['depth'], model_tex_locations['alpha']),
            bind_vertex_buffer(self._vao_location, self._frustum_vertices, self._frustum_indices),
            bind_vertex_attributes([4, 4, 4, 4, 4, 4], gl.GL_FLOAT, 96, [0, 16, 32, 48, 64, 80])
        ):
            fill_uniforms(self._uniform_locations['frustum'], uniform_values)
            gl.glDrawElements(gl.GL_LINES, 16 * count, gl.GL_UNSIGNED_INT, c_void_p(16 * first * np.dtype(np.uint32).itemsize))

    def render(self, view: View, extra_params: dict[str, Any]):
        """Renders the extra into the scene."""
        # Regenerate buffers if trajectory has changed
        self._generate_trajectory_buffers()
        self._update_colors()

        # Set uniforms
        focal_aspect_scale = np.empty(2, dtype=np.float32)
        model_transform = GlobalState().input_manager.control_scheme.model_transform
        camera = CameraState().current_camera
        if isinstance(camera, PerspectiveCamera):
            focal_aspect_scale[0] = camera.center_x / camera.focal_x
            focal_aspect_scale[1] = camera.center_y / camera.focal_y
        elif isinstance(camera, EquirectangularCamera):
            focal_aspect_scale[:] = math.pi
        else:
            if camera.__class__.__name__ != self._warning_camera_type:
                self._warning_camera_type = camera.__class__.__name__
                Logger.log_warning(f'Frustum visualizations will break for any camera except PerspectiveCamera and EquirectangularCamera'
                                   f', got {camera.__class__.__name__}')
            focal_aspect_scale[:] = 1.0
        uniform_values = {
            'view': (model_transform @ view.w2c_numpy.astype(np.float32) @ model_transform.T).copy(order='C'),
            'projection': camera.get_projection_matrix(invert_z=True).cpu().numpy().astype(np.float32).copy(order='C'),
            'viewportSize': np.array(extra_params['viewportSize'], dtype=np.float32),
            'near': camera.near_plane,
            'far': camera.far_plane,
            'pointSize': self._point_size,
            'lineWidth': self._frustum_line_width,
            'frustumScale': self._frustum_scale,
            'focalAspectScale': focal_aspect_scale,
        }

        # Enable depth testing; this causes transparency artifacts especially due to us rendering lines as quads,
        # but is likely worth it to ensure better spatial understanding. Rendering order along with the choice of
        # depth function minimizes artifacts especially on important items such as keyframes.
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDepthFunc(gl.GL_LEQUAL)
        gl.glClear(gl.GL_DEPTH_BUFFER_BIT)

        # Render interpolated frames first, so that keyframes are on top
        if self._interpolated_frames_vis == InterpolatedFramesVisualization.LINES and self._path_vertices is not None:
            uniform_values['lineWidth'] = self._interpolated_line_width
            self._render_line_strip(uniform_values, extra_params['modelTextureLocations'])
            uniform_values['lineWidth'] = self._frustum_line_width

        # Render all points and frustums, the interpolated ones are only included in frustum visualization
        show_interpolated = self._interpolated_frames_vis == InterpolatedFramesVisualization.FRUSTUMS
        if self._point_vertices is not None:
            first = 0 if show_interpolated else self._point_counts[0]
            self._render_points(first, sum(self._point_counts) - first, uniform_values, extra_params['modelTextureLocations'])
        if self._frustum_vertices is not None:
            first = 0 if show_interpolated else self._frustum_counts[0]
            self._render_frustum_lines(first, sum(self._frustum_counts) - first, uniform_values, extra_params['modelTextureLocations'])

        gl.glDisable(gl.GL_DEPTH_TEST)
