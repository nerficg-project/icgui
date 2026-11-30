"""ModelViewer/Overlays/CameraFrustum.py: Camera frustum overlay showing dataset poses in the scene."""

import math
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
from ICGui.ModelViewer.Shaders import get_point_shader, get_frustum_shader
from ICGui.ModelViewer.Shaders.ContextManagers import bind_shader_program, bind_textures, bind_vertex_buffer, bind_vertex_attributes
from ICGui.ModelViewer.Shaders.utils import fill_uniforms
from ICGui.State.Volatile import CameraState, GlobalState, TimeState
from Logging import Logger


class CameraFrustums(BaseOverlay):
    """OpenGL component that renders camera frustums into the scene."""
    _FRUSTUM_EDGES = np.array([0, 1, 0, 2, 0, 3, 0, 4, 1, 2, 2, 4, 4, 3, 3, 1])  # Center to corners + between corners

    def __init__(self, initial_scale: float = 0.1):
        super().__init__()
        self._point_shader_program: ShaderProgram = get_point_shader()
        self._point_vao_location: int = gl.glGenVertexArrays(1)
        self._line_shader_program: ShaderProgram = get_frustum_shader()
        self._line_vao_location: int = gl.glGenVertexArrays(1)

        self._num_poses: dict[str, int] = {}
        self._point_vertices_vbos: dict[str, VBO] = {}
        self._point_index_vbos: dict[str, VBO] = {}
        self._line_vertices_vbos: dict[str, VBO] = {}
        self._line_index_vbos: dict[str, VBO] = {}
        self._line_pose_indices: dict[str, np.ndarray] = {}  # Pose of each frustum, unsupported cameras are skipped
        self._pose_colors: dict[str, np.ndarray] = {}  # Colors currently stored in the vertex buffers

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
        self._line_width: float = 0.00125 * initial_scale
        self._frustum_scale: float = 0.1 * initial_scale
        self._color = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        self._highlight: bool = False
        self._highlight_color = np.array([1.0, 0.0, 0.0, 0.8], dtype=np.float32)

    @property
    def name(self) -> str:
        """Returns the name of the extra."""
        return 'Camera Frustums'

    @property
    def help(self) -> str | None:
        return ('Renders camera frustums for the currently selected dataset split into the scene. '
                'Only supports Perspective and Equirectangular camera rendering.')

    @staticmethod
    def _generate_camera_points(split: str) -> VBO:
        # Get model transform from input manager
        model_transform = GlobalState().input_manager.control_scheme.model_transform[:3, :3]

        # Get camera positions and transform to model space
        camera_poses = CameraState().dataset_poses[split]
        positions = np.stack([pose.position_numpy for pose in camera_poses], axis=0)
        transformed = (positions @ model_transform.T).astype(np.float32)

        # Each point consists of 6 vertices (to form a billboard quad), colors are filled in by _update_colors
        vertices = np.zeros((6 * len(transformed), 3 + 4), dtype=np.float32)
        vertices[:, :3] = np.repeat(transformed, repeats=6, axis=0)
        vbo = VBO(vertices, gl.GL_STATIC_DRAW)
        return vbo

    @staticmethod
    def _generate_camera_lines(split: str) -> tuple[VBO, np.ndarray]:
        camera_poses = CameraState().dataset_poses[split]
        line_vertices = []
        pose_indices = []
        warning_printed = False

        # Get model transform from input manager
        model_transform = GlobalState().input_manager.control_scheme.model_transform

        for i, camera_pose in enumerate(camera_poses):
            if isinstance(camera_pose.camera, PerspectiveCamera):
                x = camera_pose.camera.center_x / camera_pose.camera.focal_x
                y = camera_pose.camera.center_y / camera_pose.camera.focal_y
            elif isinstance(camera_pose.camera, EquirectangularCamera):
                x = y = math.pi
            else:
                if not warning_printed:
                    Logger.log_warning('Found unsupported camera in dataset, skipping rendering their frustums')
                    warning_printed = True
                continue

            c2w = (model_transform @ camera_pose.c2w_numpy @ model_transform.T).T.flatten()
            color = np.zeros(4, dtype=np.float32)  # Filled in by _update_colors
            vertices = [
                np.concatenate((np.array([ 0,  0,  0, 1], dtype=np.float32), c2w, color)),
                np.concatenate((np.array([-x, -y, -1, 1], dtype=np.float32), c2w, color)),
                np.concatenate((np.array([-x,  y, -1, 1], dtype=np.float32), c2w, color)),
                np.concatenate((np.array([ x, -y, -1, 1], dtype=np.float32), c2w, color)),
                np.concatenate((np.array([ x,  y, -1, 1], dtype=np.float32), c2w, color)),
            ]
            pose_indices.append(i)
            line_vertices.extend(vertices)

        vertices = np.array(line_vertices, dtype=np.float32).reshape(-1, 4 + 16 + 4)
        vertex_vbo = VBO(vertices, gl.GL_STATIC_DRAW)
        return vertex_vbo, np.array(pose_indices, dtype=np.int64)

    def _generate_camera_frustums(self, split: str):
        """Generates the vertices for the camera frustums."""
        self._num_poses[split] = len(CameraState().dataset_poses[split])
        self._point_vertices_vbos[split] = self._generate_camera_points(split)
        self._line_vertices_vbos[split], self._line_pose_indices[split] = self._generate_camera_lines(split)

    def _update_colors(self, split: str):
        """Writes the current per-pose colors to the vertex buffers if they changed, and orders the draws so that
        highlighted poses are on top, as cameras of different timesteps can share the same position."""
        colors = np.tile(self._color, (self._num_poses[split], 1))
        highlighted = np.zeros(self._num_poses[split], dtype=bool)
        if self._highlight:
            # Alpha blend color with highlight color
            highlight_color = (
                    self._highlight_color * self._highlight_color[3]
                    + self._color * (1 - self._highlight_color[3])
            )
            highlight_color[3] = self._highlight_color[3] + self._color[3] * (1 - self._highlight_color[3])
            highlighted[list(set(CameraState().closest_timestep_indices))] = True
            colors[highlighted] = highlight_color

        if split in self._pose_colors and np.array_equal(colors, self._pose_colors[split]):
            return
        self._pose_colors[split] = colors
        point_vertices, line_vertices = self._point_vertices_vbos[split], self._line_vertices_vbos[split]
        point_vertices.data[:, 3:7] = np.repeat(colors, repeats=6, axis=0)
        point_vertices.set_array(point_vertices.data)
        line_vertices.data[:, 20:24] = np.repeat(colors[self._line_pose_indices[split]], repeats=5, axis=0)
        line_vertices.set_array(line_vertices.data)

        point_order = np.argsort(highlighted, kind='stable')
        line_order = np.argsort(highlighted[self._line_pose_indices[split]], kind='stable')
        point_indices = (6 * point_order[:, None] + np.arange(6)).astype(np.uint32).flatten()
        line_indices = (5 * line_order[:, None] + self._FRUSTUM_EDGES).astype(np.uint32).flatten()
        self._point_index_vbos[split] = VBO(point_indices, target=gl.GL_ELEMENT_ARRAY_BUFFER)
        self._line_index_vbos[split] = VBO(line_indices, target=gl.GL_ELEMENT_ARRAY_BUFFER)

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
            f'Line Width##{self.name}', self._line_width,
            v_speed=0.000025, v_min=min_line_width, v_max=max_line_width, format='%.5f',
        )
        if changed:
            self._line_width = max(min_line_width, min(line_width, max_line_width))

        # Frustum scaling factor
        min_frustum_scale, max_frustum_scale = 1e-9, 100.0
        changed, frustum_scale = imgui.drag_float(
            f'Frustum Scale##{self.name}', self._frustum_scale,
            v_speed=0.0001, v_min=min_frustum_scale, v_max=max_frustum_scale, format='%.5f',
        )
        if changed:
            self._frustum_scale = max(min_frustum_scale, min(frustum_scale, max_frustum_scale))

        # Color and highlight options
        changed, color = imgui.color_edit4(f'Color##{self.name}', self._color.tolist())
        if changed:
            self._color = np.array(color, dtype=np.float32)

        # Only show highlight options if dynamic is enabled or if the option is already enabled for some other reason
        if self._highlight or not TimeState().disabled:
            _, self._highlight = styled_toggle(f'Highlight Closest Timestep##{self.name}', self._highlight)
            if self._highlight:
                changed, color = imgui.color_edit4(f'Highlight Color##{self.name}', self._highlight_color.tolist())
                if changed:
                    self._highlight_color = np.array(color, dtype=np.float32)

    def _render_points(self, split: str, uniform_values: dict[str, Any], model_tex_locations: dict[str, int]):
        with (
            bind_shader_program(self._point_shader_program),
            bind_textures(model_tex_locations['depth'], model_tex_locations['alpha']),
            bind_vertex_buffer(self._point_vao_location, self._point_vertices_vbos[split], self._point_index_vbos[split]),
            bind_vertex_attributes([3, 4], gl.GL_FLOAT, 28, [0, 12])
        ):
            fill_uniforms(self._uniform_locations['point'], uniform_values)
            gl.glDrawElements(gl.GL_TRIANGLES, 6 * self._num_poses[split], gl.GL_UNSIGNED_INT, None)

    def _render_lines(self, split: str, uniform_values: dict[str, Any], model_tex_locations: dict[str, int]):
        with (
            bind_shader_program(self._line_shader_program),
            bind_textures(model_tex_locations['depth'], model_tex_locations['alpha']),
            bind_vertex_buffer(self._line_vao_location, self._line_vertices_vbos[split], self._line_index_vbos[split]),
            bind_vertex_attributes([4, 4, 4, 4, 4, 4], gl.GL_FLOAT, 96, [0, 16, 32, 48, 64, 80])
        ):
            fill_uniforms(self._uniform_locations['line'], uniform_values)
            gl.glDrawElements(gl.GL_LINES, 8 * 2 * len(self._line_pose_indices[split]), gl.GL_UNSIGNED_INT, None)

    def render(self, view: View, extra_params: dict[str, Any]):
        """Renders the extra into the scene."""
        split = CameraState().dataset_split
        if split is None:
            return

        camera = view.camera
        if not isinstance(camera, PerspectiveCamera):
            Logger.log_warning(f'Camera frustums can only be rendered with a PerspectiveCamera, got {type(camera)}')
            return

        # Get model transform from input manager
        model_transform = GlobalState().input_manager.control_scheme.model_transform

        # Generate camera frustums if not already generated
        if split not in self._point_vertices_vbos:
            self._generate_camera_frustums(split)

        self._update_colors(split)

        # Set uniforms
        uniform_values = {
            'view': (model_transform @ view.w2c_numpy.astype(np.float32) @ model_transform.T).copy(order='C'),
            # TODO: Make a get_projection_matrix_numpy function to avoid unnecessary GPU up/download
            'projection': camera.get_projection_matrix(invert_z=True).cpu().numpy().astype(np.float32).copy(order='C'),
            'viewportSize': np.array(extra_params['viewportSize'], dtype=np.float32),
            'near': camera.near_plane,
            'far': camera.far_plane,
            'pointSize': self._point_size,
            'lineWidth': self._line_width,
            'frustumScale': self._frustum_scale,
            'focalAspectScale': np.array([1.0, 1.0], dtype=np.float32),  # Scaling baked into vertices
        }

        self._render_points(split, uniform_values, extra_params['modelTextureLocations'])
        self._render_lines(split, uniform_values, extra_params['modelTextureLocations'])
