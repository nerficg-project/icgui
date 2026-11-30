#version 450

layout(location=0) in vec3 vertex;
layout(location=1) in vec4 color;

out vec4 vertexColor;

void main() {
    // Vertex transformations done in geometry shader
    gl_Position = vec4(vertex, 1.0);
    vertexColor = color;
}
