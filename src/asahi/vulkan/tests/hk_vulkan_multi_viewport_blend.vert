#version 450
/* A full-screen triangle; the shader writes no viewport index. */
layout(push_constant) uniform PC { vec4 color; int viewport; } pc;
void main() {
   vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
   gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
