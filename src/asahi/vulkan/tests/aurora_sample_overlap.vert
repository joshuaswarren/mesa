#version 450
/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * One triangle covering the render target.
 */
void main()
{
   vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
   gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0);
}
