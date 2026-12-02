#version 450
layout(triangles, equal_spacing, point_mode) in;
layout(location = 0) out vec4 o;
void main()
{
   o = vec4(1.0);
   gl_Position = gl_in[0].gl_Position;
   gl_PointSize = 1.0;
}
