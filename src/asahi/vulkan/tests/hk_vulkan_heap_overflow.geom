#version 450
layout(points) in;
layout(points, max_vertices = 1) out;
layout(location = 0) in vec4 v[];
layout(location = 0) out vec4 o;
void main()
{
   o = v[0];
   gl_Position = gl_in[0].gl_Position;
   gl_PointSize = 1.0;
   EmitVertex();
}
