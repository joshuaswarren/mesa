#version 450
layout(location = 0) out vec4 v;
void main()
{
   v = vec4(float(gl_VertexIndex));
   gl_Position = vec4(0.0, 0.0, 0.0, 1.0);
   gl_PointSize = 1.0;
}
