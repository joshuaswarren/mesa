#version 460
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(buffer_reference, std430) buffer Counter { uint n; };
layout(push_constant) uniform PC { uint64_t addr; } pc;
void main() { atomicAdd(Counter(pc.addr).n, 1u); }
