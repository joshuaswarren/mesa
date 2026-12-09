#version 450
/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * See aurora_sample_overlap.c. 24 texture samples issued back to back, then
 * checked one by one. Sample i reads binding i % 16 at one texel chosen by a
 * hash of the pixel, and the shader recomputes what that texel holds.
 * Output: x = one bit per wrong sample, y = the bytes the first wrong sample
 * (in check order) returned.
 */

/* 0 = textureLod(.., 0.0), 1 = texture(), 2 = textureGrad(). */
layout(constant_id = 0) const uint KIND = 0u;
/* Check the results in reverse issue order. */
layout(constant_id = 1) const bool REV = false;

layout(location = 0) out uvec2 o;
layout(set = 0, binding = 0) uniform sampler2D tex[16];
layout(push_constant) uniform PC {
   /* slow: bindings holding the large texture. plain: of those, the ones
    * holding the constant-colour texture. bigm, smallm: texture size - 1. */
   uint seed, slow, plain, bigm, smallm, inject;
} pc;

uint hash(uint x)
{
   x ^= x >> 16;
   x *= 0x7feb352du;
   x ^= x >> 15;
   x *= 0x846ca68bu;
   x ^= x >> 16;
   return x;
}

/* One texel of binding `bind` for sample i, and the size of a texel. */
uvec2 texel(uint i, uint bind, uint hb, out float r)
{
   uint h = hash(hb + i * 0x85ebca6bu + 1u);
   uint m = ((pc.slow >> bind) & 1u) != 0u ? pc.bigm : pc.smallm;
   r = 1.0 / float(m + 1u);
   return uvec2(h & m, (h >> 16) & m);
}

vec4 fetch(sampler2D t, vec2 uv, float r)
{
   if (KIND == 0u)
      return textureLod(t, uv, 0.0);
   else if (KIND == 1u)
      return texture(t, uv);
   else
      return textureGrad(t, uv, vec2(16.0 * r, 0.0), vec2(0.0, r));
}

/* A position-coded texel holds its x and y and its binding. A plain texture
 * holds one colour and its binding, read through a linear filter, so it may
 * be one step off, and only the binding tells its samples apart. */
void check(vec4 s, uvec2 t, uint bind, uint i, inout uint err, inout uint got)
{
   uvec4 g = uvec4(s * 255.0 + 0.5);
   bool c = (((pc.slow & pc.plain) >> bind) & 1u) != 0u;
   uvec4 e = c ? uvec4(37u, 91u, 173u, 4u + 8u * bind)
               : uvec4(t.x & 255u,
                       ((t.x >> 8) & 15u) | (((t.y >> 8) & 15u) << 4),
                       t.y & 255u, 4u + 8u * bind);
   ivec4 d = abs(ivec4(g) - ivec4(e));
   bool bad = any(greaterThan(d, ivec4(c ? 1 : 0)));
   /* Selects, not branches: nothing but the samples' own results may make
    * the shader wait. */
   got = (bad && err == 0u)
            ? (g.x | (g.y << 8) | (g.z << 16) | (g.w << 24)) : got;
   err |= bad ? (1u << i) : 0u;
}

/* glslang pastes identifiers only, so sample i is named by the suffix _i:
 * texel t##n of binding k##n, at coordinate uv##n, result s##n. */
#define COORD(n, i, bind)                                                     \
   const uint k##n = uint(bind);                                              \
   float r##n;                                                                \
   uvec2 t##n = texel(uint(i), k##n, hb, r##n);                               \
   vec2 uv##n = (vec2(t##n) + 0.5) * r##n;

#define SAMPLE(n) vec4 s##n = fetch(tex[k##n], uv##n, r##n);

/* Check sample f, or sample r when REV. */
#define CHECK(f, fi, r, ri)                                                   \
   check(REV ? s##r : s##f, REV ? t##r : t##f, REV ? k##r : k##f,             \
         REV ? uint(ri) : uint(fi), err, got);

void main()
{
   uvec2 px = uvec2(gl_FragCoord.xy);
   uint hb = hash(px.x + px.y * 8192u + pc.seed * 0x9e3779b9u);

   /* Every coordinate first, so that nothing separates the samples. */
   COORD(_0, 0, 0) COORD(_1, 1, 1) COORD(_2, 2, 2)
   COORD(_3, 3, 3) COORD(_4, 4, 4) COORD(_5, 5, 5)
   COORD(_6, 6, 6) COORD(_7, 7, 7) COORD(_8, 8, 8)
   COORD(_9, 9, 9) COORD(_10, 10, 10) COORD(_11, 11, 11)
   COORD(_12, 12, 12) COORD(_13, 13, 13) COORD(_14, 14, 14)
   COORD(_15, 15, 15) COORD(_16, 16, 0) COORD(_17, 17, 1)
   COORD(_18, 18, 2) COORD(_19, 19, 3) COORD(_20, 20, 4)
   COORD(_21, 21, 5) COORD(_22, 22, 6) COORD(_23, 23, 7)

   SAMPLE(_0) SAMPLE(_1) SAMPLE(_2) SAMPLE(_3) SAMPLE(_4) SAMPLE(_5)
   SAMPLE(_6) SAMPLE(_7) SAMPLE(_8) SAMPLE(_9) SAMPLE(_10) SAMPLE(_11)
   SAMPLE(_12) SAMPLE(_13) SAMPLE(_14) SAMPLE(_15) SAMPLE(_16) SAMPLE(_17)
   SAMPLE(_18) SAMPLE(_19) SAMPLE(_20) SAMPLE(_21) SAMPLE(_22) SAMPLE(_23)

   uint err = 0u, got = 0u;
   CHECK(_0, 0, _23, 23) CHECK(_1, 1, _22, 22)
   CHECK(_2, 2, _21, 21) CHECK(_3, 3, _20, 20)
   CHECK(_4, 4, _19, 19) CHECK(_5, 5, _18, 18)
   CHECK(_6, 6, _17, 17) CHECK(_7, 7, _16, 16)
   CHECK(_8, 8, _15, 15) CHECK(_9, 9, _14, 14)
   CHECK(_10, 10, _13, 13) CHECK(_11, 11, _12, 12)
   CHECK(_12, 12, _11, 11) CHECK(_13, 13, _10, 10)
   CHECK(_14, 14, _9, 9) CHECK(_15, 15, _8, 8)
   CHECK(_16, 16, _7, 7) CHECK(_17, 17, _6, 6)
   CHECK(_18, 18, _5, 5) CHECK(_19, 19, _4, 4)
   CHECK(_20, 20, _3, 3) CHECK(_21, 21, _2, 2)
   CHECK(_22, 22, _1, 1) CHECK(_23, 23, _0, 0)

   /* Detector self-check: report one pixel as wrong on request. */
   err |= (pc.inject != 0u && px.x == 7u && px.y == 5u) ? 1u : 0u;
   o = uvec2(err, got);
}
