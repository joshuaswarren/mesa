#pragma once
#include <stdint.h>
#include "compiler/shader_enums.h"

#define AGX_MESH_PRIMITIVE_PAGE_SLOT VARYING_SLOT_FACE

enum agx_mesh_export_fence {
   AGX_MESH_EXPORT_FENCE_INDICES,
   AGX_MESH_EXPORT_FENCE_VERTEX_BATCH,
};

/* The root field of a mesh shader whose API shared memory and outputs do not
 * fit threadgroup memory together (agx_mesh_spill_claim()): a pool of `slots`
 * slots of stride_B bytes, followed by one 32-bit lock word per slot, all
 * zero when no workgroup holds a slot. */
struct agx_mesh_spill_root {
   uint64_t pool;
   uint32_t slots;
   uint32_t stride_B;
};
