/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT */
#include "agx_nir_m5_mesh.h"
#include "compiler/nir/nir_builder.h"
#include "compiler/nir/nir_control_flow.h"
#include "util/u_math.h"
#include <string.h>
#define M5_REFUSE() return false

struct mesh_layout {
   unsigned output_base, primitive_count, vertex_count, position;
   unsigned prim_vertices;
   unsigned plane_stride, planes, bytes;
   /* One byte per primitive: nonzero when gl_CullPrimitiveEXT is set. */
   unsigned cull;
   /* One byte per vertex: the vertex ends a line drawn toward +y. */
   unsigned line_marks;
   /* One word per primitive in threadgroup memory: the layer in the low
    * half, the viewport in the high half, as the exported layer/viewport
    * vertex word packs them. 0 when the shader writes neither, or when the
    * words do not fit threadgroup memory: the export then reads the record. */
   unsigned lv_words, lv_bytes;
   const struct agx_m5_mesh_varyings *varyings;
   /* The workgroup's slot while the arena is in device memory. */
   const struct agx_mesh_spill *spill;
   /* An arena too large for threadgroup memory even without API shared
    * memory leaves the user-word planes [split_first, split_first +
    * split_count) in its slot after the API body: the export stages each
    * 32-vertex batch of them in the window at split_window. The planes after
    * the run, and everything after the arena, sit split_count planes lower in
    * threadgroup memory than in the slot (arena_offset()). */
   unsigned split_first, split_count, split_window;
};

/* The per-primitive storage address reaches the fragment stage in two flat
 * words of AGX_MESH_PRIMITIVE_PAGE_SLOT: its low and high halves. */
#define PAGE_CARRIER_WORDS 2

static unsigned
prim_vertices(const nir_shader *s)
{
   switch (s->info.mesh.primitive_type) {
   case MESA_PRIM_POINTS:
      return 1;
   case MESA_PRIM_LINES:
      return 2;
   case MESA_PRIM_TRIANGLES:
      return 3;
   default:
      return 0;
   }
}

static struct mesh_layout
mesh_layout(const nir_shader *s, const struct agx_m5_mesh_varyings *varyings,
            unsigned base)
{




   const unsigned count = ALIGN_POT(prim_vertices(s) * s->info.mesh.max_primitives_out, 16);
   const unsigned position = count + 16;
   const unsigned stride = ALIGN_POT(s->info.mesh.max_vertices_out, 4) * 4;
   return (struct mesh_layout) {
      .prim_vertices = prim_vertices(s),
      .output_base = base, .primitive_count = base + count,
      .vertex_count = base + count + 4, .position = base + position,
      .plane_stride = stride, .planes = varyings->size,
      .bytes = ALIGN_POT(position + varyings->size * stride, 64),
      .varyings = varyings,
   };
}

static unsigned
vertex_output_slot(nir_intrinsic_instr *i)
{
   return nir_intrinsic_io_semantics(i).location + nir_src_as_uint(i->src[2]);
}

/* Threadgroup address of a plane after the API body. */
static unsigned
arena_offset(const struct mesh_layout *layout, unsigned plane)
{
   assert(plane < layout->split_first ||
          plane >= layout->split_first + layout->split_count);
   if (layout->split_count && plane >= layout->split_first)
      plane -= layout->split_count;
   return layout->position + layout->plane_stride * plane;
}


static unsigned
first_plane(const struct agx_m5_mesh_varyings *varyings, unsigned slot)
{
   return slot == VARYING_SLOT_POS ? 0 : varyings->first[slot];
}

static nir_def *
widen_output(nir_builder *b, nir_intrinsic_instr *i, nir_def *value)
{
   


   if (value->bit_size == 32)
      return value;
   nir_alu_type type = nir_alu_type_get_base_type(nir_intrinsic_src_type(i));
   return nir_convert_to_bit_size(b, value, type, 32);
}

static nir_def *
spill_root(nir_builder *b, unsigned bit_size, unsigned offset_B)
{
   return nir_load_global_constant(b, 1, bit_size,
      nir_iadd_imm(b, nir_load_root_agx(b), offset_B),
      .align_mul = bit_size / 8, .access = ACCESS_CAN_SPECULATE);
}

/* API shared memory and the output arena may each fill threadgroup memory,
 * so a shader using both keeps its arena in device memory until the API body
 * ends: in a slot of the pool at root_B (struct agx_mesh_spill_root), which
 * holds a slot for every workgroup the GPU runs at once. Invocation 0 claims
 * a free slot and hands its index to the others through the threadgroup word
 * at word_B. A workgroup frees its slot when its API body ends, or with an
 * arena split for the export (mesh_layout::split_count) when its export
 * ends. The export's UVB allocation can wait for other workgroups, so a
 * split workgroup may wait while it holds its slot: the pool must have a
 * slot for every mesh workgroup the GPU runs at once, so that no claim ever
 * waits (with 8 slots, split shaders deadlocked the M4 Pro). Emitted at the
 * top level, before the API body. */
void
agx_mesh_spill_claim(nir_builder *b, unsigned root_B, unsigned word_B,
                     struct agx_mesh_spill *spill)
{
   nir_def *pool = spill_root(b, 64, root_B);
   nir_def *slots = spill_root(b, 32, root_B + 8);
   nir_def *stride = spill_root(b, 32, root_B + 12);
   nir_def *locks = nir_iadd(b, pool, nir_u2u64(b, nir_imul(b, slots, stride)));
   nir_variable *slot = nir_local_variable_create(b->impl, glsl_uint_type(), "spill_slot");
   nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
   {
      /* Start apart from the other workgroups of the draw. */
      nir_def *id = nir_load_workgroup_id(b);
      nir_store_var(b, slot, nir_umod(b, nir_iadd(b, nir_channel(b, id, 0),
         nir_iadd(b, nir_channel(b, id, 1), nir_channel(b, id, 2))), slots), 1);
      nir_push_loop(b);
      {
         nir_def *i = nir_load_var(b, slot);
         nir_def *held = nir_global_atomic(b, 32,
            nir_iadd(b, locks, nir_u2u64(b, nir_imul_imm(b, i, 4))),
            nir_imm_int(b, 1), .atomic_op = nir_atomic_op_xchg);
         nir_break_if(b, nir_ieq_imm(b, held, 0));
         nir_def *next = nir_iadd_imm(b, i, 1);
         nir_store_var(b, slot, nir_bcsel(b, nir_uge(b, next, slots),
                                          nir_imm_int(b, 0), next), 1);
      }
      nir_pop_loop(b, NULL);
      nir_store_shared(b, nir_load_var(b, slot), nir_imm_int(b, word_B),
                       .write_mask = 1, .align_mul = 4);
   }
   nir_pop_if(b, NULL);
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared);
   nir_def *i = nir_load_shared(b, 1, 32, nir_imm_int(b, word_B), .align_mul = 4);
   spill->base = nir_iadd(b, pool, nir_u2u64(b, nir_imul(b, i, stride)));
   spill->lock = nir_iadd(b, locks, nir_u2u64(b, nir_imul_imm(b, i, 4)));
}

/* Store to the output arena: the workgroup's slot while it spills, else
 * threadgroup memory. Slot memory passes between workgroups on different
 * cores, whose L1 caches do not see each other's stores: every slot access
 * is coherent. */
void
agx_mesh_spill_store(nir_builder *b, const struct agx_mesh_spill *spill,
                     nir_def *value, nir_def *offset, unsigned align)
{
   if (spill && spill->base)
      nir_store_global(b, value, nir_iadd(b, spill->base, nir_u2u64(b, offset)),
                       .write_mask = 1, .align_mul = align,
                       .access = ACCESS_COHERENT);
   else
      nir_store_shared(b, value, offset, .write_mask = 1, .align_mul = align);
}

/* Free the workgroup's slot: invocation 0, once nothing reads it any more. */
static void
agx_mesh_spill_release(nir_builder *b, const struct agx_mesh_spill *spill)
{
   nir_push_if(b, nir_ieq_imm(b, nir_load_local_invocation_index(b), 0));
   nir_global_atomic(b, 32, spill->lock, nir_imm_int(b, 0),
                     .atomic_op = nir_atomic_op_xchg);
   nir_pop_if(b, NULL);
}

/* After the API body (its shared memory is dead): copy the arena ranges the
 * body wrote, {from, end, to} 16-byte aligned, from the slot to threadgroup
 * memory, then free the slot unless the export still reads it. Emitted at
 * the top level. */
void
agx_mesh_spill_return(nir_builder *b, const struct agx_mesh_spill *spill,
                      unsigned lanes, const unsigned (*ranges)[3],
                      unsigned count, bool release)
{
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared | nir_var_mem_global);
   nir_variable *at = nir_local_variable_create(b->impl, glsl_uint_type(), "spill_at");
   for (unsigned r = 0; r < count; ++r) {
      assert(ranges[r][0] % 16 == 0 && ranges[r][1] % 16 == 0 &&
             ranges[r][2] % 16 == 0 && ranges[r][2] <= ranges[r][0]);
      nir_store_var(b, at, nir_iadd_imm(b, nir_imul_imm(b,
         nir_load_local_invocation_index(b), 16), ranges[r][0]), 1);
      nir_push_loop(b);
      {
         nir_def *offset = nir_load_var(b, at);
         nir_break_if(b, nir_uge(b, offset, nir_imm_int(b, ranges[r][1])));
         nir_store_shared(b, nir_load_global(b, 4, 32,
            nir_iadd(b, spill->base, nir_u2u64(b, offset)), .align_mul = 16,
            .access = ACCESS_COHERENT),
            nir_iadd_imm(b, offset, (int)ranges[r][2] - (int)ranges[r][0]),
            .align_mul = 16);
         nir_store_var(b, at, nir_iadd_imm(b, offset, 16 * lanes), 1);
      }
      nir_pop_loop(b, NULL);
   }
   nir_barrier(b, .execution_scope = SCOPE_WORKGROUP,
               .memory_scope = SCOPE_WORKGROUP,
               .memory_semantics = NIR_MEMORY_ACQ_REL,
               .memory_modes = nir_var_mem_shared | nir_var_mem_global);
   if (release)
      agx_mesh_spill_release(b, spill);
}

static bool
lower(nir_builder *b,nir_intrinsic_instr *i,void *data)
{
   const struct mesh_layout *layout = data;
   const unsigned output_base = layout->output_base;
   switch(i->intrinsic) {
   case nir_intrinsic_store_per_vertex_output: {
      b->cursor=nir_before_instr(&i->instr);
      nir_def *element=nir_imul_imm(b,i->src[1].ssa,4);
      const unsigned slot=vertex_output_slot(i);
      if (slot == VARYING_SLOT_LAYER) {
         /* A workgroup-uniform layer (vertex_layer): the vertex's own layer
          * word, layer low, viewport 0 high, as the export packs it. */
         nir_def *layer = nir_umin(b, nir_u2u32(b, i->src[0].ssa),
                                   nir_imm_int(b, 0xffff));
         agx_mesh_spill_store(b, layout->spill, layer, nir_iadd_imm(b, element,
            layout->position + layout->plane_stride * layout->varyings->lv_first), 4);
         break;
      }
      if (slot != VARYING_SLOT_POS && !layout->varyings->components[slot])
         break;
      const unsigned first=first_plane(layout->varyings,slot);
      unsigned component=nir_intrinsic_component(i);
      nir_def *value=widen_output(b,i,i->src[0].ssa);
      u_foreach_bit(c,nir_intrinsic_write_mask(i)) {
         nir_def *address=nir_iadd_imm(b,element,
            layout->position+layout->plane_stride*(first+component+c));
         agx_mesh_spill_store(b, layout->spill, nir_channel(b, value, c), address, 4);
         if (slot == VARYING_SLOT_CLIP_DIST0 || slot == VARYING_SLOT_CLIP_DIST1) {
            const unsigned clip = 4 * (slot - VARYING_SLOT_CLIP_DIST0) + component + c;
            if (clip < layout->varyings->clip_count) {
               agx_mesh_spill_store(b, layout->spill, nir_channel(b, value, c),
                  nir_iadd_imm(b, element, layout->position + layout->plane_stride *
                                              (layout->varyings->clip_first + clip)), 4);
            }
         }
      }
      break;
   }
   case nir_intrinsic_store_per_primitive_output: {
      b->cursor=nir_before_instr(&i->instr);
      const unsigned slot = vertex_output_slot(i);
      if (slot == VARYING_SLOT_CULL_PRIMITIVE) {
         nir_def *value = i->src[0].ssa;
         nir_def *culled = value->bit_size == 1 ? value : nir_ine_imm(b, value, 0);
         agx_mesh_spill_store(b, layout->spill, nir_b2i8(b, culled),
            nir_iadd_imm(b, i->src[1].ssa, layout->cull), 1);
         break;
      }
      if (slot != VARYING_SLOT_PRIMITIVE_INDICES) {
         nir_def *storage = nir_pack_64_2x32(b, nir_load_mesh_primitive_storage_agx(b));
         nir_def *offset = nir_imul_imm(b, nir_u2u64(b, i->src[1].ssa),
                                      layout->varyings->primitive_stride_B);
         nir_def *value = widen_output(b, i, i->src[0].ssa);
         u_foreach_bit(c, nir_intrinsic_write_mask(i)) {
            nir_def *address = nir_iadd_imm(b, nir_iadd(b, storage, offset),
               4 * (layout->varyings->primitive_first[slot] +
                    nir_intrinsic_component(i) + c));
            nir_store_global(b, nir_channel(b, value, c), address,
                             .write_mask = 1, .align_mul = 4);
            if (layout->lv_words && nir_intrinsic_component(i) + c == 0 &&
                (slot == VARYING_SLOT_LAYER || slot == VARYING_SLOT_VIEWPORT)) {
               agx_mesh_spill_store(b, layout->spill, nir_u2u16(b, nir_channel(b, value, c)),
                  nir_iadd_imm(b, nir_imul_imm(b, i->src[1].ssa, 4),
                     layout->lv_words + (slot == VARYING_SLOT_VIEWPORT ? 2 : 0)), 2);
            }
         }
         break;
      }
      nir_def *element=nir_imul_imm(b,i->src[1].ssa,layout->prim_vertices);
      unsigned component=nir_intrinsic_component(i);
      u_foreach_bit(c,nir_intrinsic_write_mask(i)) {
         nir_def *index=nir_channel(b,i->src[0].ssa,c);
         


         nir_def *packed=nir_u2u8(b,index);
         agx_mesh_spill_store(b, layout->spill, packed,
            nir_iadd_imm(b, element, output_base + component + c), 1);
      }
      break;
   }
   case nir_intrinsic_set_vertex_and_primitive_count: {
      b->cursor=nir_before_instr(&i->instr);
      nir_push_if(b,nir_ieq_imm(b,nir_load_local_invocation_index(b),0));
      agx_mesh_spill_store(b, layout->spill, nir_u2u16(b, i->src[1].ssa),
                           nir_imm_int(b, layout->primitive_count), 2);
      agx_mesh_spill_store(b, layout->spill, nir_u2u16(b, i->src[0].ssa),
                           nir_imm_int(b, layout->vertex_count), 2);
      nir_pop_if(b,NULL);
      break;
   }
   default:M5_REFUSE();
   }
   nir_instr_remove(&i->instr);
   return true;
}

#define USER_VARYINGS BITFIELD64_RANGE(VARYING_SLOT_VAR0, 32)
#define MESH_CLIP_SLOTS (VARYING_BIT_CLIP_DIST0 | VARYING_BIT_CLIP_DIST1)
#define PRIMITIVE_SLOTS (USER_VARYINGS | VARYING_BIT_PRIMITIVE_ID | \
                         VARYING_BIT_LAYER | VARYING_BIT_VIEWPORT)

void
agx_gen1_mesh_record_layout(struct agx_m5_mesh_varyings *varyings)
{
   unsigned record = 0;
   for (unsigned slot = 0; slot < 64; ++slot) {
      if (!varyings->primitive_comps[slot])
         continue;
      varyings->primitive_first[slot] = record;
      record += varyings->primitive_comps[slot];
   }
   varyings->primitive_components = varyings->primitive_comps[VARYING_SLOT_VAR0];
   varyings->primitive_stride_B = 4 * record;
}

bool
agx_gen1_mesh_gather_varyings(const nir_shader *s,
                            struct agx_m5_mesh_varyings *varyings)
{
   memset(varyings, 0, sizeof(*varyings));
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(in, block) {
            if (in->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(in);
            if (i->intrinsic != nir_intrinsic_store_per_vertex_output &&
                i->intrinsic != nir_intrinsic_store_per_primitive_output)
               continue;
            if (!nir_src_is_const(i->src[2]))
               M5_REFUSE();
            const unsigned slot = vertex_output_slot(i);
            if (i->intrinsic == nir_intrinsic_store_per_primitive_output) {
               if (slot == VARYING_SLOT_PRIMITIVE_INDICES)
                  continue;
               if (slot == VARYING_SLOT_CULL_PRIMITIVE) {
                  if (nir_intrinsic_component(i) != 0 ||
                      nir_intrinsic_write_mask(i) != 1)
                     M5_REFUSE();
                  varyings->cull_primitive = true;
                  continue;
               }
               const unsigned end = nir_intrinsic_component(i) +
                                    util_last_bit(nir_intrinsic_write_mask(i));
               if (slot >= 64 || !(PRIMITIVE_SLOTS & BITFIELD64_BIT(slot)) ||
                   end > 4 ||
                   (i->src[0].ssa->bit_size != 32 && i->src[0].ssa->bit_size != 16))
                  M5_REFUSE();
               varyings->primitive_comps[slot] =
                  MAX2(varyings->primitive_comps[slot], end);
               continue;
            }
            if (slot == VARYING_SLOT_POS)
               continue;
            if (slot == VARYING_SLOT_LAYER) {
               /* Only hk's workgroup-uniform form (see vertex_layer). */
               if (nir_intrinsic_component(i) != 0 ||
                   nir_intrinsic_write_mask(i) != 1)
                  M5_REFUSE();
               varyings->vertex_layer = true;
               continue;
            }
            if (slot == VARYING_SLOT_PSIZ &&
                s->info.mesh.primitive_type != MESA_PRIM_POINTS)
               continue;
            if (slot >= 64 || !((USER_VARYINGS | VARYING_BIT_PSIZ | MESH_CLIP_SLOTS) &
                                BITFIELD64_BIT(slot)))
               M5_REFUSE();
            const unsigned end = nir_intrinsic_component(i) +
                                 util_last_bit(nir_intrinsic_write_mask(i));
            if (end > 4)
               M5_REFUSE();
            varyings->components[slot] = MAX2(varyings->components[slot], end);
         }
      }
   }
   


   agx_gen1_mesh_record_layout(varyings);
   if ((uint64_t)varyings->primitive_stride_B * s->info.mesh.max_primitives_out >
       UINT64_C(0x10000))
      M5_REFUSE();

   /* Cull distances follow the clip distances in the CLIP_DIST slots. They
    * are user words for the fragment shader; agx_nir_lower_gen1_mesh drops
    * the primitives they cull. */
   const bool clip_written = varyings->components[VARYING_SLOT_CLIP_DIST0] ||
                             varyings->components[VARYING_SLOT_CLIP_DIST1];
   if (clip_written != (s->info.clip_distance_array_size +
                        s->info.cull_distance_array_size != 0))
      M5_REFUSE();

   /* The hardware UVS order (agx_uvs.h, agx_nir_lower_uvs): position, user
    * words, point size, layer/viewport, clip distances. */
   unsigned next = 4, slots = 0;
   if (varyings->primitive_stride_B)
      varyings->components[AGX_MESH_PRIMITIVE_PAGE_SLOT] = PAGE_CARRIER_WORDS;
   for (unsigned slot = VARYING_SLOT_CLIP_DIST0; slot < 64; ++slot) {
      if (!varyings->components[slot])
         continue;
      varyings->first[slot] = next;
      next += varyings->components[slot];
      slots++;
   }
   /* Points always carry a point size. A points shader writing none gets 1.0
    * next to each position (hk_mesh_default_point_size); one writing no
    * position either has no defined vertex to size. */
   if (s->info.mesh.primitive_type == MESA_PRIM_POINTS) {
      varyings->components[VARYING_SLOT_PSIZ] = 1;
      varyings->first[VARYING_SLOT_PSIZ] = next++;
   }
   const bool primitive_lv = varyings->primitive_comps[VARYING_SLOT_LAYER] ||
                             varyings->primitive_comps[VARYING_SLOT_VIEWPORT];
   /* A per-vertex layer leaves no word for a per-primitive one. */
   if (varyings->vertex_layer && primitive_lv)
      M5_REFUSE();
   if (primitive_lv || varyings->vertex_layer) {
      varyings->lv = true;
      varyings->lv_first = next++;
   }
   if (clip_written) {
      varyings->clip_first = next;
      varyings->clip_count = s->info.clip_distance_array_size;
      next += varyings->clip_count;
   }
   varyings->size = next;
   varyings->dynamic = slots > 1 || varyings->lv;
   return true;
}


static bool
varyings_valid(const struct agx_m5_mesh_varyings *v)
{
   if (v->size < 4 || v->size > 4 + 128)
      M5_REFUSE();
   uint8_t used[4 + 128] = {0};
   unsigned user = 0;
   if (v->components[VARYING_SLOT_PSIZ]) {
      const unsigned psiz = v->first[VARYING_SLOT_PSIZ];
      if (v->components[VARYING_SLOT_PSIZ] != 1 || psiz < 4 ||
          psiz >= v->size || used[psiz]++)
         M5_REFUSE();
      user++;
   }
   if (v->lv) {
      if (v->lv_first < 4 || v->lv_first >= v->size || used[v->lv_first]++)
         M5_REFUSE();
      user++;
   }
   if (v->clip_count) {
      if (v->clip_count > 8 || v->clip_first < 4 ||
          v->clip_first + v->clip_count > v->size)
         M5_REFUSE();
      for (unsigned c = 0; c < v->clip_count; ++c) {
         if (used[v->clip_first + c]++)
            M5_REFUSE();
      }
      user += v->clip_count;
   }
   /* The CLIP_DIST slots are user words, in front of the clip group. */
   for (unsigned slot = 0; slot < 64; ++slot) {
      if (!v->components[slot])
         continue;
      if (slot == VARYING_SLOT_PSIZ)
         continue;
      if ((!((USER_VARYINGS | MESH_CLIP_SLOTS) & BITFIELD64_BIT(slot)) &&
           !(slot == AGX_MESH_PRIMITIVE_PAGE_SLOT && v->primitive_stride_B != 0 &&
             v->components[slot] == PAGE_CARRIER_WORDS)) || v->components[slot] > 4 ||
          v->first[slot] < 4 || v->first[slot] + v->components[slot] > v->size)
         M5_REFUSE();
      for (unsigned c = 0; c < v->components[slot]; ++c) {
         if (used[v->first[slot] + c]++)
            M5_REFUSE();
      }
      user += v->components[slot];
   }
   return user + 4 == v->size;
}

bool
agx_nir_lower_gen1_mesh(nir_shader *s, struct agx_m5_mesh_varyings *varyings)
{
   unsigned threads=s->info.workgroup_size[0]*s->info.workgroup_size[1]*
                    s->info.workgroup_size[2];
   if(s->info.stage!=MESA_SHADER_MESH || s->info.shared_size>32768 ||
      s->info.workgroup_size_variable || threads==0 || threads>1024 ||
      s->info.mesh.max_vertices_out==0 || s->info.mesh.max_vertices_out>256 ||
      s->info.mesh.max_primitives_out==0 || s->info.mesh.max_primitives_out>256 ||
      prim_vertices(s)==0 ||
      (s->info.per_primitive_outputs & ~(VARYING_BIT_PRIMITIVE_INDICES | PRIMITIVE_SLOTS |
                                         VARYING_BIT_CULL_PRIMITIVE)) ||
      (s->info.outputs_written & ~s->info.per_primitive_outputs) &
         ~(VARYING_BIT_POS|VARYING_BIT_PSIZ|MESH_CLIP_SLOTS|USER_VARYINGS|
           (varyings->vertex_layer ? VARYING_BIT_LAYER : 0)) ||
      !varyings_valid(varyings))
      M5_REFUSE();
   /* The layer and viewport words of primitives (not a vertex_layer). */
   const bool primitive_lv = varyings->lv && !varyings->vertex_layer;
   const unsigned api_shared = s->info.shared_size;
   struct mesh_layout layout =
      mesh_layout(s, varyings, ALIGN_POT(api_shared, 64));
   if (varyings->cull_primitive) {
      layout.cull = layout.output_base + layout.bytes;
      layout.bytes += ALIGN_POT(s->info.mesh.max_primitives_out, 64);
   }
   const bool line_bias = varyings->line_bias_root_B && prim_vertices(s) == 2;
   if (line_bias) {
      layout.line_marks = layout.output_base + layout.bytes;
      layout.bytes += ALIGN_POT(s->info.mesh.max_vertices_out, 64);
   }
   /* API shared memory and outputs that do not fit threadgroup memory
    * together: the arena starts at 0, over the API shared memory, and stays
    * in a pool slot until the API body ends (agx_mesh_spill_claim()). */
   const bool spill = layout.output_base + layout.bytes > 32768;
   /* The slot index word follows the API shared memory. */
   const unsigned spill_word = ALIGN_POT(api_shared, 4);
   /* Bytes of the planes left in the slot, and of their staging window. */
   unsigned split_B = 0, window_B = 0;
   if (spill) {
      if (!varyings->spill_root_B || spill_word + 4 > 32768)
         M5_REFUSE();
      const unsigned d = layout.output_base;
      layout.output_base -= d;
      layout.primitive_count -= d;
      layout.vertex_count -= d;
      layout.position -= d;
      if (layout.cull)
         layout.cull -= d;
      if (line_bias)
         layout.line_marks -= d;
   }
   if (spill && layout.bytes > 32768) {
      /* The arena alone does not fit threadgroup memory (the API's output
       * budget does not count the index bytes, the counts or the duplicate
       * clip distance words). Leave the fewest trailing user-word planes in
       * the slot that make it fit, with their staging window and the
       * layer/viewport words of primitives. Only the export reads user
       * words after the API body. */
      unsigned user_first = ~0u, user_end = 0, user_words = 0;
      for (unsigned slot = VARYING_SLOT_VAR0; slot < 64; ++slot) {
         if (!varyings->components[slot])
            continue;
         user_first = MIN2(user_first, varyings->first[slot]);
         user_end = MAX2(user_end, varyings->first[slot] + varyings->components[slot]);
         user_words += varyings->components[slot];
      }
      if (!user_words || user_end - user_first != user_words)
         M5_REFUSE();
      const unsigned lv_need =
         primitive_lv ? ALIGN_POT(4 * s->info.mesh.max_primitives_out, 64) : 0;
      unsigned n = 1;
      while (n <= user_words &&
             ALIGN_POT(layout.bytes - n * layout.plane_stride + lv_need, 64) +
                128 * n > 32768)
         ++n;
      if (n > user_words)
         M5_REFUSE();
      layout.split_first = user_end - n;
      layout.split_count = n;
      split_B = n * layout.plane_stride;
      window_B = 128 * n;
   }
   /* A per-primitive layer or viewport travels in a vertex word, so
    * primitives sharing a vertex would share it: give every primitive its own
    * vertices (as the M5 lowering does), in an export arena after the
    * layout, when they fit the 256 exported vertices. */
   const unsigned unweld_vertices = prim_vertices(s) * s->info.mesh.max_primitives_out;
   const unsigned unweld_stride = ALIGN_POT(unweld_vertices, 4) * 4;
   const unsigned unweld_base = layout.output_base + layout.bytes;
   const bool unweld = primitive_lv && unweld_vertices <= 256 &&
      unweld_base + layout.planes * unweld_stride <= 32768;
   /* The layer and viewport the rasterizer takes from the exported vertex
    * word are staged in threadgroup memory, after the export arena. They
    * also go to the primitive's record for a fragment shader reading
    * gl_Layer or gl_ViewportIndex, but the export does not read them back
    * from there: on G17P a record read back in the same workgroup has been
    * seen to return another workgroup's values while the tiler heap grows
    * (a view 1 primitive of a multiview mesh draw rasterised into layer 0).
    * A shader too close to the threadgroup memory limit keeps the read-back
    * rather than losing its export arena or failing to compile. */
   if (primitive_lv) {
      const unsigned lv_bytes = ALIGN_POT(4 * s->info.mesh.max_primitives_out, 64);
      const unsigned end = unweld ? unweld_base + layout.planes * unweld_stride
                                  : layout.output_base + layout.bytes;
      /* A split arena's tail moves down by split_B after the body, and its
       * staging window follows. */
      if (ALIGN_POT(end - split_B + lv_bytes, 64) + window_B <= 32768) {
         layout.lv_words = end;
         layout.lv_bytes = lv_bytes;
         if (!unweld)
            layout.bytes += lv_bytes;
      }
   }
   /* SIMD group 0 exports with one lane per vertex, primitive and index
    * word of a 32-wide batch, so give it enough lanes for the largest. */
   const unsigned export_lanes = MAX3(unweld ? unweld_vertices : s->info.mesh.max_vertices_out,
                                      s->info.mesh.max_primitives_out,
                                      DIV_ROUND_UP(prim_vertices(s) *
                                                   s->info.mesh.max_primitives_out, 4));
   unsigned physical_threads=MAX2(threads,MIN2(export_lanes,32));
   bool counts=false;
   nir_foreach_function_impl(impl,s) {
      nir_foreach_block(block,impl) {
         nir_foreach_instr(in,block) {
            if(in->type!=nir_instr_type_intrinsic)continue;
            nir_intrinsic_instr *i=nir_instr_as_intrinsic(in);
            switch(i->intrinsic) {
            case nir_intrinsic_set_vertex_and_primitive_count:counts=true;break;
            case nir_intrinsic_barrier:
               if (physical_threads != threads) {
                  if (nir_intrinsic_execution_scope(i) == SCOPE_WORKGROUP)
                     nir_intrinsic_set_execution_scope(i, SCOPE_SUBGROUP);
                  if (nir_intrinsic_memory_scope(i) == SCOPE_WORKGROUP)
                     nir_intrinsic_set_memory_scope(i, SCOPE_SUBGROUP);
               }
               break;
            case nir_intrinsic_store_per_vertex_output: {
               if (!nir_src_is_const(i->src[2]))
                  M5_REFUSE();
               const unsigned slot=vertex_output_slot(i);
               const unsigned bits=i->src[0].ssa->bit_size;
               const unsigned end=nir_intrinsic_component(i)+
                                  util_last_bit(nir_intrinsic_write_mask(i));
               if(slot>=64 || (bits!=32 && bits!=16) || end>4)
                  M5_REFUSE();
               if(slot==VARYING_SLOT_POS) {
                  if(bits!=32)M5_REFUSE();
               } else if(slot==VARYING_SLOT_LAYER) {
                  if(!varyings->vertex_layer || end>1)M5_REFUSE();
               } else if(slot==VARYING_SLOT_PSIZ) {
                  if(varyings->components[slot] && (bits!=32 || end>1))M5_REFUSE();
               } else if(!varyings->components[slot] ||
                         end>varyings->components[slot]) {
                  M5_REFUSE();
               }
               break;
            }
            case nir_intrinsic_store_per_primitive_output: {
               if (!nir_src_is_const(i->src[2]))
                  M5_REFUSE();
               const unsigned slot = vertex_output_slot(i);
               const unsigned end = nir_intrinsic_component(i) +
                                    util_last_bit(nir_intrinsic_write_mask(i));
               if (slot == VARYING_SLOT_CULL_PRIMITIVE) {
                  if (!varyings->cull_primitive)
                     M5_REFUSE();
               } else if (slot == VARYING_SLOT_PRIMITIVE_INDICES) {
                  if (end > prim_vertices(s) || nir_src_as_uint(i->src[2]) != 0)
                     M5_REFUSE();
               } else if (slot >= 64 || !varyings->primitive_stride_B ||
                          end > varyings->primitive_comps[slot] ||
                          (i->src[0].ssa->bit_size != 32 && i->src[0].ssa->bit_size != 16)) {
                  M5_REFUSE();
               }
               break;
            }
            case nir_intrinsic_load_per_vertex_output:
            case nir_intrinsic_load_per_primitive_output:
            case nir_intrinsic_launch_mesh_workgroups:M5_REFUSE();
            default:break;
            }
         }
      }
   }
   if(!counts)M5_REFUSE();
   if (physical_threads != threads || s->info.workgroup_size[2] > 1023) {
      /* Also flatten workgroup_size[2] > 1023 (e.g. 1x1x1024) because
       * agx_vdm_mesh_threadgroup_pack() encodes Z in 10 bits (max 1023). */
      nir_function_impl *entry=nir_shader_get_entrypoint(s);
      nir_foreach_block(block,entry) {
         nir_foreach_instr_safe(in,block) {
            if (in->type != nir_instr_type_intrinsic) continue;
            nir_intrinsic_instr *i=nir_instr_as_intrinsic(in);
            nir_builder b=nir_builder_at(nir_before_instr(in));
            nir_def *replacement=NULL;
            if (i->intrinsic == nir_intrinsic_load_workgroup_size) {
               replacement=nir_imm_ivec3(&b,s->info.workgroup_size[0],
                  s->info.workgroup_size[1],s->info.workgroup_size[2]);
            } else if (i->intrinsic == nir_intrinsic_load_local_invocation_id ||
                       i->intrinsic == nir_intrinsic_load_global_invocation_id) {
               nir_def *index=nir_load_local_invocation_index(&b);
               unsigned x=s->info.workgroup_size[0], y=s->info.workgroup_size[1];
               replacement=nir_vec3(&b,nir_umod_imm(&b,index,x),
                  nir_umod_imm(&b,nir_udiv_imm(&b,index,x),y),
                  nir_udiv_imm(&b,index,x*y));
               if (i->intrinsic == nir_intrinsic_load_global_invocation_id) {
                  nir_def *size=nir_imm_ivec3(&b,s->info.workgroup_size[0],
                     s->info.workgroup_size[1],s->info.workgroup_size[2]);
                  replacement=nir_iadd(&b,nir_imul(&b,nir_load_workgroup_id(&b),size),
                                       replacement);
                  replacement=nir_u2uN(&b,replacement,i->def.bit_size);
               }
            }
            if (replacement) {
               nir_def_rewrite_uses(&i->def,replacement);
               nir_instr_remove(in);
            }
         }
      }
      if (physical_threads != threads) {
         nir_cf_list body;
         nir_cf_extract(&body,nir_before_cf_list(&entry->body),
                               nir_after_cf_list(&entry->body));
         nir_builder b=nir_builder_at(nir_before_impl(entry));
         nir_if *active=nir_push_if(&b,nir_ult_imm(&b,
                                     nir_load_local_invocation_index(&b),threads));
         b.cursor=nir_cf_reinsert(&body,b.cursor);
         nir_pop_if(&b,active);
      }
      s->info.workgroup_size[0]=physical_threads;
      s->info.workgroup_size[1]=s->info.workgroup_size[2]=1;
   }
   


   nir_function_impl *impl=nir_shader_get_entrypoint(s);
   struct agx_mesh_spill spill_slot = {0};
   nir_cursor prologue = nir_before_impl(impl);
   if (spill) {
      nir_builder c = nir_builder_at(prologue);
      agx_mesh_spill_claim(&c, varyings->spill_root_B, spill_word, &spill_slot);
      prologue = c.cursor;
      layout.spill = &spill_slot;
   }
   nir_shader_intrinsics_pass(s,lower,nir_metadata_none,&layout);
   const unsigned max_primitives = s->info.mesh.max_primitives_out;
   if (varyings->cull_primitive || layout.lv_words) {
      /* An unwritten gl_CullPrimitiveEXT keeps its primitive, and an
       * unwritten layer or viewport is 0: clear the cull bytes and the
       * layer/viewport words before the body writes any. */
      nir_builder z = nir_builder_at(prologue);
      const unsigned lanes = s->info.workgroup_size[0] *
                             s->info.workgroup_size[1] *
                             s->info.workgroup_size[2];
      nir_def *lane = nir_load_local_invocation_index(&z);
      for (unsigned area = 0; area < 2; ++area) {
         const unsigned base = area ? layout.lv_words : layout.cull;
         const unsigned words = area ? max_primitives
                                     : ALIGN_POT(max_primitives, 64) / 4;
         if (area ? !layout.lv_words : !varyings->cull_primitive)
            continue;
         for (unsigned w = 0; w < words; w += lanes) {
            nir_def *word = nir_iadd_imm(&z, lane, w);
            nir_push_if(&z, nir_ult_imm(&z, word, words));
            agx_mesh_spill_store(&z, layout.spill, nir_imm_int(&z, 0),
               nir_iadd_imm(&z, nir_imul_imm(&z, word, 4), base), 4);
            nir_pop_if(&z, NULL);
         }
      }
      nir_barrier(&z, .execution_scope = SCOPE_WORKGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared |
                                  (spill ? nir_var_mem_global : 0));
   }
   const unsigned clip_size = s->info.clip_distance_array_size;
   const unsigned cull_size = s->info.cull_distance_array_size;
   const bool cull = varyings->cull_primitive || cull_size;
   nir_builder b=nir_builder_at(nir_after_cf_list(&impl->body));
   const unsigned arena_end = layout.output_base + layout.bytes;
   const unsigned run_from = layout.position + layout.plane_stride * layout.split_first;
   /* The arena the body wrote ({from, end, to}): the layout, and the
    * layer/viewport words past the unweld arena; or, split, all but the run,
    * with what follows the run moved down over it. */
   const unsigned spill_ranges[2][3] = {
      {0, split_B ? run_from : arena_end, 0},
      {split_B ? run_from + split_B : layout.lv_words,
       split_B ? arena_end : layout.lv_words + layout.lv_bytes,
       split_B ? run_from : layout.lv_words},
   };
   assert(!split_B || !unweld);
   const unsigned spill_count = split_B || (unweld && layout.lv_words) ? 2 : 1;
   if (spill) {
      agx_mesh_spill_return(&b, &spill_slot, s->info.workgroup_size[0] *
         s->info.workgroup_size[1] * s->info.workgroup_size[2],
         spill_ranges, spill_count, !split_B);
   }
   if (split_B) {
      /* From here on threadgroup addresses: what followed the run moved down. */
      if (layout.cull)
         layout.cull -= split_B;
      if (line_bias)
         layout.line_marks -= split_B;
      if (layout.lv_words)
         layout.lv_words -= split_B;
      layout.bytes -= split_B;
      layout.split_window = ALIGN_POT(layout.output_base + layout.bytes, 64);
   }
   /* Culling moves per-primitive records written by other threads. */
   nir_barrier(&b,.execution_scope=SCOPE_WORKGROUP,.memory_scope=SCOPE_WORKGROUP,
                  .memory_semantics=NIR_MEMORY_ACQ_REL,
                  .memory_modes=nir_var_mem_shared|(cull ? nir_var_mem_global : 0));
   
   nir_push_if(&b,nir_ieq_imm(&b,nir_load_subgroup_id(&b),0));
   if (cull) {
      /* Drop culled primitives before the export, as on M5: one lane moves
       * the index bytes and per-primitive records of every kept primitive
       * down, in API order, and stores the new primitive count. A primitive
       * is culled by gl_CullPrimitiveEXT, or when all its vertices have a
       * negative value in the same cull distance. */
      const unsigned corners = layout.prim_vertices;
      nir_def *storage = varyings->primitive_stride_B
         ? nir_pack_64_2x32(&b, nir_load_mesh_primitive_storage_agx(&b)) : NULL;
      nir_variable *jv = nir_local_variable_create(impl, glsl_uint_type(), "cull_j");
      nir_variable *kv = nir_local_variable_create(impl, glsl_uint_type(), "cull_k");
      nir_push_if(&b, nir_ieq_imm(&b, nir_load_subgroup_invocation(&b), 0));
      nir_store_var(&b, jv, nir_imm_int(&b, 0), 1);
      nir_store_var(&b, kv, nir_imm_int(&b, 0), 1);
      nir_def *count = nir_umin(&b, nir_u2u32(&b, nir_load_shared(&b, 1, 16,
         nir_imm_int(&b, layout.primitive_count), .align_mul = 2)),
         nir_imm_int(&b, max_primitives));
      nir_push_loop(&b);
      {
         nir_def *j = nir_load_var(&b, jv);
         nir_break_if(&b, nir_uge(&b, j, count));
         nir_def *index[3];
         for (unsigned c = 0; c < corners; ++c) {
            index[c] = nir_load_shared(&b, 1, 8, nir_iadd_imm(&b,
               nir_imul_imm(&b, j, corners), layout.output_base + c), .align_mul = 1);
         }
         nir_def *culled = varyings->cull_primitive
            ? nir_ine_imm(&b, nir_load_shared(&b, 1, 8,
                 nir_iadd_imm(&b, j, layout.cull), .align_mul = 1), 0)
            : nir_imm_false(&b);
         for (unsigned d = clip_size; d < clip_size + cull_size; ++d) {
            const unsigned plane =
               varyings->first[VARYING_SLOT_CLIP_DIST0 + d / 4] + d % 4;
            nir_def *outside = nir_imm_true(&b);
            for (unsigned c = 0; c < corners; ++c) {
               nir_def *value = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b,
                  nir_imul_imm(&b, nir_u2u32(&b, index[c]), 4),
                  arena_offset(&layout, plane)), .align_mul = 4);
               outside = nir_iand(&b, outside, nir_flt_imm(&b, value, 0.0));
            }
            culled = nir_ior(&b, culled, outside);
         }
         nir_push_if(&b, nir_inot(&b, culled));
         {
            nir_def *k = nir_load_var(&b, kv);
            for (unsigned c = 0; c < corners; ++c) {
               nir_store_shared(&b, index[c], nir_iadd_imm(&b,
                  nir_imul_imm(&b, k, corners), layout.output_base + c),
                  .write_mask = 1, .align_mul = 1);
            }
            if (layout.lv_words) {
               nir_store_shared(&b, nir_load_shared(&b, 1, 32, nir_iadd_imm(&b,
                     nir_imul_imm(&b, j, 4), layout.lv_words), .align_mul = 4),
                  nir_iadd_imm(&b, nir_imul_imm(&b, k, 4), layout.lv_words),
                  .write_mask = 1, .align_mul = 4);
            }
            for (unsigned w = 0; storage && w < varyings->primitive_stride_B / 4; ++w) {
               nir_def *from = nir_iadd(&b, storage, nir_u2u64(&b,
                  nir_iadd_imm(&b, nir_imul_imm(&b, j, varyings->primitive_stride_B), 4 * w)));
               nir_def *to = nir_iadd(&b, storage, nir_u2u64(&b,
                  nir_iadd_imm(&b, nir_imul_imm(&b, k, varyings->primitive_stride_B), 4 * w)));
               nir_store_global(&b, nir_load_global(&b, 1, 32, from, .align_mul = 4),
                                to, .write_mask = 1, .align_mul = 4);
            }
            nir_store_var(&b, kv, nir_iadd_imm(&b, k, 1), 1);
         }
         nir_pop_if(&b, NULL);
         nir_store_var(&b, jv, nir_iadd_imm(&b, j, 1), 1);
      }
      nir_pop_loop(&b, NULL);
      nir_store_shared(&b, nir_u2u16(&b, nir_load_var(&b, kv)),
         nir_imm_int(&b, layout.primitive_count), .write_mask = 1, .align_mul = 2);
      nir_pop_if(&b, NULL);
      nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP, .memory_scope = SCOPE_SUBGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared | nir_var_mem_global);
   }
   nir_def *p=nir_load_shared(&b,1,16,nir_imm_int(&b,layout.primitive_count),.align_mul=2);
   nir_def *v=nir_load_shared(&b,1,16,nir_imm_int(&b,layout.vertex_count),.align_mul=2);
   if (varyings->clip_m1_1) {
      /* As agx_nir_lower_clip_m1_1, on the exported z and w. */
      const unsigned z_plane = first_plane(varyings, VARYING_SLOT_POS) + 2;
      const uint32_t fp = b.fp_math_ctrl;
      b.fp_math_ctrl = nir_fp_no_reassoc | nir_fp_no_transform;
      nir_def *c = nir_load_clip_z_coeff(&b);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      for (unsigned vertex = 0; vertex < s->info.mesh.max_vertices_out; vertex += 32) {
         nir_def *index = nir_iadd_imm(&b, lane, vertex);
         nir_push_if(&b, nir_ult(&b, index, nir_u2u32(&b, v)));
         nir_def *addr = nir_iadd_imm(&b, nir_imul_imm(&b, index, 4),
                                      arena_offset(&layout, z_plane));
         nir_def *z = nir_load_shared(&b, 1, 32, addr, .align_mul = 4);
         nir_def *w = nir_load_shared(&b, 1, 32,
            nir_iadd_imm(&b, addr, layout.plane_stride), .align_mul = 4);
         nir_def *lerp = nir_ffma(&b, z, nir_fsub(&b, nir_imm_float(&b, 1.0f), c),
                                  nir_fmul(&b, w, c));
         nir_store_shared(&b, nir_bcsel(&b, nir_fneu(&b, c, nir_imm_float(&b, 0.0f)), lerp, z),
                          addr, .write_mask = 1, .align_mul = 4);
         nir_pop_if(&b, NULL);
      }
      b.fp_math_ctrl = fp;
      nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP, .memory_scope = SCOPE_SUBGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
   }
   if (line_bias) {
      /* The rasterizer puts a line endpoint that lies exactly on a pixel row
       * boundary into the row above, where Vulkan's diamond is open: a line
       * drawn toward +y then covers rows one too high. Move the vertices of
       * such lines a fraction of a pixel toward +y (the root holds that step
       * in NDC, signed by the viewport's y direction). A vertex shared with a
       * line drawn the other way moves too; off a boundary the step changes
       * nothing. */
      const unsigned y_plane = first_plane(varyings, VARYING_SLOT_POS) + 1;
      const unsigned w_plane = y_plane + 2;
      nir_def *bias = nir_load_global_constant(&b, 1, 32,
         nir_iadd_imm(&b, nir_load_root_agx(&b), varyings->line_bias_root_B),
         .align_mul = 4, .access = ACCESS_CAN_SPECULATE);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      const unsigned max_v = s->info.mesh.max_vertices_out;
      for (unsigned vertex = 0; vertex < max_v; vertex += 32) {
         nir_def *index = nir_iadd_imm(&b, lane, vertex);
         nir_push_if(&b, nir_ult(&b, index, nir_u2u32(&b, v)));
         nir_store_shared(&b, nir_imm_intN_t(&b, 0, 8),
                          nir_iadd_imm(&b, index, layout.line_marks),
                          .write_mask = 1, .align_mul = 1);
         nir_pop_if(&b, NULL);
      }
      nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP, .memory_scope = SCOPE_SUBGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
      for (unsigned prim = 0; prim < max_primitives; prim += 32) {
         nir_def *index = nir_iadd_imm(&b, lane, prim);
         nir_push_if(&b, nir_ult(&b, index, nir_u2u32(&b, p)));
         nir_def *ends[2], *ndc_y[2], *ok = nir_imm_true(&b);
         for (unsigned c = 0; c < 2; ++c) {
            ends[c] = nir_u2u32(&b, nir_load_shared(&b, 1, 8, nir_iadd_imm(&b,
               nir_imul_imm(&b, index, 2), layout.output_base + c), .align_mul = 1));
            nir_def *addr = nir_iadd_imm(&b, nir_imul_imm(&b, ends[c], 4),
                                         arena_offset(&layout, y_plane));
            nir_def *y = nir_load_shared(&b, 1, 32, addr, .align_mul = 4);
            nir_def *w = nir_load_shared(&b, 1, 32,
               nir_iadd_imm(&b, addr, 2 * layout.plane_stride), .align_mul = 4);
            ok = nir_iand(&b, ok, nir_flt(&b, nir_imm_float(&b, 0.0f), w));
            ndc_y[c] = nir_fdiv(&b, y, w);
         }
         nir_def *toward = nir_flt(&b, nir_imm_float(&b, 0.0f),
            nir_fmul(&b, nir_fsub(&b, ndc_y[1], ndc_y[0]), bias));
         nir_push_if(&b, nir_iand(&b, ok, toward));
         for (unsigned c = 0; c < 2; ++c) {
            nir_store_shared(&b, nir_imm_intN_t(&b, 1, 8),
                             nir_iadd_imm(&b, ends[c], layout.line_marks),
                             .write_mask = 1, .align_mul = 1);
         }
         nir_pop_if(&b, NULL);
         nir_pop_if(&b, NULL);
      }
      nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP, .memory_scope = SCOPE_SUBGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
      for (unsigned vertex = 0; vertex < max_v; vertex += 32) {
         nir_def *index = nir_iadd_imm(&b, lane, vertex);
         nir_def *marked = nir_ine_imm(&b, nir_u2u32(&b, nir_load_shared(&b, 1, 8,
            nir_iadd_imm(&b, index, layout.line_marks), .align_mul = 1)), 0);
         nir_push_if(&b, nir_iand(&b, nir_ult(&b, index, nir_u2u32(&b, v)), marked));
         nir_def *addr = nir_iadd_imm(&b, nir_imul_imm(&b, index, 4),
                                      arena_offset(&layout, y_plane));
         nir_def *y = nir_load_shared(&b, 1, 32, addr, .align_mul = 4);
         nir_def *w = nir_load_shared(&b, 1, 32,
            nir_iadd_imm(&b, addr, (w_plane - y_plane) * layout.plane_stride), .align_mul = 4);
         nir_store_shared(&b, nir_ffma(&b, bias, w, y), addr, .write_mask = 1, .align_mul = 4);
         nir_pop_if(&b, NULL);
      }
      nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP, .memory_scope = SCOPE_SUBGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
   }
   if (unweld) {
      /* Copy every corner of every kept primitive to its own vertex and make
       * the index list the identity. Each lane reads and rewrites only the
       * index bytes of its own vertices. */
      const unsigned corners = layout.prim_vertices;
      nir_def *vertices = nir_imul_imm(&b, nir_umin(&b, nir_u2u32(&b, p),
         nir_imm_int(&b, s->info.mesh.max_primitives_out)), corners);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      for (unsigned base = 0; base < unweld_vertices; base += 32) {
         nir_def *j = nir_iadd_imm(&b, lane, base);
         nir_push_if(&b, nir_ult(&b, j, vertices));
         nir_def *index = nir_u2u32(&b, nir_load_shared(&b, 1, 8,
            nir_iadd_imm(&b, j, layout.output_base), .align_mul = 1));
         nir_def *source = nir_imul_imm(&b, nir_umin(&b, index,
            nir_imm_int(&b, s->info.mesh.max_vertices_out - 1)), 4);
         nir_def *target = nir_imul_imm(&b, j, 4);
         for (unsigned plane = 0; plane < layout.planes; ++plane) {
            nir_def *value = nir_load_shared(&b, 1, 32, nir_iadd_imm(&b, source,
               layout.position + layout.plane_stride * plane), .align_mul = 4);
            nir_store_shared(&b, value, nir_iadd_imm(&b, target,
               unweld_base + unweld_stride * plane), .write_mask = 1, .align_mul = 4);
         }
         nir_store_shared(&b, nir_u2u8(&b, j), nir_iadd_imm(&b, j, layout.output_base),
                          .write_mask = 1, .align_mul = 1);
         nir_pop_if(&b, NULL);
      }
      nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP, .memory_scope = SCOPE_SUBGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
      v = nir_u2u16(&b, vertices);
      layout.position = unweld_base;
      layout.plane_stride = unweld_stride;
      layout.bytes = unweld_base + layout.planes * unweld_stride + layout.lv_bytes -
                     layout.output_base;
      s->info.mesh.max_vertices_out = unweld_vertices;
   }
   if (primitive_lv) {
      nir_def *lane = nir_load_subgroup_invocation(&b);
      for (unsigned prim = 0; prim < s->info.mesh.max_primitives_out; prim += 32) {
         nir_def *index = nir_iadd_imm(&b, lane, prim);
         nir_push_if(&b, nir_ult(&b, index, nir_u2u32(&b, p)));
         nir_def *packed;
         if (layout.lv_words) {
            /* layer low, viewport high, as written above (zero if unwritten) */
            packed = nir_load_shared(&b, 1, 32,
               nir_iadd_imm(&b, nir_imul_imm(&b, index, 4), layout.lv_words),
               .align_mul = 4);
         } else {
            nir_def *record = nir_iadd(&b,
               nir_pack_64_2x32(&b, nir_load_mesh_primitive_storage_agx(&b)),
               nir_u2u64(&b, nir_imul_imm(&b, index, varyings->primitive_stride_B)));
            nir_def *layer = nir_imm_int(&b, 0), *viewport = nir_imm_int(&b, 0);
            if (varyings->primitive_comps[VARYING_SLOT_LAYER])
               layer = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, record,
                  4 * varyings->primitive_first[VARYING_SLOT_LAYER]), .align_mul = 4);
            if (varyings->primitive_comps[VARYING_SLOT_VIEWPORT])
               viewport = nir_load_global(&b, 1, 32, nir_iadd_imm(&b, record,
                  4 * varyings->primitive_first[VARYING_SLOT_VIEWPORT]), .align_mul = 4);
            packed = nir_pack_32_2x16_split(&b, nir_u2u16(&b, layer),
                                            nir_u2u16(&b, viewport));
         }
         for (unsigned k = 0; k < layout.prim_vertices; ++k) {
            nir_def *vertex = nir_u2u32(&b, nir_load_shared(&b, 1, 8,
               nir_iadd_imm(&b, nir_imul_imm(&b, index, layout.prim_vertices),
                            layout.output_base + k), .align_mul = 1));
            nir_store_shared(&b, packed,
               nir_iadd_imm(&b, nir_imul_imm(&b, vertex, 4),
                            arena_offset(&layout, varyings->lv_first)),
               .write_mask = 1, .align_mul = 4);
         }
         nir_pop_if(&b, NULL);
      }
      nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP, .memory_scope = SCOPE_SUBGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL, .memory_modes = nir_var_mem_shared);
   }
   if (varyings->primitive_stride_B) {
      nir_def *storage = nir_load_mesh_primitive_storage_agx(&b);
      nir_def *lane = nir_load_subgroup_invocation(&b);
      for (unsigned vertex = 0; vertex < s->info.mesh.max_vertices_out; vertex += 32) {
         nir_def *index = nir_iadd_imm(&b, lane, vertex);
         nir_push_if(&b, nir_ult(&b, index, nir_u2u32(&b, v)));
         for (unsigned c = 0; c < PAGE_CARRIER_WORDS; ++c) {
            nir_store_shared(&b, nir_channel(&b, storage, c),
               nir_iadd_imm(&b, nir_imul_imm(&b, index, 4),
                  arena_offset(&layout,
                     varyings->first[AGX_MESH_PRIMITIVE_PAGE_SLOT] + c)),
               .write_mask = 1, .align_mul = 4);
         }
         nir_pop_if(&b, NULL);
      }
   }
   if (cull || varyings->clip_m1_1 || line_bias || unweld || primitive_lv ||
       varyings->primitive_stride_B) {
      /* The export instructions read indices and vertex planes from
       * threadgroup memory outside this subgroup: a subgroup-scope barrier
       * emits no instruction and does not order the SIMD0 epilogue stores
       * above before them. Fence threadgroup memory. */
      nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP,
                  .memory_scope = SCOPE_WORKGROUP,
                  .memory_semantics = NIR_MEMORY_ACQ_REL,
                  .memory_modes = nir_var_mem_shared);
   }
   nir_allocate_mesh_uvb_agx(&b,p,v);
   nir_def *lane=nir_load_subgroup_invocation(&b);
   nir_def *primitive_words=nir_udiv_imm(&b,
      nir_iadd_imm(&b,nir_imul_imm(&b,nir_u2u32(&b,p),layout.prim_vertices),3),4);
   for (unsigned word=0;
        word<DIV_ROUND_UP(layout.prim_vertices*s->info.mesh.max_primitives_out,4);
        word+=32) {
      nir_push_if(&b,nir_ult(&b,nir_iadd_imm(&b,lane,word),primitive_words));
      

      nir_store_mesh_uvb_agx(&b,nir_imm_ivec2(&b,word<<16,
         layout.output_base+4*word),.flags=1);
      nir_pop_if(&b,NULL);
   }
   


   /* G17P's export phases are separate from logical workgroup dimensions,
    * API topology and the declared output limits. Complete every index
    * batch before opening the vertex phase. This is outside the index IFs:
    * zero and partial counts must reconverge before the phase boundary. */
   nir_fence_mesh_uvb_agx(&b, .base = AGX_MESH_EXPORT_FENCE_INDICES);
   nir_def *selector[4 + 128] = {NULL};
   if (varyings->dynamic) {
      for (unsigned slot = 0; slot < 64; ++slot) {
         if (!varyings->components[slot])
            continue;
         nir_def *base = nir_u2u32(&b, nir_load_uvs_index_agx(&b,
            .io_semantics = {.location = slot, .num_slots = 1}));
         for (unsigned c = 0; c < varyings->components[slot]; ++c)
            selector[varyings->first[slot] + c] = nir_iadd_imm(&b, base, c);
      }
   }
   for(unsigned vertex=0;vertex<s->info.mesh.max_vertices_out;vertex+=32) {
      /* No terminal fence: only order a preceding batch before the next
       * batch's predicate, in the same SIMD0 epilogue scope. */
      if (vertex)
         nir_fence_mesh_uvb_agx(&b, .base = AGX_MESH_EXPORT_FENCE_VERTEX_BATCH);
      if (layout.split_count) {
         /* The batch's words of the planes left in the slot, into the
          * window. The fence above retired the previous batch's exports,
          * the last readers of the window. */
         nir_def *index = nir_iadd_imm(&b, lane, vertex);
         nir_push_if(&b, nir_ult(&b, index, nir_u2u32(&b, v)));
         for (unsigned k = 0; k < layout.split_count; ++k) {
            const unsigned slot_offset = layout.position +
               layout.plane_stride * (layout.split_first + k);
            nir_def *value = nir_load_global(&b, 1, 32, nir_iadd(&b,
               spill_slot.base, nir_u2u64(&b, nir_iadd_imm(&b,
                  nir_imul_imm(&b, index, 4), slot_offset))),
               .align_mul = 4, .access = ACCESS_COHERENT);
            nir_store_shared(&b, value, nir_iadd_imm(&b,
               nir_imul_imm(&b, lane, 4), layout.split_window + 128 * k),
               .write_mask = 1, .align_mul = 4);
         }
         nir_pop_if(&b, NULL);
         /* The batch's exports read the window from threadgroup memory, not
          * through this subgroup: a subgroup-scope barrier is no instruction
          * and does not order the stores before them. Fence threadgroup
          * memory. */
         nir_barrier(&b, .execution_scope = SCOPE_SUBGROUP,
                     .memory_scope = SCOPE_WORKGROUP,
                     .memory_semantics = NIR_MEMORY_ACQ_REL,
                     .memory_modes = nir_var_mem_shared);
      }
      nir_push_if(&b,nir_ult(&b,nir_iadd_imm(&b,lane,vertex),nir_u2u32(&b,v)));
      for(unsigned plane=0;plane<layout.planes;plane++) {
         const bool staged = plane >= layout.split_first &&
                             plane < layout.split_first + layout.split_count;
         const unsigned address = staged
            ? layout.split_window + 128 * (plane - layout.split_first)
            : arena_offset(&layout, plane) + 4 * vertex;

         nir_def *descriptor = selector[plane]
            ? nir_vec2(&b, nir_ior_imm(&b, selector[plane], vertex << 16),
                       nir_imm_int(&b, address))
            : nir_imm_ivec2(&b, (vertex << 16) | plane, address);
         nir_store_mesh_uvb_agx(&b,descriptor,.flags=0);
      }
      nir_pop_if(&b,NULL);
   }
   nir_pop_if(&b,NULL);
   s->info.shared_size=layout.output_base+layout.bytes;
   if (layout.split_count) {
      /* The last batch's staging was the slot's last reader. */
      agx_mesh_spill_release(&b, &spill_slot);
      s->info.shared_size = layout.split_window + window_B;
   }
   varyings->spill_B = 0;
   if (spill) {
      /* Programs take threadgroup memory in 64-byte units. */
      s->info.shared_size = MAX2(s->info.shared_size, ALIGN_POT(spill_word + 4, 64));
      varyings->spill_B = spill_ranges[spill_count - 1][1];
   }
   s->info.outputs_written=0;s->info.per_primitive_outputs=0;
   /* Culled above: the fragment stage has no cull distances to test. */
   s->info.cull_distance_array_size=0;
   nir_progress(true,impl,nir_metadata_none);
   if (cull || spill)
      NIR_PASS(_, s, nir_lower_vars_to_ssa);
   return true;
}




static bool
lower_payload(nir_builder *b,nir_intrinsic_instr *i,void *data)
{
   (void)data;
   if (i->intrinsic==nir_intrinsic_barrier &&
       (nir_intrinsic_memory_modes(i)&nir_var_mem_task_payload)) {
      nir_intrinsic_set_memory_modes(i,
         (nir_intrinsic_memory_modes(i)&~nir_var_mem_task_payload)|nir_var_mem_global);
      return true;
   }
   bool store=i->intrinsic==nir_intrinsic_store_task_payload;
   if (!store && i->intrinsic!=nir_intrinsic_load_task_payload) M5_REFUSE();
   b->cursor=nir_before_instr(&i->instr);
   /* G17P exposes no task stage, and a mesh shader may dynamically read only
    * a payload a task shader emitted (VUID-RuntimeSpirv-MeshEXT-12380): any
    * read left in a mesh shader is never executed. */
   if (!store && b->shader->info.stage==MESA_SHADER_MESH) {
      nir_def_replace(&i->def,nir_undef(b,i->def.num_components,i->def.bit_size));
      return true;
   }
   nir_def *pointer=nir_pack_64_2x32(b,nir_load_mesh_payload_address_agx(b));
   nir_def *offset=i->src[store ? 1 : 0].ssa;
   nir_def *addr=nir_iadd(b,pointer,nir_u2u64(b,
                            nir_iadd_imm(b,offset,nir_intrinsic_base(i))));
   if (store) {
      nir_store_global(b,i->src[0].ssa,addr,
         .write_mask=nir_intrinsic_write_mask(i),
         .align_mul=nir_intrinsic_align_mul(i),
         .align_offset=nir_intrinsic_align_offset(i),
         .access=nir_intrinsic_access(i));
      nir_instr_remove(&i->instr);
   } else {
      nir_def_replace(&i->def,nir_load_global(b,i->def.num_components,
         i->def.bit_size,addr,.align_mul=nir_intrinsic_align_mul(i),
         .align_offset=nir_intrinsic_align_offset(i),
         .access=nir_intrinsic_access(i)));
   }
   return true;
}

bool
agx_nir_lower_gen1_task_payload_probe(nir_shader *s)
{
   if (s->info.stage!=MESA_SHADER_MESH && s->info.task_payload_size>4)
      M5_REFUSE();
   nir_foreach_function_impl(impl,s) {
      nir_foreach_block(block,impl) {
         nir_foreach_instr(in,block) {
            if (in->type!=nir_instr_type_intrinsic) continue;
            nir_intrinsic_instr *i=nir_instr_as_intrinsic(in);
            if (i->intrinsic==nir_intrinsic_task_payload_atomic ||
                i->intrinsic==nir_intrinsic_task_payload_atomic_swap ||
                i->intrinsic==nir_intrinsic_launch_mesh_workgroups_with_payload_deref)
               M5_REFUSE();
         }
      }
   }
   nir_shader_intrinsics_pass(s,lower_payload,nir_metadata_control_flow,NULL);
   return true;
}

static bool
lower_primitive_input(nir_builder *b, nir_intrinsic_instr *i, void *data)
{
   if (i->intrinsic != nir_intrinsic_load_per_primitive_input)
      M5_REFUSE();
   b->cursor = nir_before_instr(&i->instr);
   const struct agx_m5_mesh_varyings *mesh = data;
   const unsigned location = nir_intrinsic_io_semantics(i).location;
   if (location >= 64 || !mesh->primitive_comps[location]) {
      nir_def_rewrite_uses(&i->def, nir_imm_zero(b, i->def.num_components,
                                                 i->def.bit_size));
      nir_instr_remove(&i->instr);
      return true;
   }
   const unsigned record_first = mesh->primitive_first[location];
   nir_def *primitive_cf = nir_load_coefficients_agx(b, nir_imm_int(b, 0),
      .component = 0, .interp_mode = INTERP_MODE_FLAT,
      .io_semantics = {.location = VARYING_SLOT_PRIMITIVE_ID, .num_slots = 1});
   nir_def *base_low_cf = nir_load_coefficients_agx(b, nir_imm_int(b, 0),
      .component = 0, .interp_mode = INTERP_MODE_FLAT,
      .io_semantics = {.location = AGX_MESH_PRIMITIVE_PAGE_SLOT, .num_slots = 1});
   nir_def *base_high_cf = nir_load_coefficients_agx(b, nir_imm_int(b, 0),
      .component = 1, .interp_mode = INTERP_MODE_FLAT,
      .io_semantics = {.location = AGX_MESH_PRIMITIVE_PAGE_SLOT, .num_slots = 1});
   nir_def *low = nir_channel(b, primitive_cf, 2);
   nir_def *base_low = nir_channel(b, base_low_cf, 2);
   nir_def *base_high = nir_channel(b, base_high_cf, 2);
   nir_def *base = nir_pack_64_2x32(b, nir_vec2(b, base_low, base_high));
   /* With PPP cull2 0x2000 the primitive coefficient holds the record's word
    * offset in its 64 KiB storage page, as Apple's G16S/G17P fragment code
    * reads it (shift by 2, add the page). Read as a byte offset, a 64-workgroup
    * per-primitive draw hung the M4 Pro (G17P). */
   nir_def *address =
      nir_ior(b, nir_iand_imm(b, base, ~UINT64_C(0xffff)),
              nir_u2u64(b, nir_iand_imm(b, nir_ishl_imm(b, low, 2), 0xffff)));
   address = nir_iadd_imm(b, address,
                          4 * (record_first + nir_intrinsic_component(i)));
   nir_def *value = nir_load_global(b, i->def.num_components, 32, address,
                                  .align_mul = 4);
   if (i->def.bit_size != 32)
      value = nir_convert_to_bit_size(b, value,
         nir_alu_type_get_base_type(nir_intrinsic_dest_type(i)), i->def.bit_size);
   nir_def_rewrite_uses(&i->def, value);
   nir_instr_remove(&i->instr);
   return true;
}

static bool
fragment_inputs_supported(nir_shader *s)
{
   nir_foreach_function_impl(impl, s) {
      nir_foreach_block(block, impl) {
         nir_foreach_instr(in, block) {
            if (in->type != nir_instr_type_intrinsic)
               continue;
            nir_intrinsic_instr *i = nir_instr_as_intrinsic(in);
            if (i->intrinsic != nir_intrinsic_load_per_primitive_input)
               continue;
            const unsigned location = nir_intrinsic_io_semantics(i).location;
            if (!nir_src_is_const(i->src[0]) || nir_src_as_uint(i->src[0]) != 0 ||
                nir_intrinsic_component(i) + i->def.num_components > 4 ||
                (i->def.bit_size != 32 && i->def.bit_size != 16))
               M5_REFUSE();
            if (location >= 64 || !(PRIMITIVE_SLOTS & BITFIELD64_BIT(location)))
               M5_REFUSE();
         }
      }
   }
   return true;
}

bool
agx_nir_lower_gen1_mesh_fragment_layout(nir_shader *s,
                                      const struct agx_m5_mesh_varyings *mesh)
{
   if (s->info.stage != MESA_SHADER_FRAGMENT || !mesh ||
       !fragment_inputs_supported(s))
      M5_REFUSE();
   nir_shader_intrinsics_pass(s, lower_primitive_input,
      nir_metadata_control_flow, (void *)mesh);
   return true;
}
