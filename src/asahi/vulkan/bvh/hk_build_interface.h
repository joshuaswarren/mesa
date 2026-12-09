/*
 * Copyright © 2022 Konstantin Seurer
 * Copyright © 2024 Valve Corporation
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Push-constant blocks shared between the Honeykrisp acceleration-structure
 * encode shaders and the C code that dispatches them.  Everything the
 * encoder needs travels in push constants; there are no descriptor sets, so
 * a build never disturbs the application's bound descriptors.
 */

#ifndef HK_BVH_BUILD_INTERFACE_H
#define HK_BVH_BUILD_INTERFACE_H

#ifdef VULKAN
/* The Neo base uses vk_bvh_helpers for the same fixed IR nodes. */
#define VK_USED_BUILD_FLAGS 0
#include "vk_bvh_helpers.h"
#include "hk_bvh.h"

TYPE(hk_bvh_triangle_node, 4);
TYPE(hk_bvh_aabb_node, 4);
TYPE(hk_bvh_instance_node, 8);
TYPE(hk_bvh_box_node, 4);
TYPE(hk_bvh_header, 4);
#else
#include <stdint.h>

#include "hk_bvh.h"

#define REF(type) uint64_t
#define VOID_REF  uint64_t
#endif


/* Software-format copies (soft_copy.comp). Pass 0 copies the image and, for
 * a serialization, fills the serialization header sizes; pass 1 copies the
 * instance BLAS addresses between a TLAS image and a serialized blob; pass 2
 * writes one 64-bit acceleration-structure property to dst. */
#define HK_SOFT_COPY_CLONE       0
#define HK_SOFT_COPY_SERIALIZE   1
#define HK_SOFT_COPY_DESERIALIZE 2

#define HK_SOFT_PROP_COMPACTED_SIZE     0
#define HK_SOFT_PROP_SERIALIZATION_SIZE 1
#define HK_SOFT_PROP_INSTANCE_COUNT     2
#define HK_SOFT_PROP_VALUE              3

struct hk_soft_copy_args {
   uint64_t src;
   uint64_t dst;
   uint64_t value;
   uint32_t mode;
   uint32_t pass;
};

#include "../../libagx/gen1_as_metadata.h"
#ifdef VULKAN
TYPE(libagx_gen1_as_metadata, 8);
#endif

/* Native refits (updates).
 *
 * A full build that allows updates keeps its encoding jobs after the image,
 * at the retained offset: an hk_agx3_retained_state, one hk_agx3_retained_job
 * per job, then the IR offsets of the children of every leaf job,
 * concatenated. An update keeps the topology: it regenerates the IR leaves
 * and re-encodes each leaf job from them, then each inner job from its
 * children's bounds: refit encoding (agx3_leaf.comp built with
 * HK_AGX3_REFIT) encodes the leaf jobs, then agx3_refit.comp the inner
 * jobs. It reads neither IR internal nodes nor a plan.
 *
 * A child job hands its bounds to its parent at its position: the parent's
 * first position plus the child's index. Positions number the children of
 * all inner jobs, so they run to job_count - 2; the root's is job_count - 1.
 *
 * Inner jobs have levels, a third of the binary depth of the job's IR node:
 * an inner job's inner children are one level deeper. After the child
 * offsets (room for every leaf) come the inner jobs of the first
 * HK_AGX3_REFIT_LEVELS levels by level: a count and a fill cursor per
 * level, then the jobs of level 0, of level 1, and so on. An update encodes
 * those a level per dispatch, deepest first, with no arrivals; refit
 * propagation encodes any deeper ones.
 *
 * Last come the slots of the leaves of a triangle structure: for each IR
 * leaf, the index of its child offset, or ~0 for a leaf in no leaf job. A
 * triangle update may skip generating IR leaves: its leaf pass leaves each
 * triangle (hk_agx3_refit_triangle) at its slot, so that each leaf job
 * finds its children together.
 *
 * The retained jobs are numbered leaf first: the leaf jobs (every job but
 * the inner ones) take ids from 0 and the inner jobs the rest, so that an
 * update's refit encoding and propagation cover only the leaf jobs.
 */
struct hk_agx3_retained_state {
   uint32_t job_count;
   uint32_t root_job;
   uint32_t end_slot;
   uint32_t depth;
   uint32_t deepest_level;
   /* The full build's active leaves: with updatable structures every
    * primitive is active (VK_BUILD_FLAG_ALWAYS_ACTIVE), so an update has as
    * many. */
   uint32_t active_leaves;
   /* The leaf and inner jobs: ids below leaf_jobs are leaf jobs. */
   uint32_t leaf_jobs;
   uint32_t inner_jobs;
};

struct hk_agx3_retained_job {
   uint32_t root_slot;
   uint32_t child_slot;
   uint32_t kind_count; /* child count | node kind << 4 | inner level << 8 */
   /* A leaf job's first child offset; an inner job's first position. */
   uint32_t first;
   uint32_t parent; /* 0xffffffff for the root */
   uint32_t position;
};

#ifdef VULKAN
TYPE(hk_agx3_retained_state, 4);
TYPE(hk_agx3_retained_job, 4);
#endif

/* The 64-byte slots of a GEN1 triangle leaf's children, counted from its
 * child slot: `blocks` quantized triangle blocks (QTB) and one record per
 * child. The G16 and G17 RT units find a leaf's QTBs at its child slot and
 * its records after them. The G15 unit hands the triangle program
 * child slot + child for each candidate, so G15 leaves put the records
 * first and the QTBs after them, in the same slots. */
#define HK_AGX3_LEAF_RECORD_SLOT_BLOCKS_FIRST(blocks, child) ((blocks) + (child))
#define HK_AGX3_LEAF_QTB_SLOT_BLOCKS_FIRST(count, block) (block)
#define HK_AGX3_LEAF_RECORD_SLOT_RECORDS_FIRST(blocks, child) (child)
#define HK_AGX3_LEAF_QTB_SLOT_RECORDS_FIRST(count, block) ((count) + (block))

#define HK_AGX3_RETAINED_STATE_BYTES 32u
#define HK_AGX3_RETAINED_JOB_BYTES 24u
/* Levels of inner jobs an update encodes level by level. */
#define HK_AGX3_REFIT_LEVELS 16u
#define HK_AGX3_RETAINED_LEVEL_BYTES (HK_AGX3_REFIT_LEVELS * 8u)
/* Where the retained jobs of a structure with `jobs` jobs and `leaves`
 * leaves keep their child offsets, level table (and the inner jobs by level
 * after it) and leaf slots, and their size. */
#define HK_AGX3_RETAINED_OFFSETS(jobs)                                         \
   (HK_AGX3_RETAINED_STATE_BYTES + (jobs) * HK_AGX3_RETAINED_JOB_BYTES)
#define HK_AGX3_RETAINED_LEVELS(jobs, leaves)                                  \
   (HK_AGX3_RETAINED_OFFSETS(jobs) + (leaves) * 4u)
#define HK_AGX3_RETAINED_SLOTS(jobs, leaves)                                   \
   (HK_AGX3_RETAINED_LEVELS(jobs, leaves) + HK_AGX3_RETAINED_LEVEL_BYTES + (jobs) * 4u)
#define HK_AGX3_RETAINED_BYTES(jobs, leaves)                                   \
   (HK_AGX3_RETAINED_SLOTS(jobs, leaves) + (leaves) * 4u)

/* Refit phases. A full build that allows updates saves its jobs, numbers
 * them leaf first, then counts its inner jobs by level and lists them. An
 * update prepares (after its leaves) to encode from them. After refit
 * encoding has encoded the leaf jobs, propagation encodes the inner jobs
 * of the levels past those the update encodes by level: each leaf job
 * below them arrives at its parent, and the last child of an inner job to
 * arrive encodes that job's node and arrives at its parent in turn. Then
 * the update encodes the inner jobs of one level per dispatch, deepest
 * first (inner). */
#define HK_AGX3_REFIT_SAVE 0u
#define HK_AGX3_REFIT_PREPARE 1u
#define HK_AGX3_REFIT_PROPAGATE 2u
#define HK_AGX3_REFIT_COUNT_LEVELS 3u
#define HK_AGX3_REFIT_LIST_LEVELS 4u
#define HK_AGX3_REFIT_INNER 5u
#define HK_AGX3_REFIT_NUMBER 6u

/* Written by the prepare phase in encode scratch, read by refit encoding. */
struct hk_agx3_refit_state {
   /* Refit encoding dispatch (VkDispatchIndirectCommand, workgroups of
    * HK_AGX3_NODE_JOBS_PER_GROUP jobs). */
   uint32_t dispatch[3];
   uint32_t job_count;
   /* Retained jobs this update encodes from. */
   uint64_t retained;
   /* Refit propagation dispatch, one thread per job. */
   uint32_t propagate[3];
   uint32_t end_slot;
};

#define HK_AGX3_REFIT_PROPAGATE_DISPATCH 24u /* bytes into hk_agx3_refit_state */
#define HK_AGX3_REFIT_GROUP_SIZE 64u
/* Single-workgroup fused inner-level + envelope pass (bvh/agx3_refit.comp). */
#define HK_AGX3_REFIT_TOP_GROUP_SIZE 256u
#define HK_AGX3_REFIT_TOP_KEEP_RETAINED 1u
#define HK_AGX3_REFIT_TOP_NO_LEAVES 2u

struct hk_agx3_refit_top_args {
   /* Nonzero: refit state written by prepare; zero: read retained jobs from
    * metadata directly (in-place update that skipped prepare). */
   VOID_REF refit;
   VOID_REF counters;
   VOID_REF bounds;
   VOID_REF output_bvh;
   REF(uint32_t) status;
   REF(uint32_t) envelope_status;
   VOID_REF metadata;
   REF(vk_ir_header) header;
   uint64_t retained_offset;
   uint32_t leaf_bound;
   uint32_t node_bound;
   uint32_t slot_bias;
   uint32_t resource_id;
   uint32_t geometry_type;
   uint32_t build_flags;
   /* Number of top levels (0 .. top_levels - 1) encoded by this pass. When
    * equal to HK_AGX3_REFIT_LEVELS, also handles any deeper levels inline. */
   uint32_t top_levels;
   uint32_t flags;
};

#ifdef VULKAN
TYPE(hk_agx3_refit_state, 8);
TYPE(hk_agx3_refit_top_args, 8);
#endif

struct hk_agx3_refit_args {
   /* This structure's retained jobs: what the save phase writes, and where
    * the prepare phase copies the source's when updating into another
    * structure. */
   VOID_REF retained;
   /* Prepare: the source's metadata, which finds its retained jobs. */
   VOID_REF metadata;
   VOID_REF intermediate_bvh;
   REF(vk_ir_header) header;
   /* Save: the plan in encode scratch. */
   VOID_REF plan_nodes;
   VOID_REF plan_jobs;
   VOID_REF plan_state;
   /* Prepare: refit state, arrival counters, child bounds and the envelope
    * job, all in encode scratch. */
   VOID_REF refit;
   VOID_REF counters;
   VOID_REF bounds;
   VOID_REF envelope;
   VOID_REF output_bvh;
   uint32_t root_offset;
   uint32_t leaf_bound;
   uint32_t node_bound;
   uint32_t phase;
   uint32_t resource_id;
   uint32_t geometry_type;
   /* Prepare: the source is another structure. */
   uint32_t copy;
   /* Propagate and inner: as for node encoding. */
   uint32_t slot_bias;
   /* Propagate and inner: as for node encoding. Save and numbering: each
    * plan job's first child offset or position, then its retained id, in
    * the node statuses, which node encoding has finished with. */
   REF(uint32_t) status;
   /* Prepare: the level dispatches (VkDispatchIndirectCommands, workgroups
    * of HK_AGX3_REFIT_GROUP_SIZE / 8 jobs) to write. */
   VOID_REF levels;
   /* Prepare and propagate: the levels the update encodes by level; inner:
    * the level to encode. */
   uint32_t level;
   /* Prepare: the update generated no IR leaves, so no active leaf count. */
   uint32_t no_leaves;
};

#ifdef VULKAN
TYPE(hk_agx3_refit_args, 8);
#endif

struct hk_agx3_refit_save_batch_args {
   REF(hk_agx3_refit_args) tasks;
   REF(uint32_t) group_ends;
   uint32_t task_count;
   uint32_t phase;
};

struct hk_agx3_refit_prepare_batch_args {
   REF(hk_agx3_refit_args) tasks;
   REF(uint32_t) group_ends;
   uint32_t count;
   uint32_t base_group;
};

struct hk_agx3_refit_top_batch_args {
   REF(hk_agx3_refit_top_args) tasks;
};
/* The separate M5 backend keeps its qualified IR-topology refit protocol.
 * GEN1 uses hk_agx3_refit_args and the current retained-job protocol.
 *
 * An updatable M5 structure keeps two things from its build, after its
 * image: the IR header and internal nodes (the topology), and then the
 * build's plan: the plan state, the envelope job, the IR parent of every IR
 * node and the node jobs. An update refits the IR from the topology and
 * re-encodes the same jobs into the same slots, so it never plans.
 *
 * Phases (agx3_m5_legacy_refit.comp):
 *  - SAVE_IR, at a build: copy the IR header and internal nodes into the
 *    structure.
 *  - PREPARE, at an update before its leaves: copy them back into scratch,
 *    reset the bounds and the active leaf count, and clear the arrival
 *    counters.
 *  - SAVE_PLAN, at a build after planning: copy the plan into the
 *    structure (the parents from the plan nodes).
 *  - REFIT, at an update after its leaves: recompute the bounds of the IR
 *    internal nodes bottom up, and restore the plan into encode scratch
 *    with this update's IR and image addresses.
 *  - COPY_PLAN, at an update into another structure: copy the plan.
 */
#define HK_M5_REFIT_SAVE_IR   0u
#define HK_M5_REFIT_PREPARE   1u
#define HK_M5_REFIT_SAVE_PLAN 2u
#define HK_M5_REFIT_REFIT     3u
#define HK_M5_REFIT_COPY_PLAN 4u

#define HK_M5_REFIT_INIT_PLAN    (1u << 0)
#define HK_M5_REFIT_INDEX_LEAVES (1u << 1)

/* The retained plan: the hk_agx3_plan_state, the hk_agx3_envelope_job with
 * its bounds as a byte offset into the IR, a uint32_t IR parent per IR
 * node (~0 for the root and for leaves in no node), then node_bound
 * hk_agx3_leaf_jobs (their IR and image addresses are stale), then one
 * self-resetting arrival word per possible internal IR node. The retained
 * triangle plan can index its leaf jobs in the spare high word of each
 * IR offset. The tail is
 * padded to eight bytes for the AS copy and serialization kernels. */
#define HK_M5_PLAN_STATE    0u
#define HK_M5_PLAN_ENVELOPE 32u
#define HK_M5_PLAN_PARENTS  80u
#define HK_M5_PLAN_JOBS(node_bound)                                            \
   ((HK_M5_PLAN_PARENTS + 4u * (node_bound) + 7u) & ~7u)
#define HK_M5_PLAN_ARRIVALS(node_bound)                                        \
   (HK_M5_PLAN_JOBS(node_bound) + 64u * (node_bound))
#define HK_M5_PLAN_ARRIVAL_WORDS(node_bound, leaf_bound)                        \
   (((node_bound) - (leaf_bound) + 1u) & ~1u)
#define HK_M5_PLAN_BYTES(node_bound, leaf_bound)                                \
   (HK_M5_PLAN_ARRIVALS(node_bound) +                                           \
    4u * HK_M5_PLAN_ARRIVAL_WORDS(node_bound, leaf_bound))

struct hk_m5_refit_args {
   /* SAVE_IR and PREPARE: the retained IR header and internal nodes. */
   VOID_REF retained;
   /* REFIT: destination span offset from the Vulkan AS base. */
   uint64_t retained_offset;
   VOID_REF intermediate_bvh;
   REF(vk_ir_header) header;
   /* PREPARE and REFIT: one arrival word per internal IR node. */
   VOID_REF parents;
   uint32_t root_offset;
   uint32_t leaf_bound;
   uint32_t node_bound;
   uint32_t phase;
   /* SAVE_PLAN: the plan nodes. */
   VOID_REF plan_nodes;
   /* SAVE_PLAN: the plan to save; REFIT: where to restore it. */
   VOID_REF plan_jobs;
   VOID_REF plan_state;
   VOID_REF plan_envelope;
   /* The retained plan: SAVE_PLAN's destination, REFIT's and COPY_PLAN's
    * source. */
   VOID_REF plan;
   /* COPY_PLAN: the destination structure's retained plan. */
   VOID_REF plan_copy;
   /* REFIT: the native image and its structure's ID. */
   VOID_REF output_bvh;
   uint32_t resource_id;
   uint32_t plan_flags;
};

#ifdef VULKAN
TYPE(hk_m5_refit_args, 8);
#endif

/* The updates of one build call run each refit phase in one dispatch
 * (agx3_m5_legacy_refit.comp built with HK_M5_REFIT_BATCHED): workgroup g
 * of the dispatch belongs to update u, groups[u] <= g < groups[u + 1], and
 * runs that update's phase as workgroup g - groups[u] of its own dispatch.
 * PREFIX, after REFIT, sums the restored jobs of all updates into bases[]
 * (count + 1 entries) and the node encoding dispatch. */
#define HK_M5_REFIT_PREFIX 5u

struct hk_m5_refit_batch_args {
   REF(hk_m5_refit_args) tasks;
   REF(uint32_t) groups;
   REF(uint32_t) bases;
   REF(uint32_t) dispatch;
   uint32_t count;
   uint32_t phase;
};

/* One node encoding dispatch for the updates of a build call
 * (agx3_m5_legacy_leaf.comp built with HK_M5_LEAF_BATCHED): workgroup w
 * encodes the HK_AGX3_NODE_JOBS_PER_GROUP jobs from j = w *
 * HK_AGX3_NODE_JOBS_PER_GROUP, each job j - bases[u] of the update u with
 * bases[u] <= j < bases[u + 1]. */
struct hk_m5_leaf_task {
   VOID_REF jobs;
   REF(uint32_t) status;
};

#ifdef VULKAN
TYPE(hk_m5_leaf_task, 8);
#endif

struct hk_m5_leaf_batch_args {
   REF(hk_m5_leaf_task) tasks;
   REF(uint32_t) bases;
   uint32_t count;
   uint32_t padding;
};

/* Direct-to-native in-place M5 triangle BLAS refit
 * (agx3_m5_legacy_direct_refit.comp): reads vertices directly from Vulkan
 * geometry buffers, encodes native M5 leaf and inner nodes in place, and
 * writes the BLAS envelope in a single dispatch. */
struct hk_m5_direct_refit_task {
   VOID_REF plan;
   VOID_REF intermediate_bvh;
   VOID_REF output_bvh;
   REF(uint32_t) arrivals;
   REF(uint32_t) node_status;
   REF(uint32_t) envelope_status;
   REF(vk_bvh_geometry_data) geometries;
   uint64_t retained_offset;
   uint64_t retained_bytes;
   uint32_t root_offset;
   uint32_t leaf_bound;
   uint32_t node_bound;
   uint32_t resource_id;
   uint32_t geometry_count;
   uint32_t max_groups;
};

struct hk_m5_direct_refit_range {
   uint32_t first_group;
   uint32_t work_count;
};

#ifdef VULKAN
TYPE(hk_m5_direct_refit_task, 8);
TYPE(hk_m5_direct_refit_range, 4);
#endif

struct hk_m5_direct_refit_args {
   REF(hk_m5_direct_refit_task) tasks;
   REF(hk_m5_direct_refit_range) ranges;
   uint32_t count;
   uint32_t first_group;
};

struct hk_m5_direct_refit_grid_args {
   REF(hk_m5_direct_refit_task) tasks;
   REF(hk_m5_direct_refit_range) ranges;
   REF(uint32_t) grids;
   uint32_t count;
   uint32_t max_groups;
   uint32_t grid_count;
   uint32_t padding;
};

/* Push constants of refit encoding. */
struct hk_agx3_refit_encode_args {
   VOID_REF refit;
   VOID_REF bounds;
   VOID_REF intermediate_bvh;
   VOID_REF output_bvh;
   REF(uint32_t) status;
   uint32_t slot_bias;
   uint32_t leaf_bound;
   /* Nonzero when the update's leaf pass left its triangles at their slots
    * instead of generating IR leaves: triangle leaf jobs read their children
    * from these hk_agx3_refit_triangles at their child offsets' indices. */
   VOID_REF triangles;
};

#ifdef VULKAN
TYPE(hk_agx3_refit_encode_args, 8);
#endif

struct hk_agx3_refit_encode_batch_args {
   REF(hk_agx3_refit_encode_args) tasks;
   REF(uint32_t) group_ends;
   uint32_t count;
   uint32_t base_group;
};

/* Push constants of direct single-geometry in-place triangle refit encoding
 * (agx3_leaf.comp built with HK_AGX3_REFIT_DIRECT): skips prepare and
 * triangle placement by loading vertices directly from the application's
 * buffers using the source structure's retained child offsets. */
struct hk_agx3_refit_direct_args {
   VOID_REF metadata;
   VOID_REF bounds;
   VOID_REF output_bvh;
   REF(uint32_t) status;
   vk_bvh_geometry_data geometry;
   uint32_t slot_bias;
   uint32_t leaf_bound;
};

/* Batched direct in-place triangle refit task (single- or multi-geometry). */
struct hk_agx3_refit_direct_task {
   VOID_REF metadata;
   VOID_REF bounds;
   VOID_REF output_bvh;
   REF(uint32_t) status;
   REF(vk_bvh_geometry_data) geometries;
   uint32_t geometry_count;
   uint32_t slot_bias;
   uint32_t leaf_bound;
   uint32_t padding;
};

#ifdef VULKAN
TYPE(hk_agx3_refit_direct_task, 8);
#endif

struct hk_agx3_refit_direct_grid_args {
   REF(hk_agx3_refit_direct_task) tasks;
   REF(uint32_t) group_ends;
   VOID_REF dispatch;
   uint32_t count;
   uint32_t padding;
};

struct hk_agx3_refit_direct_batch_args {
   REF(hk_agx3_refit_direct_task) tasks;
   REF(uint32_t) group_ends;
   uint32_t count;
   uint32_t base_group;
};

/* A triangle as an update's leaf pass leaves it, at its leaf's slot: its
 * vertices, zero for an inactive triangle as updatable structures keep it,
 * and its geometry and primitive IDs, as an IR triangle leaf has them. */
struct hk_agx3_refit_triangle {
   float coords[3][3];
   uint32_t geometry_id_and_flags;
   uint32_t triangle_id;
   uint32_t padding;
};

#ifdef VULKAN
TYPE(hk_agx3_refit_triangle, 4);
#endif

/* Push constants of an update's leaf pass, one dispatch per geometry with
 * a thread per primitive. */
struct hk_agx3_refit_leaf_args {
   /* The source structure's live metadata, which finds its retained jobs so
    * placement can run in parallel with the prepare phase. */
   VOID_REF metadata;
   REF(hk_agx3_refit_triangle) triangles;
   vk_bvh_geometry_data geometry;
   uint32_t leaf_bound;
   uint32_t primitive_count;
};

#ifdef VULKAN
TYPE(hk_agx3_refit_leaf_args, 8);

/* Locate the batched task whose cumulative workgroup range contains `g`,
 * returning the task index along with the workgroup's local index and the
 * task's total workgroup count. */
uint
hk_agx3_batch_find_task(REF(uint32_t) group_ends, uint count, uint g,
                        out uint local_group, out uint group_count)
{
   uint lo = 0u, hi = count - 1u;
   while (lo < hi) {
      uint mid = (lo + hi) >> 1;
      if (g < DEREF(INDEX(uint32_t, group_ends, mid)))
         hi = mid;
      else
         lo = mid + 1u;
   }
   uint start = lo == 0u ? 0u : DEREF(INDEX(uint32_t, group_ends, lo - 1u));
   uint end = DEREF(INDEX(uint32_t, group_ends, lo));
   local_group = g - start;
   group_count = end - start;
   return lo;
}
#endif

struct hk_agx3_refit_leaf_batch_args {
   REF(hk_agx3_refit_leaf_args) tasks;
   REF(uint32_t) group_ends;
   uint32_t count;
   uint32_t base_group;
};


struct hk_encode_args {
   /* Base of the common builder's intermediate representation: the packed
    * leaf array, immediately followed by the internal box-node array. */
   VOID_REF intermediate_bvh;
   /* Base of the acceleration structure we are writing. */
   VOID_REF output_bvh;
   REF(vk_ir_header) header;
   /* Byte offset of the internal box-node array inside intermediate_bvh,
    * i.e. leaf_node_count * the IR leaf size. */
   uint32_t root_offset;
   /* Upper bound the dispatch was sized from; the shader still clamps
    * against the counts the builder wrote into the header. */
   uint32_t internal_node_bound;
   uint32_t leaf_node_bound;
   uint32_t geometry_type;
   /* What get_as_size() reserved, recorded into the header so a compacting
    * copy can find it without recomputing. */
   uint32_t as_size;
};

/* Native Gen3 node encoder. Jobs refer to Mesa's common triangle/box IR,
 * so the build planner can select/reorder leaves without copying vertices.
 * Each job owns disjoint root and child regions. Slots are relative to its
 * output AS, not the job or the root. The caller supplies the AS metadata.
 * This covers inner nodes, triangle leaf clusters, instance records and
 * procedural bounding-box leaf clusters. */
struct hk_agx3_leaf_job {
   VOID_REF intermediate_bvh;
   VOID_REF output_bvh;
   uint32_t root_slot;
   uint32_t child_slot;
   uint32_t child_count;
   uint32_t node_kind;
   uint32_t triangle_offsets[8];
};

/* M5 retained jobs keep 32-bit IR offsets. Version 1 reuses their high
 * words as an array of leaf-job IDs in the order assigned by SAVE_PLAN.
 * Each record still occupies 64 bytes and preserves its original job ID.
 */
struct hk_m5_retained_job {
   uint32_t ir_offset;
   uint32_t leaf_job;
   uint64_t parent_word;
   uint32_t root_slot;
   uint32_t child_slot;
   uint32_t child_count;
   uint32_t node_kind;
   uint32_t triangle_offsets[8];
};

#ifdef VULKAN
TYPE(hk_agx3_leaf_job, 8);
TYPE(hk_m5_retained_job, 8);

REF(hk_m5_retained_job)
m5_retained_job(uint64_t plan, uint node_bound, uint id)
{
   return INDEX(hk_m5_retained_job,
                plan + uint64_t(HK_M5_PLAN_JOBS(node_bound)), id);
}
#endif

struct hk_agx3_leaf_args {
   REF(hk_agx3_leaf_job) jobs;
   REF(uint32_t) status;
   uint32_t job_count;
   /* Slots from the traversal base to output_bvh, added to every child
    * reference (see libagx/gen1_as.h). Zero when output_bvh is the base.
    * M5 uses this ABI word for its diagnostic bounding-box record stride. */
   uint32_t slot_bias;
   /* When nonzero, the plan state written by planning (job_count at 0,
    * next_slot at 12), which indirect or over-provisioned direct dispatches
    * clamp against and TLAS instance encoding uses for tail offsets. */
   VOID_REF counts;
   /* When nonzero alongside counts, TLAS instance encoding derives transform
    * and pointer table offsets from counts->next_slot and leaf_bound directly
    * instead of reading them back from the envelope header. */
   uint32_t leaf_bound;
   uint32_t padding;
};

/* Node jobs per encoding workgroup, eight lanes each. */
#define HK_AGX3_NODE_JOBS_PER_GROUP 4u

#define HK_AGX3_LEAF_SUCCESS 0
#define HK_AGX3_LEAF_INVALID_COUNT 1
#define HK_AGX3_LEAF_NONFINITE 2
#define HK_AGX3_LEAF_RANGE 4
#define HK_AGX3_LEAF_UNSUPPORTED_GEOMETRY 8
#define HK_AGX3_NODE_LEAF 0
#define HK_AGX3_NODE_INNER 1
#define HK_AGX3_NODE_INSTANCES 2
/* Procedural (AABB) leaf cluster: 48-byte native bounding-box records. */
#define HK_AGX3_NODE_AABBS 3

/* Finish a single opaque triangle geometry after the node jobs. Bounds name
 * a vk_ir_node from the common builder; metadata offsets remain AS-relative. */
struct hk_agx3_envelope_job {
   REF(vk_ir_node) bounds;
   VOID_REF output_bvh;
   uint32_t end_slot;
   uint32_t primitive_count;
   uint32_t node_count;
   uint32_t depth;
   uint32_t opaque_build_word;
   uint32_t resource_id;
   uint32_t geometry_type;
   uint32_t leaf_bound;
};

#ifdef VULKAN
TYPE(hk_agx3_envelope_job, 8);
#endif

struct hk_agx3_envelope_args {
   REF(hk_agx3_envelope_job) jobs;
   REF(uint32_t) status;
   uint32_t job_count;
   uint32_t reserved;
   VOID_REF metadata;
   REF(vk_ir_header) ir_header;
   uint64_t retained_offset;
   uint32_t build_flags;
   uint32_t node_bound;
   uint32_t keep_retained;
   /* A refit: the prepare phase cleared the instance pointers already. */
   uint32_t refit;
};

#ifdef VULKAN
TYPE(hk_agx3_envelope_args, 8);
#endif

struct hk_agx3_envelope_batch_args {
   REF(hk_agx3_envelope_args) tasks;
   uint32_t task_count;
   uint32_t pad;
};

struct hk_m5_envelope_args {
   REF(hk_agx3_envelope_job) jobs;
   REF(uint32_t) status;
   uint32_t job_count;
   uint32_t padding;
   /* BUILD: the retained span for the single job, or zeros. */
   uint64_t retained_offset;
   uint64_t retained_bytes;
   /* UPDATE: one refit task per job, in the same order. */
   REF(hk_m5_refit_args) refits;
};

/* Scratch records for parallel binary-to-wide planning. Phases are separate
 * dispatches with storage barriers; no workgroup waits for another to run. */
struct hk_agx3_plan_node {
   uint32_t parent;
   uint32_t leaf_count; /* saturated at nine */
   uint32_t depth;
   uint32_t job;
};

struct hk_agx3_plan_state {
   /* The node encoding dispatch (VkDispatchIndirectCommand, workgroups of
    * HK_AGX3_NODE_JOBS_PER_GROUP jobs) follows this state, at
    * HK_AGX3_PLAN_ENCODE_DISPATCH; plan phase 4 writes it. */
   uint32_t job_count;
   uint32_t groups_y;
   uint32_t groups_z;
   uint32_t next_slot;
   uint32_t depth;
   uint32_t error;
   /* Leaf-job child offsets and positions handed out by the refit save
    * phase (see hk_agx3_retained_job). */
   /* M5 uses these words only in its retained copy of the state. They
    * contain the exact leaf-job count and the worklist format version.
    * Older M5 builds wrote zero to both words.
    */
   uint32_t saved_offsets;
   uint32_t saved_positions;
};

#define HK_M5_PLAN_LEAF_INDEX_VERSION 1u
#define HK_M5_DIRECT_REFIT_LEAF_INDEX_BIT (1u << 31)
#define HK_M5_DIRECT_REFIT_GRID_STRIDE 4u

#ifdef VULKAN
TYPE(hk_agx3_plan_node, 4);
TYPE(hk_agx3_plan_state, 4);
#endif

struct hk_agx3_plan_args {
   VOID_REF intermediate_bvh;
   REF(vk_ir_header) header;
   REF(hk_agx3_plan_node) nodes;
   REF(hk_agx3_leaf_job) jobs;
   REF(hk_agx3_envelope_job) envelope;
   REF(hk_agx3_plan_state) state;
   VOID_REF output_bvh;
   uint32_t root_offset;
   uint32_t leaf_bound;
   uint32_t node_bound;
   uint32_t slot_bound;
   uint32_t phase;
   uint32_t resource_id;
   uint32_t geometry_type;
   /* GEN1: phases 0..3 were replaced by a restored plan (an update): phase
    * 4 rebuilds the jobs from the records in nodes. Unused on M5. */
   uint32_t plan_restored;
   VOID_REF metadata;
   uint64_t retained_offset;
   uint32_t build_flags;
   uint32_t keep_retained;
   /* Nonzero to encode sibling triangle leaves that share an edge as one
    * native record (see hk_agx3_shared_edge); triangle geometry only. */
   uint32_t pairs;
   /* Nonzero when all triangle geometries in the build share the same
    * VK_GEOMETRY_OPAQUE_BIT_KHR flag, letting count_leaves() skip per-triangle
    * opacity reads. */
   uint32_t homogeneous_opacity;
};

/* Bytes of an M5 native bounding-box record (record class 4 in root word0
 * bits 5..7), packed at this stride in the leaf's child region: the marker
 * word (leaf type 24) at 0, the minimum at 4, the maximum at 16, the geometry
 * id with the opaque flag in bit 31 at 28, the primitive id at 32, its flags
 * word at 36 (bit 30: optional primitive data present) and the relative
 * primitive data pointer at 40. struct hk_agx3_m5_aabb_record spells it out
 * for the host. */
#define HK_AGX3_M5_AABB_RECORD_B 48u

/* An M5 QTB always covers a quad of lanes. For a partial quad only its
 * present children use the QTB, while the root records its actual capacity. */
#define HK_AGX3_M5_QTB_BLOCK_COUNT(children) (((children) + 3u) >> 2)
#define HK_AGX3_M5_QTB_BLOCK(child) ((child) >> 2)
#define HK_AGX3_M5_QTB_LANE(child) ((child) & 3u)

/* Finite extents have binary32 exponents in [0, 254]. QTB exponents range
 * from 1 to 247, so the step and its reciprocal are both normal. */
#define HK_AGX3_M5_QTB_EXPONENT(extent_exp) \
   ((extent_exp) > 8u ? (extent_exp) - 7u : 1u)
#define HK_AGX3_M5_QTB_INV_STEP_BITS(exponent) ((254u - (exponent)) << 23)

/* Six 7-bit coordinates above the low 22 header and index bits. The
 * high Y bound straddles the two dwords. */
#define HK_AGX3_M5_ROOT_BOUNDS_LO(hi) (((hi)[1] << 29) | ((hi)[2] << 22))
#define HK_AGX3_M5_ROOT_BOUNDS_HI(lo, hi) \
   (((lo)[0] << 25) | ((lo)[1] << 18) | ((lo)[2] << 11) | \
    ((hi)[0] << 4) | ((hi)[1] >> 3))

/* QTB coordinates run from vertex 3 to vertex 0, Z/Y/X within each. */
#define HK_AGX3_M5_QTB_WORD0(v3, v2) \
   ((v3)[2] | ((v3)[1] << 8) | ((v3)[0] << 16) | ((v2)[2] << 24))
#define HK_AGX3_M5_QTB_WORD1(v2, v1) \
   ((v2)[1] | ((v2)[0] << 8) | ((v1)[2] << 16) | ((v1)[1] << 24))
#define HK_AGX3_M5_QTB_WORD2(v1, v0) \
   ((v1)[0] | ((v0)[2] << 8) | ((v0)[1] << 16) | ((v0)[0] << 24))

#define HK_AGX3_PLAN_ENCODE_DISPATCH 32u /* bytes after hk_agx3_plan_state */
/* Single-workgroup fused planner limits (bvh/agx3_plan.comp).
 * 768 nodes (9 KiB shared scratch) keeps small TLAS/BLAS builds (<= 384 leaves)
 * on one workgroup without serializing larger multi-core builds like 1024-tri
 * BLAS (node_bound=2047) onto a single core. */
#define HK_AGX3_PLAN_FUSED_MAX_NODES 768u
#define HK_AGX3_PLAN_FUSED_GROUP_SIZE 256u
/* hk_agx3_plan_node.depth flags of an internal node whose two children are
 * triangles encoded as one record, and whether that record is opaque. */
#define HK_AGX3_PLAN_PAIR 0x80000000u
#define HK_AGX3_PLAN_PAIR_OPAQUE 0x40000000u
/* Set in a leaf job's triangle offset when it names such an internal node. */
#define HK_AGX3_LEAF_PAIR_OFFSET 1u
#define HK_AGX3_PLAN_INDEX 1
#define HK_AGX3_PLAN_CYCLE 2
#define HK_AGX3_PLAN_ALLOCATION 4
#define HK_AGX3_PLAN_SHAPE 8
#define HK_AGX3_PLAN_EMPTY 16

#ifdef VULKAN
/* A native triangle record holds two triangles that share an edge with
 * opposite directions, as neighbours in a consistently wound mesh do. Edge
 * e of a triangle runs from its vertex e to vertex e + 1. Returns
 * e_a | e_b << 2 for the first such edge pair, or ~0u when there is none. */
uint
hk_agx3_shared_edge(vec3 a[3], vec3 b[3])
{
   for (uint ea = 0; ea < 3; ++ea)
      for (uint eb = 0; eb < 3; ++eb)
         if (all(equal(a[ea], b[(eb + 1u) % 3u])) &&
             all(equal(a[(ea + 1u) % 3u], b[eb])))
            return ea | (eb << 2);
   return ~0u;
}
#endif

#endif /* HK_BVH_BUILD_INTERFACE_H */
