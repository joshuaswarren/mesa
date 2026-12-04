/* SPDX-License-Identifier: MIT */

#undef NDEBUG
#include "vulkan/runtime/bvh/vk_bvh_defines.h"
#include "util/macros.h"
#include <assert.h>
#include <math.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>

/* Reference CPU mirrors of morton_sort.comp / vk_bvh_helpers.h / lbvh_main.comp /
 * hploc_internal.comp packed64 helpers. */
static uint64_t
ref_expand_bits16(uint32_t x)
{
   x = (x | (x << 16)) & 0xff0000ffu;
   uint64_t v = (uint64_t)x;
   v = (v | (v << 8)) & 0x000000f00f00f00full;
   v = (v | (v << 4)) & 0x00000c30c30c30c3ull;
   v = (v | (v << 2)) & 0x0000249249249249ull;
   return v;
}

static uint64_t
ref_morton_code48(uint32_t x, uint32_t y, uint32_t z)
{
   return (ref_expand_bits16(x) << 2) | (ref_expand_bits16(y) << 1) |
          ref_expand_bits16(z);
}

static float
ref_clamp_norm(float v)
{
   if (isnan(v))
      return 0.0f;
   if (v < 0.0f)
      return 0.0f;
   if (v > 1.0f)
      return 1.0f;
   return v;
}

static uint64_t
ref_pack_key64(float nx, float ny, float nz, uint32_t ir_id, uint32_t leaf_index)
{
   if (ir_id == VK_BVH_INVALID_NODE)
      return UINT64_MAX;

   nx = ref_clamp_norm(nx);
   ny = ref_clamp_norm(ny);
   nz = ref_clamp_norm(nz);
   uint64_t morton = ref_morton_code48((uint32_t)(nx * 65535.0f),
                                       (uint32_t)(ny * 65535.0f),
                                       (uint32_t)(nz * 65535.0f));
   return (morton << 16) | (uint64_t)(leaf_index & 0xFFFFu);
}

static uint32_t
ref_unpack_packed64_id(uint64_t packed, uint32_t ir_stride, uint32_t ir_type,
                       bool morton17)
{
   uint32_t mask = morton17 ? VK_PACKED64_MORTON17_LEAF_MASK : VK_PACKED64_INVALID_LEAF;
   uint32_t leaf_index = (uint32_t)packed & mask;
   if (morton17 ? packed == UINT64_MAX : leaf_index == VK_PACKED64_INVALID_LEAF)
      return VK_BVH_INVALID_NODE;
   return (leaf_index * ir_stride) | ir_type;
}

static int
cmp_u64(const void *a, const void *b)
{
   uint64_t x = *(const uint64_t *)a;
   uint64_t y = *(const uint64_t *)b;
   return (x > y) - (x < y);
}

static int32_t
ref_find_msb64(uint64_t x)
{
   if (x == 0)
      return -1;
   return 63 - __builtin_clzll(x);
}

static int32_t
ref_lbvh_lcp_packed64(const uint64_t *keys, int32_t i, int32_t j, uint32_t n)
{
   if (j < 0 || (uint32_t)j >= n)
      return -1;
   uint64_t diff = keys[i] ^ keys[j];
   int32_t ret = 0;
   if (keys[i] == keys[j]) {
      ret += 64;
      diff = (uint64_t)(i ^ j);
   }
   return ret + 63 - ref_find_msb64(diff);
}

static uint32_t
ref_hploc_delta_packed64(const uint64_t *keys, uint32_t index)
{
   uint64_t diff = keys[index] ^ keys[index + 1];
   if (diff != 0)
      return 32u + (uint32_t)ref_find_msb64(diff);
   return (uint32_t)(31 - __builtin_clz(index ^ (index + 1)));
}

static void
verify_lbvh_packed64_case(uint32_t leaf_count, uint32_t seed, bool force_dupes,
                          bool inject_inactive)
{
   const uint32_t ir_stride = sizeof(struct vk_ir_instance_node);
   const uint32_t ir_type = vk_ir_node_instance;
   uint64_t *keys = leaf_count ? calloc(leaf_count, sizeof(uint64_t)) : NULL;
   uint32_t *expected_active =
      leaf_count ? calloc(leaf_count, sizeof(uint32_t)) : NULL;
   uint32_t active_count = 0;
   uint32_t rng = seed;

   for (uint32_t i = 0; i < leaf_count; ++i) {
      rng = rng * 1664525u + 1013904223u;
      bool inactive = inject_inactive && ((rng & 3u) == 0u);
      if (inactive) {
         keys[i] = ref_pack_key64(0.5f, 0.5f, 0.5f, VK_BVH_INVALID_NODE, i);
         assert(keys[i] == UINT64_MAX);
         assert(ref_unpack_packed64_id(keys[i], ir_stride, ir_type, false) ==
                VK_BVH_INVALID_NODE);
      } else {
         float x = force_dupes ? ((i & 7u) ? 0.5f : 1.0f)
                               : (float)(rng & 0xFFFFu) / 65535.0f;
         rng = rng * 1664525u + 1013904223u;
         float y = force_dupes ? 0.5f : (float)(rng & 0xFFFFu) / 65535.0f;
         rng = rng * 1664525u + 1013904223u;
         float z = force_dupes ? 0.5f : (float)(rng & 0xFFFFu) / 65535.0f;
         uint32_t ir_id = (i * ir_stride) | ir_type;
         keys[i] = ref_pack_key64(x, y, z, ir_id, i);
         assert(keys[i] < UINT64_MAX);
         assert(ref_unpack_packed64_id(keys[i], ir_stride, ir_type, false) == ir_id);
         expected_active[i] = 1;
         active_count++;
      }
   }

   if (leaf_count > 1)
      qsort(keys, leaf_count, sizeof(uint64_t), cmp_u64);

   /* All active leaves sort strictly ascending before all inactive leaves. */
   for (uint32_t i = 0; i < active_count; ++i) {
      assert(keys[i] < UINT64_MAX);
      assert((keys[i] & 0xFFFFu) < leaf_count);
      if (i > 0)
         assert(keys[i - 1] < keys[i]);
   }
   for (uint32_t i = active_count; i < leaf_count; ++i) {
      assert(keys[i] == UINT64_MAX);
      assert(ref_unpack_packed64_id(keys[i], ir_stride, ir_type, false) ==
             VK_BVH_INVALID_NODE);
   }

   if (active_count <= 1) {
      if (active_count == 1) {
         uint32_t id = ref_unpack_packed64_id(keys[0], ir_stride, ir_type, false);
         uint32_t idx = (id & ~3u) / ir_stride;
         assert((id & 3u) == ir_type && idx < leaf_count && expected_active[idx]);
      }
      free(keys);
      free(expected_active);
      return;
   }

   /* Run Karras LBVH (exact mirror of lbvh_main.comp). */
   const uint32_t internal_count = active_count - 1;
   uint32_t *parent = calloc(internal_count, sizeof(uint32_t));
   uint32_t *leaf_seen = calloc(leaf_count, sizeof(uint32_t));
   uint32_t *internal_seen = calloc(internal_count, sizeof(uint32_t));
   for (uint32_t i = 0; i < internal_count; ++i)
      parent[i] = VK_BVH_INVALID_NODE;

   for (int32_t id = 0; id < (int32_t)internal_count; ++id) {
      int32_t left_lcp = ref_lbvh_lcp_packed64(keys, id, id - 1, active_count);
      int32_t right_lcp = ref_lbvh_lcp_packed64(keys, id, id + 1, active_count);
      int32_t dir = right_lcp > left_lcp ? 1 : -1;
      int32_t lcp_min = left_lcp < right_lcp ? left_lcp : right_lcp;

      int32_t lmax = 128;
      while (ref_lbvh_lcp_packed64(keys, id, id + dir * lmax, active_count) > lcp_min)
         lmax *= 2;

      int32_t length = 0;
      for (int32_t t = lmax / 2; t >= 1; t /= 2) {
         if (ref_lbvh_lcp_packed64(keys, id, id + (length + t) * dir, active_count) > lcp_min)
            length += t;
      }
      int32_t other_end = id + length * dir;
      int32_t lcp_node = ref_lbvh_lcp_packed64(keys, id, other_end, active_count);
      int32_t child_range = 0;
      for (int32_t diff = 2; diff < 2 * length; diff *= 2) {
         int32_t t = (length + diff - 1) / diff;
         if (ref_lbvh_lcp_packed64(keys, id, id + (child_range + t) * dir, active_count) > lcp_node)
            child_range += t;
      }
      int32_t child_split = id + child_range * dir;
      int32_t left = child_split + (dir < 0 ? dir : 0);
      int32_t right = left + 1;
      int32_t lo = id < other_end ? id : other_end;
      int32_t hi = id > other_end ? id : other_end;
      assert(left >= lo && right <= hi);

      bool left_leaf = (lo == left);
      bool right_leaf = (hi == right);

      if (left_leaf) {
         uint32_t lid = ref_unpack_packed64_id(keys[left], ir_stride, ir_type, false);
         assert(lid != VK_BVH_INVALID_NODE && (lid & 3u) == ir_type);
         uint32_t orig = (lid & ~3u) / ir_stride;
         assert(orig < leaf_count && expected_active[orig]);
         leaf_seen[orig]++;
      } else {
         assert(left >= 0 && (uint32_t)left < internal_count);
         parent[left] = (uint32_t)id;
         internal_seen[left]++;
      }

      if (right_leaf) {
         uint32_t rid = ref_unpack_packed64_id(keys[right], ir_stride, ir_type, false);
         assert(rid != VK_BVH_INVALID_NODE && (rid & 3u) == ir_type);
         uint32_t orig = (rid & ~3u) / ir_stride;
         assert(orig < leaf_count && expected_active[orig]);
         leaf_seen[orig]++;
      } else {
         assert(right >= 0 && (uint32_t)right < internal_count);
         parent[right] = (uint32_t)id;
         internal_seen[right]++;
      }
   }

   for (uint32_t i = 0; i < leaf_count; ++i)
      assert(leaf_seen[i] == expected_active[i]);
   assert(internal_seen[0] == 0 && parent[0] == VK_BVH_INVALID_NODE);
   for (uint32_t i = 1; i < internal_count; ++i)
      assert(internal_seen[i] == 1 && parent[i] != VK_BVH_INVALID_NODE);

   free(parent);
   free(leaf_seen);
   free(internal_seen);
   free(keys);
   free(expected_active);
}

/* Verify H-PLOC radix-tree traversal + cluster_ids split invariant:
 * child ranges with index_range <= cluster_threshold read original leaves from
 * read-only args.ids, while larger child ranges read merged 32-bit IR node IDs
 * from args.cluster_ids (the other sort ping-pong buffer). */
struct ref_hploc_node {
   uint32_t child[2];
};

static uint32_t
ref_hploc_build_rec(const uint64_t *keys, uint32_t *cluster_ids,
                    uint32_t start, uint32_t end, uint32_t active_leaf_count,
                    uint32_t cluster_threshold, uint32_t ir_stride,
                    uint32_t ir_type, uint32_t internal_base,
                    struct ref_hploc_node *nodes, uint32_t *internal_alloc,
                    uint32_t *read_ids_hits, uint32_t *read_cluster_hits)
{
   assert(start <= end);
   if (start == end)
      return 0;

   /* Find split point with maximum delta in [start, end - 1]. */
   uint32_t split = start;
   uint32_t best_delta = ref_hploc_delta_packed64(keys, start);
   for (uint32_t i = start + 1; i < end; ++i) {
      uint32_t d = ref_hploc_delta_packed64(keys, i);
      assert(d != best_delta || i != split);
      if (d > best_delta) {
         best_delta = d;
         split = i;
      }
   }

   ref_hploc_build_rec(keys, cluster_ids, start, split, active_leaf_count,
                       cluster_threshold, ir_stride, ir_type, internal_base,
                       nodes, internal_alloc, read_ids_hits, read_cluster_hits);
   ref_hploc_build_rec(keys, cluster_ids, split + 1, end, active_leaf_count,
                       cluster_threshold, ir_stride, ir_type, internal_base,
                       nodes, internal_alloc, read_ids_hits, read_cluster_hits);

   uint32_t range_size = end - start + 1;
   bool is_root = (range_size == active_leaf_count);
   if (!is_root && range_size <= cluster_threshold)
      return 0;

   uint32_t left_range = split + 1 - start;
   uint32_t right_range = end - split;
   uint32_t local_ids[32];
   uint32_t count = 0;

   /* Exact mirror of hploc_internal.comp cluster load. */
   for (uint32_t lane = 0; lane < cluster_threshold; ++lane) {
      if (lane < left_range) {
         uint32_t id;
         if (left_range > cluster_threshold) {
            id = cluster_ids[start + lane];
            (*read_cluster_hits)++;
         } else {
            id = ref_unpack_packed64_id(keys[start + lane], ir_stride, ir_type, false);
            (*read_ids_hits)++;
         }
         if (id != VK_BVH_INVALID_NODE)
            local_ids[count++] = id;
      }
   }
   for (uint32_t lane = 0; lane < cluster_threshold; ++lane) {
      if (lane < right_range) {
         uint32_t id;
         if (right_range > cluster_threshold) {
            id = cluster_ids[split + 1 + lane];
            (*read_cluster_hits)++;
         } else {
            id = ref_unpack_packed64_id(keys[split + 1 + lane], ir_stride, ir_type, false);
            (*read_ids_hits)++;
         }
         if (id != VK_BVH_INVALID_NODE)
            local_ids[count++] = id;
      }
   }

   /* Merge pairs down to target (1 at root, <= cluster_threshold otherwise). */
   uint32_t target = is_root ? 1u : cluster_threshold;
   assert(count >= target);
   while (count > target) {
      uint32_t idx = (*internal_alloc)++;
      nodes[idx].child[0] = local_ids[count - 2];
      nodes[idx].child[1] = local_ids[count - 1];
      uint32_t dst_offset = internal_base + idx * sizeof(struct vk_ir_box_node);
      local_ids[count - 2] = dst_offset | vk_ir_node_internal;
      count--;
   }

   /* Exact mirror of hploc_internal.comp writeback into cluster_ids. */
   uint32_t write_n = range_size < cluster_threshold ? range_size : cluster_threshold;
   for (uint32_t lane = 0; lane < write_n; ++lane) {
      cluster_ids[start + lane] =
         lane < count ? local_ids[lane] : VK_BVH_INVALID_NODE;
   }
   return local_ids[0];
}

static void
ref_count_hploc_leaves(const struct ref_hploc_node *nodes, uint32_t node_id,
                       uint32_t internal_base, uint32_t ir_stride,
                       uint32_t ir_type, uint32_t leaf_count,
                       uint32_t *leaf_seen)
{
   assert(node_id != VK_BVH_INVALID_NODE);
   uint32_t type = node_id & 3u;
   uint32_t off = node_id & ~3u;
   if (type == ir_type) {
      assert(off % ir_stride == 0);
      uint32_t orig = off / ir_stride;
      assert(orig < leaf_count);
      leaf_seen[orig]++;
   } else {
      assert(type == vk_ir_node_internal);
      assert(off >= internal_base);
      uint32_t idx = (off - internal_base) / sizeof(struct vk_ir_box_node);
      ref_count_hploc_leaves(nodes, nodes[idx].child[0], internal_base,
                             ir_stride, ir_type, leaf_count, leaf_seen);
      ref_count_hploc_leaves(nodes, nodes[idx].child[1], internal_base,
                             ir_stride, ir_type, leaf_count, leaf_seen);
   }
}

static void
verify_hploc_packed64_case(uint32_t leaf_count, uint32_t seed, bool force_dupes,
                           bool inject_inactive)
{
   const uint32_t ir_stride = sizeof(struct vk_ir_instance_node);
   const uint32_t ir_type = vk_ir_node_instance;
   const uint32_t cluster_threshold = 16u; /* SUBGROUP_SIZE / 2 on G17S */
   const uint32_t internal_base = leaf_count * ir_stride;

   uint64_t *keys = leaf_count ? calloc(leaf_count, sizeof(uint64_t)) : NULL;
   uint64_t *keys_copy = leaf_count ? calloc(leaf_count, sizeof(uint64_t)) : NULL;
   uint32_t *cluster_ids = leaf_count ? calloc(leaf_count, sizeof(uint32_t)) : NULL;
   uint32_t *expected_active = leaf_count ? calloc(leaf_count, sizeof(uint32_t)) : NULL;
   uint32_t active_count = 0;
   uint32_t rng = seed;

   for (uint32_t i = 0; i < leaf_count; ++i) {
      cluster_ids[i] = 0xDEADBEEFu; /* poison to catch any uninitialized read */
      rng = rng * 1664525u + 1013904223u;
      bool inactive = inject_inactive && ((rng & 3u) == 0u);
      if (inactive) {
         keys[i] = ref_pack_key64(0.25f, 0.25f, 0.25f, VK_BVH_INVALID_NODE, i);
      } else {
         float x = force_dupes ? 0.5f : (float)(rng & 0xFFFFu) / 65535.0f;
         rng = rng * 1664525u + 1013904223u;
         float y = force_dupes ? ((i & 3u) ? 0.5f : 0.25f)
                               : (float)(rng & 0xFFFFu) / 65535.0f;
         rng = rng * 1664525u + 1013904223u;
         float z = force_dupes ? 0.5f : (float)(rng & 0xFFFFu) / 65535.0f;
         uint32_t ir_id = (i * ir_stride) | ir_type;
         keys[i] = ref_pack_key64(x, y, z, ir_id, i);
         expected_active[i] = 1;
         active_count++;
      }
   }

   if (leaf_count > 1)
      qsort(keys, leaf_count, sizeof(uint64_t), cmp_u64);
   if (leaf_count)
      memcpy(keys_copy, keys, leaf_count * sizeof(uint64_t));

   if (active_count >= 2) {
      struct ref_hploc_node *nodes =
         calloc(active_count - 1, sizeof(struct ref_hploc_node));
      uint32_t internal_alloc = 0;
      uint32_t read_ids_hits = 0, read_cluster_hits = 0;
      uint32_t root = ref_hploc_build_rec(
         keys, cluster_ids, 0, active_count - 1, active_count,
         cluster_threshold, ir_stride, ir_type, internal_base,
         nodes, &internal_alloc, &read_ids_hits, &read_cluster_hits);

      assert(internal_alloc == active_count - 1);
      assert(read_ids_hits == active_count);
      if (active_count > cluster_threshold)
         assert(read_cluster_hits > 0 || active_count <= 2 * cluster_threshold);
      /* args.ids must remain completely immutable. */
      assert(memcmp(keys, keys_copy, leaf_count * sizeof(uint64_t)) == 0);

      uint32_t *leaf_seen = calloc(leaf_count, sizeof(uint32_t));
      ref_count_hploc_leaves(nodes, root, internal_base, ir_stride, ir_type,
                             leaf_count, leaf_seen);
      for (uint32_t i = 0; i < leaf_count; ++i)
         assert(leaf_seen[i] == expected_active[i]);
      free(leaf_seen);
      free(nodes);
   }

   free(keys);
   free(keys_copy);
   free(cluster_ids);
   free(expected_active);
}

static uint32_t
ref_morton_component8(uint32_t x)
{
   x = (x * 0x00000101u) & 0x0F00F00Fu;
   x = (x * 0x00000011u) & 0xC30C30C3u;
   x = (x * 0x00000005u) & 0x49249249u;
   return x;
}

static uint64_t
ref_pack_key64_u32(uint32_t qx, uint32_t qy, uint32_t qz, uint32_t leaf_index,
                   bool morton17)
{
   uint32_t extra = 0;
   if (morton17) {
      extra = ((qx & 1u) << 15) | ((qy & 1u) << 14) | ((qz & 1u) << 13);
      qx >>= 1;
      qy >>= 1;
      qz >>= 1;
   }
   uint32_t m_hi = (ref_morton_component8(qx >> 8) << 2) |
                   (ref_morton_component8(qy >> 8) << 1) |
                   ref_morton_component8(qz >> 8);
   uint32_t m_lo = (ref_morton_component8(qx & 0xFFu) << 2) |
                   (ref_morton_component8(qy & 0xFFu) << 1) |
                   ref_morton_component8(qz & 0xFFu);
   uint32_t lo = (m_lo << 16) | extra | leaf_index;
   uint32_t hi = (m_hi << 8) | (m_lo >> 16);
   uint64_t key = ((uint64_t)hi << 32) | lo;
   return morton17 && key == UINT64_MAX
      ? key ^ VK_PACKED64_MORTON17_MAX_LEAVES : key;
}

static uint32_t
ref_hploc_delta_packed64_u32(const uint64_t *keys, uint32_t index)
{
   uint32_t l_lo = (uint32_t)keys[index];
   uint32_t l_hi = (uint32_t)(keys[index] >> 32);
   uint32_t r_lo = (uint32_t)keys[index + 1];
   uint32_t r_hi = (uint32_t)(keys[index + 1] >> 32);
   uint32_t diff_hi = l_hi ^ r_hi;
   uint32_t diff_lo = l_lo ^ r_lo;
   return diff_hi != 0u ? (64u + (uint32_t)(31 - __builtin_clz(diff_hi)))
                        : (32u + (uint32_t)(31 - __builtin_clz(diff_lo)));
}

static int32_t
ref_lbvh_lcp_packed64_u32(const uint64_t *keys, int32_t i, int32_t j, uint32_t n)
{
   if (j < 0 || (uint32_t)j >= n)
      return -1;
   uint32_t diff_hi = (uint32_t)(keys[i] >> 32) ^ (uint32_t)(keys[j] >> 32);
   uint32_t diff_lo = (uint32_t)keys[i] ^ (uint32_t)keys[j];
   return diff_hi != 0u ? (31 - (31 - __builtin_clz(diff_hi)))
                        : (63 - (31 - __builtin_clz(diff_lo)));
}

/* Exact CPU simulation of morton_sort.comp (WG=512, KVS_PER_THREAD=2,
 * subgroup=32) for packed64 keys and multi-pass per_wg_merge. */
enum {
   SIM_WG_SIZE = 512,
   SIM_KVS_PER_THREAD = 2,
   SIM_SUBGROUP_SIZE = 32,
   SIM_KEYVALS_PER_WG = SIM_WG_SIZE * SIM_KVS_PER_THREAD,
};

static inline bool
sim_compare_packed64(uint64_t a, uint64_t b)
{
   uint32_t a_hi = (uint32_t)(a >> 32), a_lo = (uint32_t)a;
   uint32_t b_hi = (uint32_t)(b >> 32), b_lo = (uint32_t)b;
   return a_hi != b_hi ? a_hi < b_hi : a_lo < b_lo;
}

static uint32_t
sim_find_first_src_elem(const uint64_t *buf, uint32_t buf_len,
                        uint32_t src_a_start, uint32_t src_a_len,
                        uint32_t src_b_start, uint32_t src_b_len,
                        uint32_t first_dst_elem)
{
   uint32_t first_a_max = src_a_len < first_dst_elem ? src_a_len : first_dst_elem;
   uint32_t first_a_min = first_dst_elem > src_b_len ? (first_dst_elem - src_b_len) : 0u;
   while (first_a_min < first_a_max) {
      uint32_t mid = (first_a_min + first_a_max) / 2u;
      uint32_t a_idx = src_a_start + mid;
      uint32_t b_idx = src_b_start + first_dst_elem - 1u - mid;
      assert(a_idx < buf_len && b_idx < buf_len);
      if (sim_compare_packed64(buf[a_idx], buf[b_idx]))
         first_a_min = mid + 1u;
      else
         first_a_max = mid;
   }
   return first_a_min;
}

static void
sim_merge_shared_kv_list(uint64_t local_kvs[SIM_WG_SIZE][SIM_KVS_PER_THREAD],
                         const uint64_t shared_kvs[SIM_KEYVALS_PER_WG],
                         uint32_t lid, uint32_t dst_threads_per_list,
                         uint32_t src_a_start, uint32_t src_a_len,
                         uint32_t src_b_start, uint32_t src_b_len)
{
   uint32_t dst_thread_index = lid & (dst_threads_per_list - 1u);
   uint32_t first_dst_elem = dst_thread_index * SIM_KVS_PER_THREAD;
   uint32_t total_len = src_a_len + src_b_len;
   if (first_dst_elem >= total_len)
      return;

   uint32_t first_a = sim_find_first_src_elem(
      shared_kvs, SIM_KEYVALS_PER_WG, src_a_start, src_a_len,
      src_b_start, src_b_len, first_dst_elem);
   uint32_t first_b = first_dst_elem - first_a;

   assert(src_a_len && src_b_len);
   uint32_t last_a = src_a_start + src_a_len - 1u;
   uint32_t last_b = src_b_start + src_b_len - 1u;
   assert(last_a < SIM_KEYVALS_PER_WG && last_b < SIM_KEYVALS_PER_WG);
   uint32_t a_index = MIN2(src_a_start + first_a, last_a);
   uint32_t b_index = MIN2(src_b_start + first_b, last_b);
   uint64_t a_key = shared_kvs[a_index];
   uint64_t b_key = shared_kvs[b_index];

   for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
      if (first_dst_elem + i >= total_len)
         break;

      bool pick_a;
      if (first_b >= src_b_len)
         pick_a = true;
      else if (first_a >= src_a_len)
         pick_a = false;
      else
         pick_a = sim_compare_packed64(a_key, b_key);

      local_kvs[lid][i] = pick_a ? a_key : b_key;

      if (i + 1u < SIM_KVS_PER_THREAD) {
         if (pick_a)
            ++first_a;
         else
            ++first_b;
         uint32_t next_idx = pick_a ? MIN2(src_a_start + first_a, last_a)
                                    : MIN2(src_b_start + first_b, last_b);
         uint64_t next_key = shared_kvs[next_idx];
         a_key = pick_a ? next_key : a_key;
         b_key = pick_a ? b_key : next_key;
      }
   }
}

static void
sim_morton_sort_packed64(const uint64_t *in_keys, uint64_t *out_keys, uint32_t kv_count)
{
   if (kv_count == 0u)
      return;

   uint32_t num_wgs = (kv_count + SIM_KEYVALS_PER_WG - 1u) / SIM_KEYVALS_PER_WG;
   uint64_t *buf_odd = calloc(kv_count, sizeof(uint64_t));
   uint64_t *buf_even = calloc(kv_count, sizeof(uint64_t));

   /* Pass 0: per-workgroup bitonic + intra_wg_merge. */
   for (uint32_t wg = 0; wg < num_wgs; ++wg) {
      uint64_t local_kvs[SIM_WG_SIZE][SIM_KVS_PER_THREAD];
      uint64_t shared_kvs[SIM_KEYVALS_PER_WG];
      memset(shared_kvs, 0xCC, sizeof(shared_kvs));

      uint32_t wg_base = wg * SIM_KEYVALS_PER_WG;
      uint32_t wg_kv_count = kv_count > wg_base ? (kv_count - wg_base) : 0u;
      if (wg_kv_count > SIM_KEYVALS_PER_WG)
         wg_kv_count = SIM_KEYVALS_PER_WG;

      for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
         uint32_t base = wg_base + lid * SIM_KVS_PER_THREAD;
         for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
            uint32_t idx = base + i;
            local_kvs[lid][i] = idx < kv_count ? in_keys[idx] : UINT64_MAX;
         }
      }

      /* Subgroup bitonic merge with sentinel-subgroup skip. */
      for (uint32_t sg = 0; sg < SIM_WG_SIZE / SIM_SUBGROUP_SIZE; ++sg) {
         uint32_t sg_base_lid = sg * SIM_SUBGROUP_SIZE;
         if (sg_base_lid * SIM_KVS_PER_THREAD >= wg_kv_count)
            continue;
         for (uint32_t dst_w = 2u; dst_w <= SIM_SUBGROUP_SIZE * SIM_KVS_PER_THREAD; dst_w *= 2u) {
            for (uint32_t delta_div = 2u; delta_div <= dst_w; delta_div *= 2u) {
               uint32_t delta = dst_w / delta_div;
               uint64_t next_sg[SIM_SUBGROUP_SIZE][SIM_KVS_PER_THREAD];
               for (uint32_t lane = 0; lane < SIM_SUBGROUP_SIZE; ++lane) {
                  uint32_t lid = sg_base_lid + lane;
                  for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
                     uint64_t test_kv;
                     uint32_t input_idx = lane * SIM_KVS_PER_THREAD + i;
                     if (delta >= SIM_KVS_PER_THREAD)
                        test_kv = local_kvs[sg_base_lid + (lane ^ (delta / SIM_KVS_PER_THREAD))][i];
                     else
                        test_kv = local_kvs[lid][i ^ delta];
                     bool flip = (input_idx & dst_w) != 0u;
                     if ((input_idx & delta) != 0u)
                        flip = !flip;
                     bool cmp = sim_compare_packed64(test_kv, local_kvs[lid][i]) != flip;
                     next_sg[lane][i] = cmp ? test_kv : local_kvs[lid][i];
                  }
               }
               for (uint32_t lane = 0; lane < SIM_SUBGROUP_SIZE; ++lane)
                  for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i)
                     local_kvs[sg_base_lid + lane][i] = next_sg[lane][i];
            }
         }
      }

      /* Clamped intra_wg_merge. */
      for (uint32_t mult = SIM_SUBGROUP_SIZE * 2u; mult <= SIM_WG_SIZE; mult *= 2u) {
         if ((mult >> 1) * SIM_KVS_PER_THREAD >= wg_kv_count)
            break;
         uint32_t src_list_len = (mult >> 1) * SIM_KVS_PER_THREAD;
         for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
            uint32_t src_a_start = (lid & ~(mult - 1u)) * SIM_KVS_PER_THREAD;
            uint32_t src_b_start = src_a_start + src_list_len;
            uint32_t real_b_len = wg_kv_count > src_b_start ? (wg_kv_count - src_b_start) : 0u;
            if (real_b_len > src_list_len)
               real_b_len = src_list_len;
            if (real_b_len > 0u) {
               uint32_t base = lid * SIM_KVS_PER_THREAD;
               if (base < wg_kv_count) {
                  for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i)
                     shared_kvs[base + i] = local_kvs[lid][i];
               }
            }
         }
         for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
            uint32_t src_a_start = (lid & ~(mult - 1u)) * SIM_KVS_PER_THREAD;
            uint32_t src_b_start = src_a_start + src_list_len;
            uint32_t real_a_len = wg_kv_count > src_a_start ? (wg_kv_count - src_a_start) : 0u;
            if (real_a_len > src_list_len)
               real_a_len = src_list_len;
            uint32_t real_b_len = wg_kv_count > src_b_start ? (wg_kv_count - src_b_start) : 0u;
            if (real_b_len > src_list_len)
               real_b_len = src_list_len;
            if (real_b_len > 0u) {
               sim_merge_shared_kv_list(local_kvs, shared_kvs, lid, mult,
                                        src_a_start, real_a_len,
                                        src_b_start, real_b_len);
            }
         }
      }

      for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
         for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
            uint32_t iter_idx = lid * SIM_KVS_PER_THREAD + i;
            if (iter_idx < kv_count - wg_base)
               buf_odd[wg_base + iter_idx] = local_kvs[lid][i];
         }
      }
   }

   /* Passes 1..: per_wg_merge. */
   uint32_t pass = 0;
   while ((1u << pass) < num_wgs) {
      ++pass;
      bool pass_even = (pass & 1u) == 0u;
      const uint64_t *cur_in = pass_even ? buf_even : buf_odd;
      uint64_t *cur_out = pass_even ? buf_odd : buf_even;
      uint32_t dst_wgs_per_list = 1u << pass;
      uint32_t src_list_len = (dst_wgs_per_list >> 1) * SIM_KEYVALS_PER_WG;

      for (uint32_t wg = 0; wg < num_wgs; ++wg) {
         uint32_t dst_list_start = (wg & ~(dst_wgs_per_list - 1u)) * SIM_KEYVALS_PER_WG;
         uint32_t dst_wg_in_list = wg & (dst_wgs_per_list - 1u);
         uint32_t first_dst_elem = dst_wg_in_list * SIM_KEYVALS_PER_WG;
         uint32_t elem_start = dst_list_start + first_dst_elem;
         if (elem_start > kv_count)
            elem_start = kv_count;
         uint32_t items_to_write = kv_count - elem_start;
         if (items_to_write > SIM_KEYVALS_PER_WG)
            items_to_write = SIM_KEYVALS_PER_WG;

         uint32_t src_a_start = dst_list_start;
         uint32_t src_a_len = kv_count - src_a_start;
         if (src_a_len > src_list_len)
            src_a_len = src_list_len;
         uint32_t src_b_start = src_a_start + src_a_len;
         uint32_t src_b_len = kv_count - src_b_start;
         if (src_b_len > src_list_len)
            src_b_len = src_list_len;

         uint32_t first_a = sim_find_first_src_elem(
            cur_in, kv_count, src_a_start, src_a_len, src_b_start, src_b_len,
            first_dst_elem);
         uint32_t first_b = first_dst_elem - first_a;
         uint32_t next_a = sim_find_first_src_elem(
            cur_in, kv_count, src_a_start, src_a_len, src_b_start, src_b_len,
            first_dst_elem + items_to_write);
         uint32_t next_b = (first_dst_elem + items_to_write) - next_a;

         uint32_t merge_a_len = next_a - first_a;
         uint32_t merge_b_len = next_b - first_b;
         assert(merge_a_len + merge_b_len == items_to_write);

         uint64_t local_kvs[SIM_WG_SIZE][SIM_KVS_PER_THREAD];
         for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
            uint32_t first_idx = lid * SIM_KVS_PER_THREAD;
            for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
               uint32_t iter_idx = first_idx + i;
               if (iter_idx < merge_a_len)
                  local_kvs[lid][i] = cur_in[src_a_start + first_a + iter_idx];
               else if (iter_idx < merge_a_len + merge_b_len)
                  local_kvs[lid][i] = cur_in[src_b_start + first_b + (iter_idx - merge_a_len)];
               else
                  local_kvs[lid][i] = UINT64_MAX;
            }
         }

         if (merge_a_len > 0u && merge_b_len > 0u) {
            uint64_t shared_kvs[SIM_KEYVALS_PER_WG];
            memset(shared_kvs, 0xCC, sizeof(shared_kvs));
            for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
               uint32_t base = lid * SIM_KVS_PER_THREAD;
               if (base < merge_a_len + merge_b_len) {
                  for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i)
                     shared_kvs[base + i] = local_kvs[lid][i];
               }
            }
            for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
               sim_merge_shared_kv_list(local_kvs, shared_kvs, lid, SIM_WG_SIZE,
                                        0u, merge_a_len, merge_a_len, merge_b_len);
            }
         }

         for (uint32_t lid = 0; lid < SIM_WG_SIZE; ++lid) {
            for (uint32_t i = 0; i < SIM_KVS_PER_THREAD; ++i) {
               uint32_t iter_idx = lid * SIM_KVS_PER_THREAD + i;
               if (iter_idx < items_to_write)
                  cur_out[dst_list_start + first_dst_elem + iter_idx] = local_kvs[lid][i];
            }
         }
      }
   }

   const uint64_t *final_buf = ((pass & 1u) == 0u) ? buf_odd : buf_even;
   memcpy(out_keys, final_buf, kv_count * sizeof(uint64_t));
   free(buf_odd);
   free(buf_even);
}

static void
verify_morton_sort_packed64_sim(uint32_t n, uint32_t mode, bool morton17)
{
   uint64_t *in_keys = n ? calloc(n, sizeof(uint64_t)) : NULL;
   uint64_t *got = n ? calloc(n, sizeof(uint64_t)) : NULL;
   uint64_t *expect = n ? calloc(n, sizeof(uint64_t)) : NULL;
   uint32_t rng = 0x9e3779b9u ^ (n * 2654435761u) ^ (mode * 1664525u);

   for (uint32_t i = 0; i < n; ++i) {
      if (morton17 && i == VK_PACKED64_MORTON17_LEAF_MASK) {
         /* Force the last active ID into the corner that abuts padding. */
         in_keys[i] = ref_pack_key64_u32(0x1FFFFu, 0x1FFFFu, 0x1FFFFu, i, true);
      } else if (mode == 0u) {
         /* Random active keys. */
         rng = rng * 1664525u + 1013904223u;
         uint32_t qx = rng >> (morton17 ? 15 : 16);
         rng = rng * 1664525u + 1013904223u;
         uint32_t qy = rng >> (morton17 ? 15 : 16);
         rng = rng * 1664525u + 1013904223u;
         uint32_t qz = rng >> (morton17 ? 15 : 16);
         in_keys[i] = ref_pack_key64_u32(qx, qy, qz, i, morton17);
      } else if (mode == 1u) {
         /* All-identical Morton codes + mixed inactive leaves. */
         rng = rng * 1664525u + 1013904223u;
         in_keys[i] = ((rng & 3u) == 0u) ? UINT64_MAX
                                         : ref_pack_key64_u32(0x8000u, 0x8000u, 0x8000u, i, morton17);
      } else {
         /* c1601_probe geometry: half tight cluster (spacing 3), half spread (spacing 2e4). */
         uint32_t half = n / 2u;
         float cx, cy, cz;
         if (i < half) {
            cx = (float)i * 3.0f;
            cy = (float)(i & 7u) * 3.0f;
            cz = (float)((i >> 3) & 7u) * 3.0f;
         } else {
            uint32_t k = i - half;
            cx = (float)k * 20000.0f;
            cy = (float)((k * 13u) & 31u) * 20000.0f;
            cz = (float)((k * 7u) & 31u) * 20000.0f;
         }
         float max_x = (n - half > 1u) ? (float)(n - half - 1u) * 20000.0f + 50.0f : 100.0f;
         float max_y = 31.0f * 20000.0f + 50.0f;
         float max_z = 31.0f * 20000.0f + 50.0f;
         float scale = morton17 ? 131071.0f : 65535.0f;
         uint32_t qx = (uint32_t)(ref_clamp_norm(cx / max_x) * scale);
         uint32_t qy = (uint32_t)(ref_clamp_norm(cy / max_y) * scale);
         uint32_t qz = (uint32_t)(ref_clamp_norm(cz / max_z) * scale);
         in_keys[i] = ref_pack_key64_u32(qx, qy, qz, i, morton17);
      }
   }

   if (n) {
      memcpy(expect, in_keys, n * sizeof(uint64_t));
      qsort(expect, n, sizeof(uint64_t), cmp_u64);
   }
   sim_morton_sort_packed64(in_keys, got, n);

   const uint32_t ir_stride = sizeof(struct vk_ir_instance_node);
   const uint32_t ir_type = vk_ir_node_instance;
   for (uint32_t i = 0; i < n; ++i) {
      assert(got[i] == expect[i]);
      uint32_t id = ref_unpack_packed64_id(got[i], ir_stride, ir_type, morton17);
      if (got[i] == UINT64_MAX) {
         assert(id == VK_BVH_INVALID_NODE);
      } else {
         uint32_t leaf = (id & ~ir_type) / ir_stride;
         assert(id == ((leaf * ir_stride) | ir_type));
         assert(leaf < n && in_keys[leaf] == got[i]);
      }
   }

   /* Verify pure 32-bit delta() and longest_common_prefix() match 64-bit refs
    * on all adjacent active pairs. */
   uint32_t active = 0;
   while (active < n && got[active] != UINT64_MAX)
      ++active;
   for (uint32_t i = 0; i + 1u < active; ++i) {
      assert(ref_hploc_delta_packed64_u32(got, i) ==
             ref_hploc_delta_packed64(got, i));
      assert(ref_lbvh_lcp_packed64_u32(got, (int32_t)i, (int32_t)(i + 1u), active) ==
             ref_lbvh_lcp_packed64(got, (int32_t)i, (int32_t)(i + 1u), active));
   }

   free(in_keys);
   free(got);
   free(expect);
}

static void
check_m5_packed64_tlas(void)
{
   /* Structure size & workgroup shared-memory budget:
    * 1024 elements * 8 bytes = 8192 bytes (8 KiB), vs 12288 bytes (12 KiB) for key64_id_pair. */
   static_assert(sizeof(struct key_packed64_pair) == 8, "packed64 key must be 8 bytes");
   static_assert(sizeof(struct key64_id_pair) == 12, "key64_id_pair must be 12 bytes");
   assert(1024u * sizeof(struct key_packed64_pair) == 8192u);

   /* 1. Exhaustive expand_bits16 verification across all 65536 16-bit inputs. */
   for (uint32_t v = 0; v <= 0xFFFFu; ++v) {
      uint64_t got = ref_expand_bits16(v);
      uint64_t expect = 0;
      for (unsigned b = 0; b < 16; ++b) {
         if (v & (1u << b))
            expect |= 1ull << (3u * b);
      }
      assert(got == expect);
   }

   /* 2. Boundary coordinates, NaN, Inf, degenerate bounds, and max active leaf. */
   assert(ref_morton_code48(0, 0, 0) == 0ull);
   assert(ref_morton_code48(0xFFFFu, 0xFFFFu, 0xFFFFu) == 0xFFFFFFFFFFFFull);
   assert(ref_morton_code48(0xFFFFu, 0, 0) == (ref_expand_bits16(0xFFFFu) << 2));
   assert(ref_morton_code48(0, 0xFFFFu, 0) == (ref_expand_bits16(0xFFFFu) << 1));
   assert(ref_morton_code48(0, 0, 0xFFFFu) == ref_expand_bits16(0xFFFFu));

   const uint32_t ir_stride = sizeof(struct vk_ir_instance_node);
   const uint32_t ir_type = vk_ir_node_instance;

   /* Max active leaf index (65533 = VK_PACKED64_MAX_LEAVES - 1) at (1, 1, 1)
    * stays strictly below UINT64_MAX (the inactive/padding sentinel). */
   uint64_t max_active = ref_pack_key64(1.0f, 1.0f, 1.0f, 0u | ir_type, 65533u);
   assert(max_active == 0xFFFFFFFFFFFFFFFDull);
   assert(max_active < UINT64_MAX);
   assert(ref_unpack_packed64_id(max_active, ir_stride, ir_type, false) ==
          ((65533u * ir_stride) | ir_type));

   /* Boundary index 65534 (0xFFFE) also stays strictly below UINT64_MAX. */
   uint64_t bound_active = ref_pack_key64(1.0f, 1.0f, 1.0f, 0u | ir_type, 65534u);
   assert(bound_active == 0xFFFFFFFFFFFFFFFEull);
   assert(bound_active < UINT64_MAX);

   /* Degenerate (0/0 -> NaN), negative, >1, +/-Inf coordinates clamp cleanly. */
   float zero = 0.0f;
   float deg_nan = zero / zero;
   assert(ref_pack_key64(deg_nan, deg_nan, deg_nan, ir_type, 7u) == 7ull);
   assert(ref_pack_key64(-1.0f, -INFINITY, NAN, ir_type, 9u) == 9ull);
   assert(ref_pack_key64(2.0f, INFINITY, 1.0001f, ir_type, 11u) ==
          (0xFFFFFFFFFFFF0000ull | 11ull));

   /* Inactive leaf encodes as UINT64_MAX and unpacks to VK_BVH_INVALID_NODE. */
   uint64_t inactive_key = ref_pack_key64(0.5f, 0.5f, 0.5f, VK_BVH_INVALID_NODE, 42u);
   assert(inactive_key == UINT64_MAX);
   assert(ref_unpack_packed64_id(inactive_key, ir_stride, ir_type, false) ==
          VK_BVH_INVALID_NODE);

   /* 3. LBVH & H-PLOC end-to-end CPU verification across TLAS sizes,
    *    duplicate Morton keys, and mixed active/inactive leaves. */
   static const uint32_t sizes[] = {
      0, 1, 2, 4, 16, 17, 18, 32, 33, 300, 513, 1024, 1600, 6000
   };
   for (unsigned i = 0; i < ARRAY_SIZE(sizes); ++i) {
      verify_lbvh_packed64_case(sizes[i], 0x12345678u + i, false, false);
      verify_lbvh_packed64_case(sizes[i], 0x23456789u + i, true, false);
      verify_lbvh_packed64_case(sizes[i], 0x3456789au + i, false, true);
      verify_lbvh_packed64_case(sizes[i], 0x456789abu + i, true, true);

      verify_hploc_packed64_case(sizes[i], 0x56789abcu + i, false, false);
      verify_hploc_packed64_case(sizes[i], 0x6789abcdu + i, true, false);
      verify_hploc_packed64_case(sizes[i], 0x789abcdeu + i, false, true);
      verify_hploc_packed64_case(sizes[i], 0x89abcdefu + i, true, true);
   }

   /* 4. Exhaustive pure-32-bit morton_component8 packing equivalence against
    *    64-bit expand_bits16 across all 65536 values on each axis. */
   for (uint32_t v = 0; v <= 0xFFFFu; ++v) {
      uint32_t leaf = v == 0xFFFFu ? 0xFFFDu : v;
      assert(ref_pack_key64_u32(v, 0u, 0u, leaf, false) ==
             ((ref_morton_code48(v, 0u, 0u) << 16) | leaf));
      assert(ref_pack_key64_u32(0u, v, 0u, leaf, false) ==
             ((ref_morton_code48(0u, v, 0u) << 16) | leaf));
      assert(ref_pack_key64_u32(0u, 0u, v, leaf, false) ==
             ((ref_morton_code48(0u, 0u, v) << 16) | leaf));
      assert(ref_pack_key64_u32(v, v ^ 0x5A5Au, 0xFFFFu - v, leaf, false) ==
             ((ref_morton_code48(v, v ^ 0x5A5Au, 0xFFFFu - v) << 16) | leaf));
   }

   /* 5. Exact CPU simulation of morton_sort.comp (subgroup bitonic merge,
    *    sentinel-subgroup skip, clamped intra_wg_merge, branchless
    *    merge_shared_kv_list, and per_wg_merge) across boundary counts and
    *    c1601_probe geometry. */
   static const uint32_t sort_sizes[] = {
      0, 1, 2, 3, 31, 32, 33, 63, 64, 65, 127, 128, 129, 193, 255, 256, 257,
      300, 301, 511, 512, 513, 514, 1023, 1024, 1025, 1600, 2047, 2048, 2049,
      4096, 6000, VK_PACKED64_MAX_LEAVES,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(sort_sizes); ++i) {
      for (uint32_t mode = 0; mode < 3u; ++mode)
         verify_morton_sort_packed64_sim(sort_sizes[i], mode, false);
   }

   /* A 17-bit coordinate uses one more bit on each axis while the highest
    * legal 13-bit leaf index stays below the all-ones sentinel. */
   uint32_t max_leaf17 = VK_PACKED64_MORTON17_LEAF_MASK;
   uint64_t corner = ref_pack_key64_u32(0x1FFFFu, 0x1FFFFu, 0x1FFFFu,
                                        max_leaf17, true);
   assert(corner == (UINT64_MAX ^ (1u << 13)));
   assert((corner & VK_PACKED64_MORTON17_LEAF_MASK) == 8191);
   assert(ref_pack_key64_u32(0x1FFFFu, 0x1FFFFu, 0x1FFFFu, max_leaf17 - 1, true) ==
          UINT64_MAX - 1u);
   for (uint32_t v = 0; v <= 0x1FFFFu; ++v) {
      uint64_t spread = (ref_expand_bits16(v >> 1) << 3) | (v & 1u);
      assert(ref_pack_key64_u32(v, 0, 0, max_leaf17, true) ==
             ((spread << 15) | max_leaf17));
      assert(ref_pack_key64_u32(0, v, 0, max_leaf17, true) ==
             ((spread << 14) | max_leaf17));
      assert(ref_pack_key64_u32(0, 0, v, max_leaf17, true) ==
             ((spread << 13) | max_leaf17));
   }
   static const uint32_t sort_sizes17[] = {
      0, 1, 512, 513, 1025, 4096, 8191, 8192, 8193,
   };
   for (unsigned i = 0; i < ARRAY_SIZE(sort_sizes17); ++i) {
      uint32_t count = sort_sizes17[i];
      for (uint32_t mode = 0; mode < 3u; ++mode)
         verify_morton_sort_packed64_sim(count, mode,
                                         count <= VK_PACKED64_MORTON17_MAX_LEAVES);
   }
}

int
main(void)
{
   check_m5_packed64_tlas();
   return 0;
}
