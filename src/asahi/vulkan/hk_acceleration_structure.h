/*
 * Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

#ifndef HK_ACCELERATION_STRUCTURE_H
#define HK_ACCELERATION_STRUCTURE_H

#include "hk_agx3_as_format.h"
#include "hk_bvh.h"

#include "vk_acceleration_structure.h"

struct hk_device;
struct hk_cmd_buffer;
struct agx_scs_layout_gen2;
struct vk_buffer;
bool hk_gen1_publish_buffer_as_addresses(struct hk_device *dev,
                                         const struct vk_buffer *buffer);
uint64_t hk_gen1_upload_as_table(struct hk_cmd_buffer *cmd);
uint64_t hk_gen1_as_metadata_addr(struct hk_cmd_buffer *cmd,
                                  struct vk_acceleration_structure *as);
struct hk_agx3_plan_args;

void hk_gen1_rq_finish(struct hk_device *dev);
VkResult hk_device_init_accel_struct_state(struct hk_device *device);
void hk_device_finish_accel_struct_state(struct hk_device *device);
void hk_m5_as_buffer_bound(struct hk_device *dev, struct vk_buffer *buffer);

/* Plans, encodes and finalizes one triangle AS from common build IR, with
 * internal phase barriers and a GPU-written indirect node count. */
VkResult hk_cmd_build_agx3_from_ir(VkCommandBuffer command_buffer,
                                 const struct hk_agx3_plan_args *args,
                                 VkDeviceAddress node_status,
                                 VkDeviceAddress envelope_status,
                                 uint32_t slot_bias);

/* The SPIR-V that the node encoding and refit pipelines of each native AS
 * format are created from; hk_agx3_as_format_for_chip() selects the format.
 * GEN1 also has a triangle-pair encoder, M5 a batched one. */
const uint32_t *hk_agx3_node_encoder_spirv(enum agx_chip chip, size_t *size_B);
const uint32_t *hk_agx3_refit_spirv(enum agx_chip chip, size_t *size_B);
const uint32_t *hk_gen1_agx3_node_encoder_spirv(bool pairs, size_t *size_B);
/* A GEN1 leaf or refit encoder program and its pipeline name. */
struct hk_gen1_program {
   const char *name;
   const uint32_t *code;
   size_t size_B;
};
/* The GEN1 encoders that place triangle leaf records: quantized blocks first
 * (G16, G17), or records first (G15, hk_agx3_gen1_records_first(); HK_AGX3_LEAF_RECORD_SLOT_*). */
struct hk_gen1_leaf_programs {
   struct hk_gen1_program node, node_pairs, refit_encode,
      refit_encode_triangles, refit_encode_direct;
};
const struct hk_gen1_leaf_programs *hk_gen1_leaf_programs(bool records_first);
const uint32_t *hk_gen1_agx3_refit_spirv(size_t *size_B);
const uint32_t *hk_gen1_agx3_refit_top_spirv(size_t *size_B);
const uint32_t *hk_gen1_agx3_refit_encode_direct_spirv(size_t *size_B);
const uint32_t *hk_m5_agx3_node_encoder_spirv(size_t *size_B);
const uint32_t *hk_m5_agx3_refit_spirv(size_t *size_B);

uint64_t hk_gen1_ray_query_scs_layout(const struct hk_device *dev);
uint64_t hk_gen1_query_state(struct hk_cmd_buffer *cmd,
                            const struct agx_scs_layout_gen2 *scs);

/* Writes one 64-bit property of a software-format (M1-M4) acceleration
 * structure to dst on the GPU (VkQueryType selects which). */
void hk_soft_as_write_property(VkCommandBuffer commandBuffer,
                               struct vk_acceleration_structure *as,
                               VkQueryType type, uint64_t dst);

void hk_native_build_config(VkDevice device,
                            struct vk_acceleration_structure_build_state *state);
VkDeviceSize hk_get_as_size(VkDevice _device,
                            const struct vk_acceleration_structure_build_state *state);
VkDeviceSize hk_get_encode_scratch_size(VkDevice _device,
                                        const struct vk_acceleration_structure_build_state *state);
VkDeviceSize hk_update_scratch_size(VkDevice device,
                                    const struct vk_acceleration_structure_build_state *state);

#endif /* HK_ACCELERATION_STRUCTURE_H */
