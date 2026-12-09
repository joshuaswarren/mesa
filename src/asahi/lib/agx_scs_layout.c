/* SPDX-License-Identifier: MIT */
#include "agx_scs_layout.h"
#include "agx_bytes.h"

#include <string.h>

static bool
agx_scs_layout_init(uint64_t packed, struct agx_scs_layout_gen2 *layout,
                    bool gen1)
{
   if (!layout)
      return false;

   const uint64_t depth = packed & 0xffff;
   const uint64_t levels = (packed >> 16) & 0xff;
   const uint64_t cliques = (packed >> 24) & 0xff;
   const uint64_t user = (packed >> 32) & 0xffff;
   const uint64_t driver = packed >> 48;
   const uint64_t threads = cliques * 32;
   uint64_t end[13] = {0};

   /* Fixed state, then per-thread stacks, driver, level and user payloads. */
   end[1] = 0x6000;
   end[2] = end[1] + 0x2000;
   end[3] = end[2] + 0x40000;
   end[4] = end[3] + (gen1 ? 0x10000 : 0x20000);
   end[5] = end[4] + threads * depth * 8;
   end[10] = end[5] + threads * driver;
   end[6] = end[10] + (gen1 ? 0 : cliques * 256 * (levels + (levels > 1)));
   end[11] = end[6] + threads * user;
   end[12] = end[11];

   _Static_assert(sizeof(layout->end) / sizeof(layout->end[0]) == 13,
                  "agx_scs_layout_gen2::end must hold 13 section offsets");
   for (unsigned i = 0; i < 13; ++i) {
      if (end[i] > UINT32_MAX)
         return false;
   }

   layout->packed = packed;
   for (unsigned i = 0; i < 13; ++i)
      layout->end[i] = (uint32_t)end[i];
   return true;
}

bool
agx_scs_layout_gen1_init(uint64_t packed, struct agx_scs_layout_gen2 *layout)
{
   return agx_scs_layout_init(packed, layout, true);
}

bool
agx_scs_layout_gen2_init(uint64_t packed, struct agx_scs_layout_gen2 *layout)
{
   return agx_scs_layout_init(packed, layout, false);
}

void
agx_scs_layout_gen2_parameters(const struct agx_scs_layout_gen2 *layout,
                              uint8_t parameters[48])
{
   if (!parameters)
      return;
   if (!layout) {
      memset(parameters, 0, 48);
      return;
   }

   /* Per-kick state starts zeroed. Payload placement remains a property of
    * the submitted shader rather than a fixed offset in this record. Stage
    * locally so overlapping layout/parameters buffers cannot clobber layout
    * fields before they are read. */
   uint8_t staged[48] = {0};
   const uint32_t driver_size =
      layout->end[10] >= layout->end[5] ? layout->end[10] - layout->end[5] : 0;
   agx_store_le32(staged + 8, layout->end[6]);
   agx_store_le32(staged + 12, layout->end[11]);
   agx_store_le32(staged + 16, (uint32_t)layout->packed);
   agx_store_le32(staged + 20, (uint32_t)(layout->packed >> 32));
   agx_store_le32(staged + 24, layout->end[5]);
   agx_store_le32(staged + 40, driver_size);
   const uint32_t levels = (uint32_t)((layout->packed >> 16) & 0xffu);
   agx_store_le32(staged + 44, (levels + (levels > 1u ? 1u : 0u)) * 8u);
   memcpy(parameters, staged, sizeof(staged));
}

void
agx_scs_layout_gen1_parameters(const struct agx_scs_layout_gen2 *layout,
                              uint8_t parameters[48])
{
   if (!parameters)
      return;
   if (!layout) {
      memset(parameters, 0, 48);
      return;
   }

   /* On G17P the SCS parameters carry the fixed Gen1 window address and zero
    * level stride, including on a payload-free layout. Stage locally so
    * overlapping layout/parameters buffers cannot clobber layout fields before
    * they are read. */
   uint8_t staged[48] = {0};
   const uint32_t driver_size =
      layout->end[10] >= layout->end[5] ? layout->end[10] - layout->end[5] : 0;
   agx_store_le32(staged + 4, 0x6f);
   agx_store_le32(staged + 8, layout->end[6]);
   agx_store_le32(staged + 12, layout->end[11]);
   agx_store_le32(staged + 16, (uint32_t)layout->packed);
   agx_store_le32(staged + 20, (uint32_t)(layout->packed >> 32));
   agx_store_le32(staged + 24, layout->end[5]);
   agx_store_le32(staged + 40, driver_size);
   memcpy(parameters, staged, sizeof(staged));
}
