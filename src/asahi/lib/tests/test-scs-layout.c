/* SPDX-License-Identifier: MIT */
/* Parameter bytes captured on G17X under macOS 26A428, not calculated
 * by this implementation. See native-dispatch/scs-layout-full-check.json. */
#include "agx_scs_layout.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void)
{
  static const struct { uint64_t packed; uint8_t parameters[48]; } cases[] = {
    { UINT64_C(0x0), { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x06, 0x00, 0x00, 0x80, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 } },
    { UINT64_C(0x6001000001), { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x81, 0x06, 0x00, 0x00, 0x8d, 0x06, 0x00, 0x01, 0x00, 0x00, 0x01, 0x60, 0x00, 0x00, 0x00, 0x00, 0x81, 0x06, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 } },
    { UINT64_C(0x2002020040), { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x07, 0x00, 0x00, 0x0e, 0x07, 0x00, 0x40, 0x00, 0x02, 0x02, 0x20, 0x00, 0x00, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x18, 0x00, 0x00, 0x00 } },
    { UINT64_C(0x200040080f0010), { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xa0, 0x07, 0x00, 0x00, 0xe0, 0x07, 0x00, 0x10, 0x00, 0x0f, 0x08, 0x40, 0x00, 0x20, 0x00, 0x00, 0x00, 0x07, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x20, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00 } },
  };
  for (unsigned i=0; i<sizeof(cases)/sizeof(cases[0]); ++i) {
    struct agx_scs_layout_gen2 l; uint8_t p[48];
    assert(agx_scs_layout_gen2_init(cases[i].packed, &l));
    agx_scs_layout_gen2_parameters(&l, p);
    assert(!memcmp(p, cases[i].parameters, sizeof(p)));
  }
  struct agx_scs_layout_gen2 l, before;
  memset(&l, 0xa5, sizeof(l)); before=l;
  assert(!agx_scs_layout_gen2_init(UINT64_MAX, &l));
  assert(!memcmp(&l, &before, sizeof(l)));
  assert(!agx_scs_layout_gen1_init(UINT64_MAX, &l));
  assert(!memcmp(&l, &before, sizeof(l)));
  assert(!agx_scs_layout_gen2_init(0, NULL));
  assert(!agx_scs_layout_gen1_init(0, NULL));

  /* Gen1 baseline positive control and exact/partial aliasing via typed union. */
  const uint64_t sample_packed = UINT64_C(0x200040080f0010);
  struct agx_scs_layout_gen2 gen1_ref, gen2_ref;
  uint8_t gen1_expected[48], gen2_expected[48];
  assert(agx_scs_layout_gen1_init(sample_packed, &gen1_ref));
  assert(agx_scs_layout_gen2_init(sample_packed, &gen2_ref));
  agx_scs_layout_gen1_parameters(&gen1_ref, gen1_expected);
  agx_scs_layout_gen2_parameters(&gen2_ref, gen2_expected);
  assert(gen1_expected[4] == 0x6f && gen1_expected[5] == 0 &&
         gen1_expected[6] == 0 && gen1_expected[7] == 0);
  assert(gen1_expected[44] == 0 && gen1_expected[45] == 0 &&
         gen1_expected[46] == 0 && gen1_expected[47] == 0);
  assert(!memcmp(gen2_expected, cases[3].parameters, sizeof(gen2_expected)));

  /* Adjacent non-overlapping positive controls (layout before & after params). */
  struct {
    struct agx_scs_layout_gen2 layout;
    uint8_t parameters[48];
  } adj_after;
  memset(&adj_after, 0, sizeof(adj_after));
  assert(agx_scs_layout_gen2_init(sample_packed, &adj_after.layout));
  struct agx_scs_layout_gen2 saved_after;
  memcpy(&saved_after, &adj_after.layout, sizeof(saved_after));
  agx_scs_layout_gen2_parameters(&adj_after.layout, adj_after.parameters);
  assert(!memcmp(adj_after.parameters, gen2_expected, 48));
  assert(adj_after.layout.packed == saved_after.packed);
  assert(!memcmp(adj_after.layout.end, saved_after.end,
                 sizeof(saved_after.end)));

  struct {
    uint8_t parameters[48];
    struct agx_scs_layout_gen2 layout;
  } adj_before;
  memset(&adj_before, 0, sizeof(adj_before));
  assert(agx_scs_layout_gen1_init(sample_packed, &adj_before.layout));
  struct agx_scs_layout_gen2 saved_before;
  memcpy(&saved_before, &adj_before.layout, sizeof(saved_before));
  agx_scs_layout_gen1_parameters(&adj_before.layout, adj_before.parameters);
  assert(!memcmp(adj_before.parameters, gen1_expected, 48));
  assert(adj_before.layout.packed == saved_before.packed);
  assert(!memcmp(adj_before.layout.end, saved_before.end,
                 sizeof(saved_before.end)));

  /* Typed-union exact and partial overlap between layout and parameters. */
  static const size_t alias_offsets[] = {0, 8, 16, 32};
  for (unsigned k = 0; k < sizeof(alias_offsets) / sizeof(alias_offsets[0]); ++k) {
    const size_t off = alias_offsets[k];
    union {
      struct agx_scs_layout_gen2 layout;
      uint8_t raw[sizeof(struct agx_scs_layout_gen2) + 48];
    } u;
    memset(&u, 0x5a, sizeof(u));
    assert(agx_scs_layout_gen2_init(sample_packed, &u.layout));
    agx_scs_layout_gen2_parameters(&u.layout, u.raw + off);
    assert(!memcmp(u.raw + off, gen2_expected, 48));

    memset(&u, 0x5a, sizeof(u));
    assert(agx_scs_layout_gen1_init(sample_packed, &u.layout));
    agx_scs_layout_gen1_parameters(&u.layout, u.raw + off);
    assert(!memcmp(u.raw + off, gen1_expected, 48));
  }

  /* Malformed layout with end[10] < end[5] must not underflow driver size. */
  struct agx_scs_layout_gen2 malformed = gen2_ref;
  malformed.end[5] = 0x10000;
  malformed.end[10] = 0x5000;
  uint8_t malformed_p[48];
  agx_scs_layout_gen2_parameters(&malformed, malformed_p);
  assert(malformed_p[40] == 0 && malformed_p[41] == 0 &&
         malformed_p[42] == 0 && malformed_p[43] == 0);
  agx_scs_layout_gen1_parameters(&malformed, malformed_p);
  assert(malformed_p[40] == 0 && malformed_p[41] == 0 &&
         malformed_p[42] == 0 && malformed_p[43] == 0);

  /* NULL pointer negative controls must not crash and must zero non-NULL out. */
  uint8_t zero48[48] = {0};
  uint8_t null_p[48];
  memset(null_p, 0xaa, sizeof(null_p));
  agx_scs_layout_gen2_parameters(NULL, null_p);
  assert(!memcmp(null_p, zero48, sizeof(zero48)));
  memset(null_p, 0xaa, sizeof(null_p));
  agx_scs_layout_gen1_parameters(NULL, null_p);
  assert(!memcmp(null_p, zero48, sizeof(zero48)));
  agx_scs_layout_gen2_parameters(&gen2_ref, NULL);
  agx_scs_layout_gen1_parameters(&gen1_ref, NULL);
  agx_scs_layout_gen2_parameters(NULL, NULL);
  agx_scs_layout_gen1_parameters(NULL, NULL);

  puts("PASS native SCS parameter fixtures, aliasing, NULL and overflow rejection");
  return 0;
}
