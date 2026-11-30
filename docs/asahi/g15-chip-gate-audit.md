# G15 chip-gate audit — hk_physical_device.c + hk_device.c

Row Q-99. Audit head `ffdb508cfb` (m6-g18g-int2). Scope: every
chip-gated feature predicate in `src/asahi/vulkan/hk_physical_device.c`
and `src/asahi/vulkan/hk_device.c`, classified against the G15/gen-15
family.

## The G15 family and its generation axes

`enum agx_chip` (`src/asahi/lib/agx_chip.h`) names five G15 parts:

| Chip | Part | ISA | CS gen | Descriptor gen | Sampler gen | Heap elem |
|------|------|-----|--------|----------------|-------------|-----------|
| G15P | A16 phone | AGX2 | UNKNOWN | UNKNOWN | UNKNOWN | 0 |
| G15G/S/C/D | Mac M3 | AGX3b | G15 | 9 | GEN4 | 32 |

G15P is degenerate: every independently-versioned axis is UNKNOWN, so
device init can never pass `hk_upload_rodata` or `hk_init_sampler_heap`
(both hard-fail on `!sampler_size || generation == UNKNOWN`). All
"fails early" entries below already refuse it by construction. The
interesting member is the Mac quad G15G/S/C/D, which has a complete and
distinct axis set (CS generation G15 — neither AGX2 nor HAL200/300).

## Admission today: no G15 part reaches these files

`agx_chip_driver_supported` (`src/asahi/lib/agx_chip.c`) admits:

- the four AGX2 parts (G13G/G13X/G14G/G14X) when descriptor and sampler
  generations are known;
- exactly `AGX_CHIP_G17P`, on the full T8140/A18 Pro contract
  (`agx_params_driver_supported` additionally pins chip_id 0x8140,
  one die, one cluster, USC 3, HAL 200);
- opt-in bring-ups: `ASAHI_M5_BRINGUP` (M5 parts) and
  `ASAHI_G18G_BRINGUP` (G18G).

Every G15 part fails the same refusal: "uses the G15 command stream,
which this driver does not implement" (Mac) or "not in the Mac corpus"
(G15P). The sites below are unreachable for G15 today; this table is
what a G15 admission would walk into.

## Gate table — hk_device.c

| # | Site | Predicate | On G15P | On Mac-G15 |
|---|------|-----------|---------|------------|
| 1 | `hk_upload_rodata` sampler_size check (@95) | `agx_chip_sampler_heap_element_size(chip) == 0` -> error | REFUSES | admits (32 B) |
| 2 | `hk_upload_rodata` txf_sampler pack (@117) | `cs_gen == AGX2` -> `USC_SAMPLER` pack, else memset | memset | memset — G15's txf_sampler word left zeroed; needs the G15-record check |
| 3 | `hk_upload_rodata` indexed heap ptrs (@138) | `chip == G17P \|\| G18G` | excluded | excluded — no indexed-heap pointer BO |
| 4 | `hk_init_sampler_heap` guard (@243) | `!sampler_size \|\| sampler_gen == UNKNOWN` -> error | REFUSES | admits (GEN4) |
| 5 | sampler heap capacity (@257) | `G17P \|\| G18G ? 2048 : 1024` | 1024 | 1024 |
| 6 | reserved txf sampler slot (@265) | `G17P \|\| G18G` | excluded | excluded |
| 7 | `hk_init_g17p_grid_helper` (@747) | `chip != G17P -> return` | excluded | excluded — no indirect-dispatch helper |
| 8 | `hk_CreateDevice` sampled_images table (@881) | `G17P \|\| G17G \|\| G18G` -> init | excluded | excluded — `dev->sampled_images` never created |
| 9 | `hk_g17p_prewarm_poly_kernels` (@923) | `chip == G17P` | excluded | excluded |
| 10 | `hk_DestroyDevice` sampled_images finish (@1024, @1099) | same 3-chip set | consistent | consistent |

## Gate table — hk_physical_device.c

| # | Site | Predicate | Effect on Mac-G15 |
|---|------|-----------|-------------------|
| 1 | `hk_hash_device_generation_contract` (@60) | hashes every axis | covers G15 — shader-cache keys can't collide |
| 2 | `storageInputOutput16` (@360) | `chip == G17P` | false — feature silently off; interpolation-class check needed |
| 3 | HAL300 feature trim (@756) | `chip == G17G` | N/A |
| 4 | G17P feature block (@774–856) | `chip == G17P` | G15 keeps the AGX2-era common-table defaults instead — see Finding 1 |
| 5 | robust-image block (@865) | `chip == G16G` | common table already sets `robustImageAccess`/`2` true — G15 claims it with no NIR view-bounds check |
| 6 | `texel_buffer_single_texel_alignment` (@898) | agx2 desc-gen \|\| `G17P` | false on G15 (gen-9 descriptor) |
| 7 | `sample_counts` (@905) | `chip == G18G -> 1` | G15 advertises 1\|2\|4 with no MSAA qualification |
| 8 | `other_sample_counts` (@919) | `chip == G17P -> 1` | G15 advertises 1\|2\|4 for other images; G17P deliberately restricts to 1 |
| 9 | `compiler_key` (@925) | `agx_chip_isa_encoding` | informational — G15P AGX2, Mac-G15 AGX3b |
| 10 | `deviceID` (@945) | `G17P \|\| G17G` | G15 reports `deviceID = 0` |
| 11 | `maxTexelBufferElements` reserve (@959) | `chip == G17P -> -15` | G15 takes no reserve, though its gen-9 descriptor shares the PBE/software-tail layout the reserve exists for |
| 12 | `conformanceVersion` (@1160) | `chip == G17G -> 0.0.0.0` | G15 claims 1.4.6.2 with none of the G17P evidence |
| 13 | subgroup properties (@1358) | `chip == G17P` | G15 keeps the common op set (BASIC\|BALLOT\|VOTE\|QUAD\|SHUFFLE\|SHUFFLE_RELATIVE\|ROTATE\|ARITHMETIC\|CLUSTERED\|ROTATE_CLUSTERED) and `subgroupQuadOperationsInAllStages = true`; G17P deliberately restricts quads pending per-stage qualification |
| 14 | ext fixup (@1676) | `chip == G17G` -> feedback-loop off | G15 advertises `EXT_attachment_feedback_loop_layout` |
| 15 | ext fixup (@1679) | `chip == G17P` -> quad control off | G15 advertises `KHR_shader_quad_control` |
| 16 | `queue_flags` (@1772) | `chip == G17P` | G15 advertises GRAPHICS\|COMPUTE\|TRANSFER\|SPARSE_BINDING unconditionally |
| 17 | queue count (@~1790) | `params.features & DRM_ASAHI_FEATURE_INDEPENDENT_QUEUES` | kernel-reported, not a chip gate |

## Row-named gates that live outside these files

- gen-14 `cdm_flush`: not in either file — it lives in the d3d12 side
  (`src/asahi/d3d12/d12_cmd.c`, `d12_private.h`).
- coopmat / cooperative matrix: no predicate by that name exists in the
  Vulkan tree at this head — nothing to table.
- hoist flags: `agx_nir_hoist_g17p_zs_writes` is a NIR pass, gated at
  its only Vulkan-tree call sites in `hk_cmd_draw.c` (@4144, @4332) —
  G17P-named lowering, not device-level predicates.

## Findings — what G15 would silently inherit

The real exposure is not the gates that name G15 (none do) but the
common-table defaults written when only AGX2 parts were admitted. If a
G15 bring-up flag admitted Mac-G15 tomorrow, these would engage
unqualified:

1. **sparseBinding and every sparse feature** (`sparseBinding` common
   default true @337) — G17P explicitly holds `sparse = false` until the
   residency-query descriptor path is qualified, and G15 never even
   initializes `dev->sampled_images` (gate 8 above).
2. **SPARSE_BINDING queue flag** advertised unconditionally (gate 16).
3. **drawIndirectCount** advertised from extension support while the
   indirect-dispatch grid helper is G17P-only (gate 7) — feature on,
   helper absent.
4. **KHR_shader_quad_control + quad ops in all stages** advertised
   (gates 13/15); both are deliberately restricted on G17P.
5. **robustImageAccess/robustImageAccess2** — the only documented basis
   is the G16G NIR view-bounds insertion; G15 claims it unverified.
6. **conformanceVersion 1.4.6.2** claimed with no CTS evidence on G15.
7. **maxTexelBufferElements**: the 15-texel software-tail reserve is
   G17P-only, but G15 shares the same gen-9 descriptor generation —
   the reserve question needs re-asking, not re-using the AGX2 answer.
8. **USC_SAMPLER rodata word** is memset on G15 (gate 2): correct only
   if the G15 command-stream record really has no txf_sampler slot —
   the native txf descriptor itself still packs (GEN4 sampler passes
   `hk_sampler_contract_valid`).
9. **storageInputOutput16** off — conservative, but silent: G15 never
   gets the HAL200 interpolation check that gated G17P's opt-in.
10. **deviceID = 0** on G15 — cosmetic, same as every non-G17P/G17G
    part.

Net: admission correctly refuses all five G15 parts today. The
dangerous case is a future bring-up that flips admission without a
gate-by-gate pass — ten sites above would silently advertise or skip
behavior that G17P had to qualify feature-by-feature.
