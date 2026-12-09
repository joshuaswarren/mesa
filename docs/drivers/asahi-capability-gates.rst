Capability gates across GPU generations
=======================================

Every chip-specific gate in the Asahi drivers (Borealis Vulkan, the Gallium
driver, the compiler and ``src/poly``) should answer one question: does the
hardware or the firmware running on it lack the feature? If the answer is
"it was only measured on one chip", the gate is a to-do, not a limit.

Rules:

* Gate on a measured capability, not on the chip id. Use firmware or kernel
  facts where they exist: ``drm_asahi_params_global.gpu_hal_generation``, the
  ``DRM_ASAHI_FEATURE_*`` bits, or the record and capability tables in
  ``agx_chip.h`` and ``agx_chip_caps.h``.
* Write the reason next to the gate: the hardware unit, the firmware
  interface, or the measurement that showed the failure.
* A gate with no recorded reason, or one that says "until measured", is open
  work. Enable it, prove it with CTS and gpubench on one Mac per generation,
  and keep it only where it fails.

Generations: G13 (M1), G14 (M2), G15 (M3), G16G (M4), G17P (A18 Pro, M4 Pro,
M4 Max), G17G/S/C (M5), G18G (M6).

Shared-code gates that were not hardware limits
-----------------------------------------------

These gates were removed because the "chip-specific" behaviour was a bug in
shared code:

.. list-table::
   :header-rows: 1

   * - Gate
     - What it was
     - Change
   * - ``compact_levels`` in ``poly_nir_lower_tcs_with_options()``
     - Enabled for G17P only. On every other chip, a TCS writing
       ``gl_TessLevelOuter[gl_InvocationID]`` added the index to the varying
       slot instead of the component. The patch was culled and the TES never
       ran.
     - Compact addressing on every chip: Vulkan in mesa#1324, Gallium in
       mesa#1329.

Features opened to more generations
-----------------------------------

.. list-table::
   :header-rows: 1

   * - Feature
     - Gate basis
     - Status
   * - Ray queries on G13/G14 (M1, M2)
     - No ray-tracing unit, so traversal runs in software. Exposure is
       selected by ISA (``AGX_ISA_ENCODING_AGX2``).
     - mesa#1317
   * - Hardware ray tracing on G16G (M4)
     - The kernel advertises ``EXACT_PRIOR_BARRIERS | RENDER_RAY_QUERY``
       (acceleration structures only with ``BOUNDED_AS_BUILD``). Same GEN1
       runtime as G17P.
     - mesa#1327 (the ray-tracing commit from #577)
   * - CDM overlap split and coherent compute stores on G16G (M4)
     - Capability rows (``AGX_CAP_CDM_OVERLAP_SPLIT``,
       ``AGX_CAP_COMPUTE_COHERENT_STORE``), as on G17P. G16G is AGX3B, so
       every ``stdev`` form has the coherent bit. Measured on a MacBook Air
       M4 (J713): no CTS transitions, compute gpubench 0.1-1.4% faster.
     - mesa#1369

G15 on 27.2 firmware
--------------------

Several G15 (M3) gates cite the older G15 command-stream generation (RTKit
2419): no CDM thread-invariant spill field in the compute launch, so no
native preamble, and none of the HAL200 compression contract. That reasoning
holds for the legacy firmware. On macOS 27.2 firmware the kernel runs G15G
on its g16 runtime (the HAL200 interface G16G uses), but still reports
``gpu_hal_generation == DRM_ASAHI_GPU_HAL_LEGACY``, so the HAL generation does
not tell the two firmwares apart. With a default kernel command line the
legacy M3 runtime does not start (it needs ``aurora.t8122_start=1``), so a
G15G with a GPU is a G15G on 27.2 firmware.

.. list-table::
   :header-rows: 1

   * - Feature on G15G
     - Gate basis
     - Status
   * - Native compute preambles and constant programs, HAL200 compute launch
       layout
     - ``DRM_ASAHI_FEATURE_COMPUTE_TI_SPILL_LAUNCH``, which the kernel reports
       when the firmware takes the launch that carries thread-invariant spill
       (``agx_dev_g15_spill_launch()``, ``agx_dev_native_compute_preamble()``).
       Compute only: fragment preambles and render constant programs stay on
       ``agx_chip_native_preamble()``.
     - Kernel linux#3603, Vulkan mesa#1335, Gallium mesa#1378 (compute)
       and mesa#1929 (fragment preambles, CProg inputs).
   * - Colour compression in GL (private single-sample, single-level,
       single-layer 2D colour, 8 bytes per pixel or less)
     - Chip (``agx_chip_gen9_color_compression()``); see the note on firmware
       above. Depth and stencil stay off: they carry their own ZLS metadata.
     - mesa#1341
   * - Triangle merging across fragment side effects
     - Chip (``AGX_QUIRK_TRI_MERGE_ACROSS_SIDE_EFFECTS``); same note.
     - mesa#1347 (both drivers)
   * - Colour compression in Vulkan (private 1x 2D colour)
     - ``AGX_CAP_HAL200_COLOR_2D_COMPRESSION``, implied by the full HAL200
       lossless capability. The shared DRM modifier stays on the full
       capability.
     - mesa#1352

Measured on a MacBook Air M3 (J615) on 27.2, with no regressions on G16G
(J713) or G17P rows. G15S and G15C (M3 Pro, M3 Max) are not measured yet and
keep today's paths. If the legacy M3 runtime ever starts by default, the two
chip-keyed rows need a firmware fact as well.

Capability rows opened in December
----------------------------------

The per-chip rows in ``agx_chip_caps.h`` now give G15G, G15S and G16G the
same set as G17P, each enabled after a hardware row on that chip:

.. list-table::
   :header-rows: 1

   * - Capability
     - G15G (M3)
     - G15S (M3 Pro)
     - G16G (M4)
   * - ``AGX_CAP_SPARSE_BINDING``, ``AGX_CAP_SPARSE_RESIDENCY_3D``
     - mesa#1991
     - mesa#1897
     - mesa#1928
   * - ``AGX_CAP_GEN9_2D_COMPRESSION``
     - mesa#1995
     - mesa#1885
     - mesa#1882
   * - ``AGX_CAP_GEN9_INTERCHANGE`` (compressed scanout)
     - mesa#1994
     - mesa#1872
     - mesa#1592
   * - ``AGX_CAP_VARYING_OUTPUT_128``
     - mesa#1989
     - mesa#1886
     - mesa#1890
   * - ``AGX_CAP_PBE_QUEUED_BUFFER_COPY``
     - mesa#1985
     - mesa#1981
     - mesa#1977

Also opened: hardware ray queries on G15 (kernel linux#3756 admits them and
turns on render SCS for T8122; Mesa's GEN1 runtime is selected by
``agx_chip_gen1_rt()`` plus the kernel feature bits, and mesa#1439 fixed the
G15 triangle leaf layout), and GEN1 mesh shaders on G15 (mesa#1877, gated on
the kernel's ``RENDER_MESH_OUTPUT``).

G15C (M3 Max) keeps only ``AGX_CAPS_NATIVE`` and a 256-invocation mesh
workgroup cap. That is not a hardware finding: the M3 Max GPU does not run
on 27.2 firmware in ``main`` yet (linux#4168), so no row can be taken.
Enable the G15S set on G15C with a J516c row once it does.

Gates kept, with evidence
-------------------------

.. list-table::
   :header-rows: 1

   * - Gate
     - Chips
     - Evidence
   * - ``sparseResidencyNonResidentStrict`` on G15G, G15S, G16G
     - Off (mesa#1928)
     - These chips back unbound sparse pages with writable fill pages, so a
       write can be read back. G17P and M5 leave the writable alias unmapped
       and rely on soft faults (``hk_sparse_buffer_unmapped()``). The g16
       kernel runtime also advertises ``DRM_ASAHI_FEATURE_SOFT_FAULTS``, so
       the G17P scheme may apply; see "Still to measure".
   * - The G17P soft-fault sparse scheme on the g16 kernel runtime
     - Off on G15G, G15S, G16G
     - Not a hardware finding. With the scheme forced on for G16G (J713,
       2026-12-09), the g16 kernel refuses every submission that touches
       the unmapped writable alias (its span coverage check returns
       ``ENOENT``), so the GPU never runs the work. The kernel would have to
       accept unmapped spans when soft faults are on before the hardware
       question can be asked.
   * - Queued PBE buffer copies on a G17P with fewer than 8 GPU cores
     - Off on the 5-core A18 Pro
     - On the A18 Pro (J700) queued PBE copies serialize: -2.3% at depth 4,
       -7.1% at depth 8 (mesa#1240). The 20-core M4 Pro gains +6.5% to
       +8.5% at depth 8 and about +8% at depth 16, so the gate is the active
       core count, not the chip (mesa#2169).
   * - ``few_primitives``, ``fragment_busy`` on M4 Pro firmware V25G83
     - Off on M4 Pro
     - Firmware hangs or loses memory with them set (see the kernel's g17
       variant table).
   * - ``EXT_sampler_filter_minmax``
     - Gen5 sampler only (M5, G18G)
     - Earlier samplers have no reduction mode.
   * - Strict sparse residency
     - G17P, M5
     - Needs soft faults, which G17P and M5 advertise.
   * - Colour compression of 16-byte formats on G17P
     - Off
     - Tilebuffer spill corrupts them (15 CTS failures).

Still to measure
----------------

* 8x MSAA on AGX3B (G15, G16G, G17P): the kernel admits it for M5; AGX3B is
  unverified.
* ``VK_NV_cooperative_matrix2`` on AGX3B: the lowering exists only for AGX3C
  (M5).
* Strict sparse residency on G15G, G15S and G16G: check on hardware whether
  an unmapped access on the g16 runtime reads zero and drops stores, as
  ``DRM_ASAHI_FEATURE_SOFT_FAULTS`` implies. That first needs the kernel to
  accept submissions whose spans are unmapped when soft faults are on (see
  the kept gate above). If it does, the G17P path
  (``agx_chip_g17p_or_m5()`` in ``hk_buffer.c``, ``hk_descriptor_set.c``,
  ``hk_queue.c``, ``hk_shader.c``) can move to a soft-fault predicate.
* G15C (M3 Max) capability rows, after linux#4168.
