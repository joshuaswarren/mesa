# Copyright 2017 Intel Corporation
# SPDX-License-Identifier: MIT

files_asahi = files(
  'driinfo_asahi.h',
  'agx_batch.c',
  'agx_blit.c',
  'agx_disk_cache.c',
  'agx_fence.c',
  'agx_pipe.c',
  'agx_nir_lower_sysvals.c',
  'agx_nir_lower_bindings.c',
  'agx_nir_lower_point_size.c',
  'agx_native_descriptor.c',
  'agx_query.c',
  'agx_state.c',
  'agx_streamout.c',
  'agx_uniforms.c',
  'agx_xfb_cpu.c',
  'agx_swtnl.c',
)

if with_tests
  test(
    'asahi-native-descriptor',
    executable(
      'asahi-native-descriptor',
      files(
        'agx_native_descriptor.c',
        'tests/test-agx-native-descriptor.c',
      ),
      # The AGX3 descriptor/PBE encoders live in src/asahi/lib, shared by
      # Gallium and Borealis. Extract their objects rather than linking all
      # of libasahi_lib into a pure descriptor test.
      objects : [
        libasahi_lib.extract_objects(
          'agx_native_descriptor.c',
          'agx_pbe_agx3_core.c',
        ),
      ],
      include_directories : [inc_src, inc_asahi],
      dependencies : [idep_agx_pack, idep_mesautil],
    ),
    suite : ['asahi'],
  )

  # Offline reproduction of the G17P blit path under the no-op DRM shim. It
  # links the whole driver, so it lives after libasahi below.
endif

libasahi = static_library(
  'asahi',
  [files_asahi],
  include_directories : [inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi, inc_virtio_gpu, inc_virtio_vdrm],
  c_args : [c_msvc_compat_args, '-Wno-c2x-extensions'],
  gnu_symbol_visibility : 'hidden',
  dependencies : [idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx, idep_libagx_shaders_h],
)

driver_asahi = declare_dependency(
  compile_args : '-DGALLIUM_ASAHI',
  link_with : [libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib, libasahi_layout, libasahi_decode]
)

if with_tests
  asahi_zero_lod_bias_test = executable(
    'asahi-zero-lod-bias',
    files('tests/test-agx-zero-lod-bias.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  test(
    'asahi-zero-lod-bias-nir',
    asahi_zero_lod_bias_test,
    args : ['--nir-only'],
    suite : ['asahi'],
  )

  asahi_reload_elision_test = executable(
    'asahi-reload-elision',
    files('tests/test-agx-reload-elision.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  test(
    'asahi-reload-elision-nir',
    asahi_reload_elision_test,
    args : ['--nir-only'],
    suite : ['asahi'],
  )

  asahi_image_copy_buffer_test = executable(
    'asahi-image-copy-buffer',
    files('tests/test-agx-image-copy-buffer.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  test(
    'asahi-image-copy-buffer-unit',
    asahi_image_copy_buffer_test,
    args : ['--unit-only'],
    suite : ['asahi'],
  )

  # Hardware test, run by hand: needs the GPU and /dev/udmabuf.
  dep_aurora_egl = cc.find_library('EGL', required : false)
  dep_aurora_gles = cc.find_library('GLESv2', required : false)
  if dep_aurora_egl.found() and dep_aurora_gles.found()
    executable(
      'aurora-dmabuf-image',
      files('tests/aurora_dmabuf_image.c'),
      include_directories : [inc_include],
      dependencies : [dep_aurora_egl, dep_aurora_gles],
      c_args : [c_msvc_compat_args],
      gnu_symbol_visibility : 'hidden',
    )
  endif
endif

if with_tests and with_tools.contains('drm-shim')
  asahi_g17g_raster_state_test = executable(
    'asahi-g17g-raster-state',
    files('tests/test-agx-g17g-raster-state.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  test(
    'asahi-g17g-raster-state',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_g17g_raster_state_test],
    env : ['ASAHI_SHIM_CHIP=g18g', 'ASAHI_GL_NOOP_SHIM=1',
           'MESA_SHADER_CACHE_DISABLE=true'],
    suite : ['asahi'],
  )

  asahi_m5_mrt_resident_test = executable(
    'asahi-m5-mrt-resident',
    files('tests/test-agx-m5-mrt-resident.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  # g17s-kernel passes every submission through the M5 kernel's checks and
  # fails the run on a refused one.
  foreach chip : ['g17s', 'g17s-kernel']
    test(
      'asahi-' + chip + '-m5-mrt-resident',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_mrt_resident_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_zs_merge_test = executable(
    'asahi-zs-merge',
    files('tests/test-agx-zs-merge.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g17p', 'g17s']
    test(
      'asahi-' + chip + '-zs-merge',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_zs_merge_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_layer_transfer_test = executable(
    'asahi-m5-layer-transfer',
    files('tests/test-agx-m5-layer-transfer.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g17p', 'g17s']
    test(
      'asahi-' + chip + '-m5-layer-transfer',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_layer_transfer_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_pbo_draw_test = executable(
    'asahi-m5-pbo-draw',
    files('tests/test-agx-m5-pbo-draw.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  # g17s-kernel passes every submission through the M5 kernel's checks and
  # fails the run on a refused one.
  foreach chip : ['g17s', 'g17s-kernel']
    test(
      'asahi-' + chip + '-m5-pbo-draw',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_pbo_draw_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_discard_store_test = executable(
    'asahi-m5-discard-store',
    files('tests/test-agx-m5-discard-store.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel']
    test(
      'asahi-' + chip + '-m5-discard-store',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_discard_store_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_xfb_cpu_test = executable(
    'asahi-m5-xfb-cpu',
    files('tests/test-agx-xfb-cpu.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel']
    test(
      'asahi-' + chip + '-m5-xfb-cpu',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_xfb_cpu_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_swtnl_xfb_test = executable(
    'asahi-m5-swtnl-xfb',
    files('tests/test-agx-m5-swtnl-xfb.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel']
    test(
      'asahi-' + chip + '-m5-swtnl-xfb',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_swtnl_xfb_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_compute_scratch_test = executable(
    'asahi-m5-compute-scratch',
    files('tests/test-agx-m5-compute-scratch.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g17s', 'g17s-kernel']
    test(
      'asahi-' + chip + '-m5-compute-scratch',
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_compute_scratch_test,
      ],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_m5_compression_test = executable(
    'asahi-m5-compression',
    files('tests/test-agx-m5-compression.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  # Every submission passes the M5 kernel's checks, with and without the
  # compressed multisample ZLS feature bits, and a refused one fails the run.
  foreach msaa_zls : ['on', 'off']
    test(
      'asahi-g17s-kernel-m5-compression-msaa-zls-' + msaa_zls,
      prog_python,
      args : [
        files('tests/run-shim.py'), libasahi_noop_drm_shim,
        asahi_m5_compression_test,
      ],
      env : ['ASAHI_SHIM_CHIP=g17s-kernel', 'ASAHI_SHIM_M5_EXPECT_VALID=1',
             'MESA_SHADER_CACHE_DISABLE=true'] +
            (msaa_zls == 'off' ? ['ASAHI_SHIM_NO_M5_MSAA_ZLS_COMPRESSION=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  test(
    'asahi-g17p-texture-crawl',
    executable(
      'asahi-g17p-texture-crawl',
      files('tests/test-agx-g17p-texture-crawl.c'),
      include_directories : [
        inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
        inc_virtio_gpu, inc_virtio_vdrm,
      ],
      dependencies : [
        idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
        idep_libagx_shaders_h, idep_xmlconfig,
      ],
      link_with : [
        libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
        libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
      ],
    ),
    suite : ['asahi'],
  )
  test(
    'asahi-g17p-shadow-border',
    executable(
      'asahi-g17p-shadow-border',
      files('tests/test-agx-g17p-shadow-border.c'),
      include_directories : [
        inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
        inc_virtio_gpu, inc_virtio_vdrm,
      ],
      dependencies : [
        idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
        idep_libagx_shaders_h, idep_xmlconfig,
      ],
      link_with : [
        libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
        libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
      ],
    ),
    suite : ['asahi'],
  )

  asahi_vs_query_test = executable(
    'asahi-vs-query',
    files('tests/test-agx-vs-query.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )

  foreach chip : ['g13g', 'g15c', 'g15s', 'g17p', 't6041']
    foreach mode : ['vs', 'query']
      test(
        'asahi-' + chip + '-gallium-' + mode,
        prog_python,
        args : [
          files('tests/run-shim.py'),
          libasahi_noop_drm_shim,
          asahi_vs_query_test,
          mode,
        ],
        env : [
          'ASAHI_SHIM_CHIP=' + chip,
          'ASAHI_MESA_DEBUG=perf',
          'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
        ],
        suite : ['asahi'],
      )
    endforeach
  endforeach

  asahi_g17p_blit_test = executable(
    'asahi-g17p-blit',
    files('tests/test-agx-g17p-blit.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libagx3b_disasm, libgallium,
      libgalliumvl_stub,
    ],
  )

  asahi_priority_test = executable(
    'asahi-priority',
    files('tests/test-agx-priority.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach policy : ['allow', 'deny', 'once']
    test(
      'asahi-priority-' + policy,
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_priority_test],
      env : ['ASAHI_SHIM_CHIP=g13g'] + (policy == 'allow' ? [] : ['ASAHI_SHIM_HIGH_PRIORITY=' + policy]),
      suite : ['asahi'],
    )
  endforeach

  asahi_lazy_queue_test = executable(
    'asahi-lazy-queue',
    files('tests/test-agx-lazy-queue.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g17p']
    test(
      'asahi-lazy-queue-' + chip,
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_lazy_queue_test],
      env : ['ASAHI_SHIM_CHIP=' + chip],
      suite : ['asahi'],
    )
  endforeach

  test(
    'asahi-priority-shared',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_priority_test],
    env : ['ASAHI_SHIM_CHIP=g13g', 'ASAHI_MESA_DEBUG=1queue'],
    suite : ['asahi'],
  )

  if with_egl and with_glvnd
    asahi_egl_priority_test = executable(
      'asahi-egl-priority',
      files('tests/test-agx-egl-priority.c'),
      include_directories : [inc_include],
      dependencies : [dep_dl],
    )
    foreach policy : ['allow', 'deny', 'once']
      test(
        'asahi-egl-priority-' + policy,
        prog_python,
        args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_egl_priority_test],
        env : [
          'ASAHI_SHIM_CHIP=g13g',
          '__EGL_VENDOR_LIBRARY_FILENAMES=' + join_paths(meson.project_build_root(), 'src/egl/devenv_glvnd_egl.json'),
        ] + (policy == 'allow' ? [] : ['ASAHI_SHIM_HIGH_PRIORITY=' + policy]),
        suite : ['asahi'],
      )
    endforeach
  endif

  asahi_submit_test = executable(
    'asahi-submit',
    files('tests/test-agx-submit.c'),
    link_args : ['-Wl,--wrap=drmSyncobjWait'],
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  asahi_submit_retirement_test = executable(
    'asahi-submit-retirement',
    files('tests/test-agx-submit-retirement.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach scenario : [
    ['split-pending', '0'],
    ['split-completed', '1'],
    ['mixed-pending', '2'],
    ['mixed-completed', '3'],
    ['first-ioctl-failure', '4'],
    ['prepublication-no-fence', '5'],
    ['stale-output-generation', '6'],
    ['completed-error-fence', '7'],
    ['first-ioctl-partial', '8'],
    ['split-wait-error', '9'],
    ['mixed-wait-error', '10'],
    ['publication-probe-error', '11'],
    ['interrupted-wait', '12'],
  ]
    test(
      'asahi-g17p-submit-retirement-' + scenario[0],
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim,
              asahi_submit_retirement_test, scenario[1]],
      env : ['ASAHI_SHIM_CHIP=g17p'],
      suite : ['asahi'],
    )
  endforeach

  asahi_async_fence_test = executable(
    'asahi-async-fence',
    files('tests/test-agx-async-fence.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig, dep_dl,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  test(
    'asahi-g17p-async-fence',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_async_fence_test],
    env : ['ASAHI_SHIM_CHIP=g17p'],
    suite : ['asahi'],
  )

  foreach chip : ['g13g', 'g16g', 'g17p', 't6041']
    test(
      'asahi-' + chip + '-gallium-submit',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_submit_test],
      env : ['ASAHI_SHIM_CHIP=' + chip],
      suite : ['asahi'],
    )
  endforeach
  foreach chip : ['g17s-kernel', 't6041']
    test(
      'asahi-' + chip + '-gallium-server-wait',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_submit_test,
              'server-wait'],
      env : ['ASAHI_SHIM_CHIP=' + chip],
      suite : ['asahi'],
    )
    foreach prior : ['read', 'write']
      test(
        'asahi-' + chip + '-gallium-memory-barrier-after-' + prior,
        prog_python,
        args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_submit_test,
                'memory-barrier', prior],
        env : ['ASAHI_SHIM_CHIP=' + chip],
        suite : ['asahi'],
      )
    endforeach
  endforeach

  test(
    'asahi-g18g-single-compute-acquire',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim,
            asahi_submit_test, 'single-compute-acquire'],
    env : ['ASAHI_SHIM_CHIP=g18g'],
    suite : ['asahi'],
  )
  test(
    'asahi-g18g-compute-resources',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim,
            asahi_submit_test, 'g18-compute-resources'],
    env : ['ASAHI_SHIM_CHIP=g18g'],
    suite : ['asahi'],
  )

  asahi_threaded_context_test = executable(
    'asahi-threaded-context',
    files('tests/test-agx-threaded-context.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g16g', 'g17p']
    test(
      'asahi-' + chip + '-threaded-context',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_threaded_context_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  # The shim has to be preloaded before libc's open(), so the test runs the
  # binary through a wrapper that sets LD_PRELOAD and the chip selector.
  foreach chip : ['g13g', 'g17p', 't6041']
    test(
      'asahi-' + chip + '-gallium-xfb-program',
      prog_python,
      args : [
        files('tests/run-shim.py'),
        libasahi_noop_drm_shim,
        asahi_g17p_blit_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'AGX_TEST_XFB_COPY_PROGRAM=1',
      ],
      suite : ['asahi'],
    )

    # Linked-program vertex output shapes: clip distances and multiple user
    # varyings must reach the AGX3 vertex writeout with inlined UVS indices.
    test(
      'asahi-' + chip + '-gallium-vertex-output-shapes',
      prog_python,
      args : [
        files('tests/run-shim.py'),
        libasahi_noop_drm_shim,
        asahi_g17p_blit_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'AGX_TEST_VERTEX_OUTPUT_SHAPES=1',
      ],
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g13g', 'g15g', 'g15s', 'g16g', 'g17p', 't6041']
    test(
      'asahi-' + chip + '-gallium-interchange-shared-bo',
      prog_python,
      args : [
        files('tests/run-shim.py'),
        libasahi_noop_drm_shim,
        asahi_g17p_blit_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'AGX_TEST_INTERCHANGE_SHARED_BO=1',
      ],
      suite : ['asahi'],
    )
  endforeach

  test(
    'asahi-g17s-gallium-mipmap',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_g17p_blit_test],
    env : ['ASAHI_SHIM_CHIP=g17s', 'AGX_TEST_MIPMAP_HW=1'],
    suite : ['asahi'],
  )

  foreach chip : ['g17p', 't6041']
    test(
      'asahi-' + chip + '-gallium-blit',
      prog_python,
      args : [
        files('tests/run-shim.py'),
        libasahi_noop_drm_shim,
        asahi_g17p_blit_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_SHIM_VALIDATE_G17P_STREAM=1',
        'ASAHI_SHIM_G17P_EXPECT_COMPUTE=1',
        'ASAHI_SHIM_G17P_EXPECT_STRONG_COMPUTE_BARRIER=1',
      ],
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g13g', 'g17p']
    test(
      'asahi-' + chip + '-gallium-fast-clear',
      prog_python,
      args : [
        files('tests/run-shim.py'),
        libasahi_noop_drm_shim,
        asahi_g17p_blit_test,
      ],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'AGX_TEST_FAST_CLEAR_HW=1',
      ],
      suite : ['asahi'],
    )
  endforeach

  test(
    'asahi-g17p-gallium-blit-encode',
    prog_python,
    args : [
      files('tests/run-shim.py'),
      libasahi_noop_drm_shim,
      asahi_g17p_blit_test,
    ],
    env : [
      'ASAHI_SHIM_CHIP=g17p',
      'AGX_G17P_BLIT_REQUIRE_ENCODE=1',
    ],
    suite : ['asahi'],
  )

  asahi_desc_cache_test = executable(
    'asahi-desc-cache',
    files('tests/test-agx-desc-cache.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g15g', 'g16g', 'g17p', 'g17s', 'g18g']
    test(
      'asahi-' + chip + '-desc-cache',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_desc_cache_test],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'ASAHI_MESA_DEBUG=verify',
        'MESA_SHADER_CACHE_DISABLE=true',
      ] + (chip == 'g18g' ? ['ASAHI_GL_NOOP_SHIM=1'] : []),
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g14g', 'g17p']
    test(
      'asahi-' + chip + '-zero-lod-bias',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_zero_lod_bias_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g13g', 'g17p']
    test(
      'asahi-' + chip + '-reload-elision',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_reload_elision_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_repeat_draw_test = executable(
    'asahi-repeat-draw',
    files('tests/test-agx-repeat-draw.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g15g', 'g16g', 'g17p']
    test(
      'asahi-' + chip + '-repeat-draw',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_repeat_draw_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  foreach chip : ['g13g', 'g16g', 'g17p']
    test(
      'asahi-' + chip + '-image-copy-buffer',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_image_copy_buffer_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_g15_compute_preamble_test = executable(
    'asahi-g15-compute-preamble',
    files('tests/test-agx-g15-compute-preamble.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  test(
    'asahi-g15g-compute-preamble-legacy',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_g15_compute_preamble_test],
    env : ['ASAHI_SHIM_CHIP=g15g', 'MESA_SHADER_CACHE_DISABLE=true'],
    suite : ['asahi'],
  )
  test(
    'asahi-g15g-compute-preamble-spill',
    prog_python,
    args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_g15_compute_preamble_test],
    env : ['ASAHI_SHIM_CHIP=g15g', 'ASAHI_SHIM_G15G_TI_SPILL_LAUNCH=1', 'MESA_SHADER_CACHE_DISABLE=true'],
    suite : ['asahi'],
  )

  asahi_renderer_name_test = executable(
    'asahi-renderer-name',
    files('tests/test-agx-renderer-name.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g14g', 'g15g', 'g16g', 'g16s', 'g17p', 'g17s', 'g18g']
    test(
      'asahi-' + chip + '-renderer-name',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_renderer_name_test],
      env : [
        'ASAHI_SHIM_CHIP=' + chip,
        'DRIRC_CONFIGDIR=' + meson.current_source_dir(),
        'MESA_SHADER_CACHE_DISABLE=true',
      ],
      suite : ['asahi'],
    )
  endforeach

  asahi_staging_composite_test = executable(
    'asahi-staging-composite',
    files('tests/test-agx-staging-composite.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
  )
  foreach chip : ['g13g', 'g14g', 'g15g', 'g16g', 'g16s', 'g17p', 'g17s']
    test(
      'asahi-' + chip + '-staging-composite',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_staging_composite_test],
      env : ['ASAHI_SHIM_CHIP=' + chip, 'MESA_SHADER_CACHE_DISABLE=true'],
      suite : ['asahi'],
    )
  endforeach

  asahi_vbo_disk_cache_test = executable(
    'asahi-vbo-disk-cache',
    files('tests/test-agx-vbo-disk-cache.c'),
    include_directories : [
      inc_gallium_aux, inc_gallium, inc_include, inc_src, inc_asahi,
      inc_virtio_gpu, inc_virtio_vdrm,
    ],
    dependencies : [
      idep_nir, idep_mesautil, idep_agx_pack, dep_libdrm, idep_libagx,
      idep_libagx_shaders_h, idep_xmlconfig,
    ],
    link_with : [
      libasahi, libasahiwinsys, libasahi_compiler, libasahi_lib,
      libasahi_layout, libasahi_decode, libgallium, libgalliumvl_stub,
    ],
    build_by_default : false,
  )
  foreach chip : ['g13g', 'g17p', 'g17s']
    test(
      'asahi-' + chip + '-vbo-disk-cache',
      prog_python,
      args : [files('tests/run-shim.py'), libasahi_noop_drm_shim, asahi_vbo_disk_cache_test],
      env : ['ASAHI_SHIM_CHIP=' + chip],
      suite : ['asahi'],
    )
  endforeach
endif
