# Copyright © 2017 Intel Corporation
# SPDX-License-Identifier: MIT

# Mesa-local imports in the Python files must be declared here for correct
# dependency tracking.

vulkan_lite_runtime_files = files(
  'rmv/vk_rmv_common.c',
  'rmv/vk_rmv_exporter.c',
  'vk_blend.c',
  'vk_buffer.c',
  'vk_buffer_view.c',
  'vk_cmd_copy.c',
  'vk_cmd_enqueue.c',
  'vk_command_buffer.c',
  'vk_command_pool.c',
  'vk_debug_report.c',
  'vk_debug_utils.c',
  'vk_deferred_operation.c',
  'vk_descriptor_set_layout.c',
  'vk_descriptors.c',
  'vk_descriptor_update_template.c',
  'vk_device.c',
  'vk_device_generated_commands.c',
  'vk_device_memory.c',
  'vk_fence.c',
  'vk_framebuffer.c',
  'vk_graphics_state.c',
  'vk_image.c',
  'vk_log.c',
  'vk_meta_object_list.c',
  'vk_object.c',
  'vk_physical_device.c',
  'vk_pipeline_layout.c',
  'vk_query_pool.c',
  'vk_queue.c',
  'vk_render_pass.c',
  'vk_sampler.c',
  'vk_semaphore.c',
  'vk_standard_sample_locations.c',
  'vk_sync.c',
  'vk_sync_binary.c',
  'vk_sync_dummy.c',
  'vk_sync_timeline.c',
  'vk_synchronization.c',
  'vk_video.c',
  'vk_ycbcr_conversion.c',
)

vulkan_lite_runtime_deps = [
  vulkan_wsi_deps,
  idep_mesautil,
  idep_nir_headers,
  idep_vulkan_util,
]

if dep_libdrm.found()
  vulkan_lite_runtime_files += files('vk_drm_syncobj.c')
  vulkan_lite_runtime_deps += dep_libdrm
endif

if with_platform_android
  vulkan_lite_runtime_files += files('vk_android.c')
  vulkan_lite_runtime_deps += [dep_android, idep_u_gralloc]
endif

vk_common_entrypoints = custom_target(
  'vk_common_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['vk_common_entrypoints.h', 'vk_common_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@', '--prefix', 'vk_common',
    '--beta', with_vulkan_beta.to_string()
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

vk_cmd_queue = custom_target(
  'vk_cmd_queue',
  input : [vk_cmd_queue_gen, vk_api_xml],
  output : ['vk_cmd_queue.c', 'vk_cmd_queue.h'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@',
    '--out-c', '@OUTPUT0@', '--out-h', '@OUTPUT1@',
    '--beta', with_vulkan_beta.to_string()
  ],
  depend_files : vk_cmd_queue_gen_depend_files,
)

vk_cmd_enqueue_entrypoints = custom_target(
  'vk_cmd_enqueue_entrypoints',
  input : [vk_entrypoints_gen, vk_api_xml],
  output : ['vk_cmd_enqueue_entrypoints.h', 'vk_cmd_enqueue_entrypoints.c'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@', '--proto', '--weak',
    '--out-h', '@OUTPUT0@', '--out-c', '@OUTPUT1@',
    '--prefix', 'vk_cmd_enqueue', '--prefix', 'vk_cmd_enqueue_unless_primary',
    '--beta', with_vulkan_beta.to_string()
  ],
  depend_files : vk_entrypoints_gen_depend_files,
)

vk_dispatch_trampolines = custom_target(
  'vk_dispatch_trampolines',
  input : [vk_dispatch_trampolines_gen, vk_api_xml],
  output : ['vk_dispatch_trampolines.c', 'vk_dispatch_trampolines.h'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@',
    '--out-c', '@OUTPUT0@', '--out-h', '@OUTPUT1@',
    '--beta', with_vulkan_beta.to_string()
  ],
  depend_files : vk_dispatch_trampolines_gen_depend_files,
)

vk_physical_device_features = custom_target(
  'vk_physical_device_features',
  input : [vk_physical_device_features_gen, vk_api_xml],
  output : ['vk_physical_device_features.c', 'vk_physical_device_features.h'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@',
    '--out-c', '@OUTPUT0@', '--out-h', '@OUTPUT1@',
    '--beta', with_vulkan_beta.to_string()
  ],
  depend_files : vk_physical_device_features_gen_depend_files,
)

vk_physical_device_properties = custom_target(
  'vk_physical_device_properties',
  input : [vk_physical_device_properties_gen, vk_api_xml],
  output : ['vk_physical_device_properties.c', 'vk_physical_device_properties.h'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@',
    '--out-c', '@OUTPUT0@', '--out-h', '@OUTPUT1@',
    '--beta', with_vulkan_beta.to_string()
  ],
  depend_files : vk_physical_device_properties_gen_depend_files,
)

vk_physical_device_spirv_caps = custom_target(
  'vk_physical_device_spirv_caps',
  input : [vk_physical_device_spirv_caps_gen, vk_api_xml],
  output : 'vk_physical_device_spirv_caps.c',
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@',
    '--out-c', '@OUTPUT0@', '--beta', with_vulkan_beta.to_string()
  ],
  depend_files : vk_physical_device_spirv_caps_gen_depend_files,
)

vk_synchronization_helpers = custom_target(
  'vk_synchronization_helpers',
  input : [vk_synchronization_helpers_gen, vk_api_xml],
  output : 'vk_synchronization_helpers.c',
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@',
    '--out-c', '@OUTPUT0@',
    '--beta', with_vulkan_beta.to_string()
  ],
  depend_files : vk_synchronization_helpers_gen_depend_files,
)

vk_format_info = custom_target(
  'vk_format_info',
  input : ['vk_format_info_gen.py', vk_api_xml],
  output : ['vk_format_info.c', 'vk_format_info.h'],
  command : [
    prog_python, '@INPUT0@', '--xml', '@INPUT1@',
    '--out-c', '@OUTPUT0@', '--out-h', '@OUTPUT1@'
  ],
)

vulkan_lite_runtime_files += [
  vk_cmd_enqueue_entrypoints,
  vk_cmd_queue,
  vk_common_entrypoints,
  vk_dispatch_trampolines,
  vk_format_info,
  vk_physical_device_features,
  vk_physical_device_properties,
  vk_physical_device_spirv_caps,
  vk_synchronization_helpers,
]

# as a runtime library dep to ensure header gen order
vulkan_lite_runtime_header_gen_deps = declare_dependency(
  sources : [
    spirv_info_h,
    vk_cmd_enqueue_entrypoints[0],
    vk_cmd_queue[1],
    vk_common_entrypoints[0],
    vk_dispatch_trampolines[1],
    vk_format_info[1],
    vk_physical_device_features[1],
    vk_physical_device_properties[1],
  ],
)

vulkan_lite_runtime_deps += vulkan_lite_runtime_header_gen_deps

libvulkan_lite_runtime = static_library(
  'vulkan_lite_runtime',
  vulkan_lite_runtime_files,
  include_directories : [inc_include, inc_src],
  dependencies : vulkan_lite_runtime_deps,
  c_args : [c_msvc_compat_args, soong_compat_c_args, '-DMESA_VK_LOG=@0@'.format(get_option('debug').to_int())],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

libvulkan_lite_instance = static_library(
  'vulkan_lite_instance',
  ['vk_instance.c'],
  include_directories : [inc_include, inc_src],
  dependencies : vulkan_lite_runtime_deps,
  c_args : ['-DVK_LITE_RUNTIME_INSTANCE=1', c_msvc_compat_args, soong_compat_c_args],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

# The sources part is to ensure those generated headers used externally are
# indeed generated before being compiled with, as long as either one of below
# is included as a dependency:
# - idep_vulkan_lite_runtime_headers
# - idep_vulkan_lite_runtime
# - idep_vulkan_runtime_headers
# - idep_vulkan_runtime
idep_vulkan_lite_runtime_headers = declare_dependency(
  sources : [
    spirv_info_h,
    vk_cmd_enqueue_entrypoints[0],
    vk_cmd_queue[1],
    vk_common_entrypoints[0],
    vk_physical_device_features[1],
    vk_physical_device_properties[1],
  ],
  include_directories : include_directories('.'),
)

# This is likely a bug in the Meson VS backend, as MSVC with ninja works fine.
# See this discussion here:
# https://gitlab.freedesktop.org/mesa/mesa/-/merge_requests/10506
if get_option('backend').startswith('vs')
  idep_vulkan_lite_runtime = declare_dependency(
    link_with : [libvulkan_lite_runtime, libvulkan_lite_instance],
    dependencies : [idep_vulkan_lite_runtime_headers, vulkan_lite_runtime_deps]
  )
else
  idep_vulkan_lite_runtime = declare_dependency(
    # Instruct users of this library to link with --whole-archive.  Otherwise,
    # our weak function overloads may not resolve properly.
    link_whole : [libvulkan_lite_runtime, libvulkan_lite_instance],
    dependencies : [idep_vulkan_lite_runtime_headers, vulkan_lite_runtime_deps]
  )
endif

vulkan_runtime_files = files(
  'vk_meta.c',
  'vk_meta_blit_resolve.c',
  'vk_meta_clear.c',
  'vk_meta_copy_fill_update.c',
  'vk_meta_draw_rects.c',
  'vk_nir.c',
  'vk_nir_convert_ycbcr.c',
  'vk_nir_lower_descriptor_heaps.c',
  'vk_pipeline.c',
  'vk_pipeline_cache.c',
  'vk_shader.c',
  'vk_shader_module.c',
  'vk_texcompress_etc2.c',
)

vulkan_runtime_deps = [
  vulkan_lite_runtime_deps,
  idep_nir,
  idep_vtn,
]

if prog_glslang.found()
  if with_bvh
    subdir('bvh')
    vulkan_runtime_files += files('vk_acceleration_structure.c')
    vulkan_runtime_files += bvh_spv
  endif
  vulkan_runtime_files += files('vk_texcompress_astc.c')
  vulkan_runtime_files += custom_target(
    'astc_spv.h',
    input : astc_decoder_glsl_file,
    output : 'astc_spv.h',
    command : [
      prog_glslang, '-V', '-S', 'comp', '-x', '-o', '@OUTPUT@', '@INPUT@',
      glslang_quiet, glslang_depfile,
    ],
    depfile : 'astc_spv.h.d',
  )
endif

libvulkan_runtime = static_library(
  'vulkan_runtime',
  [vulkan_runtime_files],
  include_directories : [inc_include, inc_src],
  dependencies : vulkan_runtime_deps,
  c_args : [c_msvc_compat_args, soong_compat_c_args],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

libvulkan_instance = static_library(
  'vulkan_instance',
  ['vk_instance.c'],
  include_directories : [inc_include, inc_src],
  dependencies : vulkan_runtime_deps,
  c_args : ['-DVK_LITE_RUNTIME_INSTANCE=0', c_msvc_compat_args, soong_compat_c_args],
  gnu_symbol_visibility : 'hidden',
  build_by_default : false,
)

if get_option('backend').startswith('vs')
  idep_vulkan_runtime_body = declare_dependency(
    link_with : [libvulkan_lite_runtime, libvulkan_runtime, libvulkan_instance],
    dependencies : vulkan_runtime_deps,
  )
else
  idep_vulkan_runtime_body = declare_dependency(
    link_whole : [libvulkan_lite_runtime, libvulkan_runtime, libvulkan_instance],
    dependencies : vulkan_runtime_deps,
  )
endif

idep_vulkan_runtime_headers = [idep_vulkan_lite_runtime_headers]
idep_vulkan_runtime_headers += declare_dependency(
  include_directories : include_directories('bvh'),
)

idep_vulkan_runtime = declare_dependency(
  dependencies : [
    idep_vulkan_runtime_headers,
    idep_vulkan_runtime_body,
  ]
)

if with_tests
  test(
    'vk_queue_dropped_signal',
    executable(
      'vk_queue_dropped_signal_test',
      'tests/vk_queue_dropped_signal_test.c',
      include_directories : [inc_include, inc_src],
      dependencies : [vulkan_lite_runtime_deps, idep_vulkan_lite_runtime_headers],
      link_with : [libvulkan_lite_runtime, libvulkan_lite_instance],
    ),
    suite : ['vulkan'],
    timeout : 10,
  )
endif

if with_tests and dep_libdrm.found()
  test(
    'vk_drm_syncobj_pending_wait',
    executable(
      'vk_drm_syncobj_pending_wait_test',
      'tests/vk_drm_syncobj_pending_wait_test.c',
      include_directories : [inc_include, inc_src],
      dependencies : [vulkan_lite_runtime_deps, idep_vulkan_lite_runtime_headers],
      link_with : [libvulkan_lite_runtime, libvulkan_lite_instance],
    ),
    suite : ['vulkan', 'drm-syncobj'],
    timeout : 10,
  )
endif

if with_tests
  test(
    'vk_queue_lost_submit',
    executable(
      'vk_queue_lost_submit_test',
      'tests/vk_queue_lost_submit_test.c',
      include_directories : [inc_include, inc_src],
      dependencies : [vulkan_lite_runtime_deps, idep_vulkan_lite_runtime_headers],
      link_with : [libvulkan_lite_runtime, libvulkan_lite_instance],
    ),
    suite : ['vulkan'],
    timeout : 10,
  )
  vk_queue_wrap_args = ['-Wl,--wrap=thrd_create,--wrap=cnd_signal,--wrap=cnd_wait,--wrap=mtx_lock']
  # LTO resolves the shim's thread calls before the linker applies --wrap,
  # so the wrapped cases only work in a build without LTO.
  vk_queue_lto = get_option('b_lto')
  foreach a : get_option('c_args') + get_option('c_link_args')
    if a.startswith('-flto')
      vk_queue_lto = true
    endif
  endforeach
  with_vk_queue_wrap_tests = host_machine.system() == 'linux' and not vk_queue_lto and cc.has_link_argument(vk_queue_wrap_args[0])
  vk_queue_pending_wait_test = executable(
    'vk_queue_pending_wait_test',
    'tests/vk_queue_pending_wait_test.c',
    include_directories : [inc_include, inc_src],
    dependencies : [vulkan_lite_runtime_deps, idep_vulkan_lite_runtime_headers],
    link_with : [libvulkan_lite_runtime, libvulkan_lite_instance],
    c_args : with_vk_queue_wrap_tests ? ['-DVK_QUEUE_TEST_WRAP_THREAD'] : [],
    link_args : with_vk_queue_wrap_tests ? vk_queue_wrap_args : [],
  )
  test('vk_queue_pending_wait', vk_queue_pending_wait_test, suite : ['vulkan'], timeout : 10)
  if with_vk_queue_wrap_tests
    foreach case : [
      'handoff', 'wait_idle', 'teardown', 'failure', 'threaded_teardown',
      'temporary_submit2', 'temporary_bind_sparse',
      'multibatch_submit2', 'multibatch_bind_sparse',
      'batch_alloc_failure', 'lost_idle', 'lost_idle_unrelated',
      'idle_wait_error', 'idle_wait_error_threaded', 'idle_wait_error_claimed',
      'driver_oom_submit2', 'driver_oom_legacy', 'driver_oom_sparse',
      'alloc_oom_submit2', 'alloc_oom_legacy', 'alloc_oom_sparse', 'move_oom',
      'command_batch_submit2', 'command_batch_legacy',
      'dummy_oom', 'simultaneous_oom', 'simultaneous_oom_threaded',
      'loss_while_flushing', 'loss_while_flushing_backend', 'loss_while_flushing_backend_zero',
      'loss_while_flushing_status', 'loss_while_flushing_backend_status',
      'driver_loss_fence', 'driver_loss_semaphore', 'driver_loss_idle', 'driver_loss_worker',
      'driver_loss_prepare', 'driver_loss_copy', 'driver_loss_fence_fd', 'driver_loss_semaphore_fd',
      'lost_host_waits', 'lost_host_waits_no_signal', 'lost_host_waits_callback',
      'multibatch_ready_submit2', 'multibatch_ready_bind_sparse',
      'multibatch_unready_submit2', 'multibatch_unready_bind_sparse',
      'submit_loss_fast_path', 'submit_loss_signal', 'submit_loss_batches',
      'submit_loss_sparse', 'submit_loss_already_lost',
    ]
      test('vk_queue_escalation_' + case, vk_queue_pending_wait_test,
           args : [case], suite : ['vulkan'], timeout : 10)
    endforeach
  endif
  test(
    'vk_queue_signal_destroy',
    executable(
      'vk_queue_signal_destroy_test',
      'tests/vk_queue_signal_destroy_test.c',
      include_directories : [inc_include, inc_src],
      dependencies : [vulkan_lite_runtime_deps, idep_vulkan_lite_runtime_headers],
      link_with : [libvulkan_lite_runtime, libvulkan_lite_instance],
    ),
    suite : ['vulkan'],
    timeout : 10,
  )
endif

if with_tests and host_machine.system() == 'linux'
  test(
    'vk_sync_solaris_atomic',
    executable(
      'vk_sync_solaris_atomic_test',
      'tests/vk_sync_solaris_atomic_test.c',
      include_directories : [inc_include, inc_src, include_directories('tests/solaris')],
    ),
    suite : ['vulkan'],
  )
endif
