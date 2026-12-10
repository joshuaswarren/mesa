/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 *
 * Wayland presentation support against compositors that offer no format the
 * device can present.
 *
 * A hardware Vulkan device presents to Wayland through zwp_linux_dmabuf_v1
 * only. KWin compositing in software, after its EGL setup failed, still has
 * a linux-dmabuf global, but none of its formats left anything for
 * vkGetPhysicalDeviceSurfaceFormatsKHR() to list. The WSI kept reporting
 * the surface as supported and returned zero formats. vkcube trusts the
 * spec's promise of at least one format, so it created its swapchain with
 * the garbage past the end of the empty list. The driver refused views of
 * images in that format, and vkcube crashed in vkCmdBeginRenderPass on the
 * null attachment.
 *
 * The test serves Wayland from a thread of its own, over a socket pair, in
 * four setups: no linux-dmabuf global, a format table with no format the WSI
 * maps to a Vulkan format, XRGB8888 alone (opaque, with no alpha variant to
 * pair with), and ARGB8888 + XRGB8888. The feedback's main device is not the
 * GPU, as with KWin's software compositing. In every setup the surface must
 * be supported exactly when vkGetPhysicalDeviceSurfaceFormatsKHR() lists a
 * format, and vkGetPhysicalDeviceWaylandPresentationSupportKHR() must agree.
 * Only the last setup is supported, and it lists B8G8R8A8_UNORM.
 *
 * Usage: hk-wsi-wayland-formats   Exit status 0 = pass.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/sysmacros.h>
#include <sys/types.h>
#include <unistd.h>

#include <wayland-client.h>
#include <wayland-server.h>

#define VK_USE_PLATFORM_WAYLAND_KHR
#include <vulkan/vulkan.h>

#include "drm-uapi/drm_fourcc.h"
/* The stable and unstable linux-dmabuf XML define the same zwp_linux_dmabuf_v1
 * interfaces; only the generated header's name follows the XML file. */
#if __has_include("linux-dmabuf-v1-server-protocol.h")
#include "linux-dmabuf-v1-server-protocol.h"
#else
#include "linux-dmabuf-unstable-v1-server-protocol.h"
#endif

#define CHECK(call)                                                            \
   do {                                                                        \
      VkResult r = (call);                                                     \
      if (r != VK_SUCCESS) {                                                   \
         fprintf(stderr, "%s: %d\n", #call, r);                                \
         exit(2);                                                              \
      }                                                                        \
   } while (0)

struct format_entry {
   uint32_t format;
   uint32_t padding;
   uint64_t modifier;
};

struct setup {
   const char *name;
   bool dmabuf;
   const struct format_entry *formats;
   unsigned num_formats;
   bool expect_supported;
};

struct server {
   const struct setup *setup;
   struct wl_display *display;
   pthread_t thread;
};

/* ------------------------------------------------------------------------ */
/* Server                                                                   */
/* ------------------------------------------------------------------------ */

/* wl_surface, wl_region and zwp_linux_buffer_params_v1 are created but never
 * used: destroy them on request 0 (destroy for all three), ignore the rest.
 */
static int
destroy_only_dispatcher(const void *data, void *target, uint32_t opcode,
                        const struct wl_message *msg, union wl_argument *args)
{
   if (opcode == 0)
      wl_resource_destroy(target);
   return 0;
}

static void
create_destroy_only(struct wl_client *client, const struct wl_interface *iface,
                    uint32_t version, uint32_t id)
{
   struct wl_resource *res = wl_resource_create(client, iface, version, id);
   if (!res) {
      wl_client_post_no_memory(client);
      return;
   }
   wl_resource_set_dispatcher(res, destroy_only_dispatcher, NULL, NULL, NULL);
}

static void
compositor_create_surface(struct wl_client *client, struct wl_resource *res,
                          uint32_t id)
{
   create_destroy_only(client, &wl_surface_interface,
                       wl_resource_get_version(res), id);
}

static void
compositor_create_region(struct wl_client *client, struct wl_resource *res,
                         uint32_t id)
{
   create_destroy_only(client, &wl_region_interface, 1, id);
}

static const struct wl_compositor_interface compositor_impl = {
   .create_surface = compositor_create_surface,
   .create_region = compositor_create_region,
};

static void
bind_compositor(struct wl_client *client, void *data, uint32_t version,
                uint32_t id)
{
   struct wl_resource *res =
      wl_resource_create(client, &wl_compositor_interface, version, id);
   if (!res) {
      wl_client_post_no_memory(client);
      return;
   }
   wl_resource_set_implementation(res, &compositor_impl, data, NULL);
}

static void
resource_destroy(struct wl_client *client, struct wl_resource *res)
{
   wl_resource_destroy(res);
}

static const struct zwp_linux_dmabuf_feedback_v1_interface feedback_impl = {
   .destroy = resource_destroy,
};

static void
send_device(struct wl_resource *fb, bool tranche, dev_t dev)
{
   struct wl_array array;
   wl_array_init(&array);
   dev_t *d = wl_array_add(&array, sizeof(*d));
   if (d) {
      *d = dev;
      if (tranche)
         zwp_linux_dmabuf_feedback_v1_send_tranche_target_device(fb, &array);
      else
         zwp_linux_dmabuf_feedback_v1_send_main_device(fb, &array);
   }
   wl_array_release(&array);
}

/* One tranche with every entry of the setup's format table. The device is
 * not a GPU (10:257, a misc device), as in the KWin software-compositing
 * feedback that tripped this.
 */
static void
send_feedback(struct server *s, struct wl_client *client, uint32_t version,
              uint32_t id)
{
   const struct setup *setup = s->setup;
   struct wl_resource *fb = wl_resource_create(
      client, &zwp_linux_dmabuf_feedback_v1_interface, version, id);
   if (!fb) {
      wl_client_post_no_memory(client);
      return;
   }
   wl_resource_set_implementation(fb, &feedback_impl, s, NULL);

   size_t size = setup->num_formats * sizeof(struct format_entry);
   int fd = memfd_create("hk-wsi-wayland-format-table", MFD_CLOEXEC);
   if (fd < 0 || write(fd, setup->formats, size) != (ssize_t)size) {
      perror("format table");
      exit(2);
   }
   zwp_linux_dmabuf_feedback_v1_send_format_table(fb, fd, size);
   close(fd);

   const dev_t dev = makedev(10, 257);
   send_device(fb, false, dev);
   send_device(fb, true, dev);

   struct wl_array indices;
   wl_array_init(&indices);
   for (unsigned i = 0; i < setup->num_formats; i++) {
      uint16_t *index = wl_array_add(&indices, sizeof(*index));
      if (index)
         *index = i;
   }
   zwp_linux_dmabuf_feedback_v1_send_tranche_formats(fb, &indices);
   wl_array_release(&indices);

   zwp_linux_dmabuf_feedback_v1_send_tranche_flags(fb, 0);
   zwp_linux_dmabuf_feedback_v1_send_tranche_done(fb);
   zwp_linux_dmabuf_feedback_v1_send_done(fb);
}

static void
dmabuf_create_params(struct wl_client *client, struct wl_resource *res,
                     uint32_t id)
{
   create_destroy_only(client, &zwp_linux_buffer_params_v1_interface,
                       wl_resource_get_version(res), id);
}

static void
dmabuf_get_default_feedback(struct wl_client *client, struct wl_resource *res,
                            uint32_t id)
{
   send_feedback(wl_resource_get_user_data(res), client,
                 wl_resource_get_version(res), id);
}

static void
dmabuf_get_surface_feedback(struct wl_client *client, struct wl_resource *res,
                            uint32_t id, struct wl_resource *surface)
{
   send_feedback(wl_resource_get_user_data(res), client,
                 wl_resource_get_version(res), id);
}

static const struct zwp_linux_dmabuf_v1_interface dmabuf_impl = {
   .destroy = resource_destroy,
   .create_params = dmabuf_create_params,
   .get_default_feedback = dmabuf_get_default_feedback,
   .get_surface_feedback = dmabuf_get_surface_feedback,
};

static void
bind_dmabuf(struct wl_client *client, void *data, uint32_t version, uint32_t id)
{
   struct wl_resource *res =
      wl_resource_create(client, &zwp_linux_dmabuf_v1_interface, version, id);
   if (!res) {
      wl_client_post_no_memory(client);
      return;
   }
   wl_resource_set_implementation(res, &dmabuf_impl, data, NULL);
}

static void *
server_run(void *data)
{
   struct server *s = data;
   wl_display_run(s->display);
   return NULL;
}

/* Returns the client end of the connection. */
static int
server_start(struct server *s, const struct setup *setup)
{
   int sv[2];
   if (socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sv) < 0) {
      perror("socketpair");
      exit(2);
   }

   s->setup = setup;
   s->display = wl_display_create();
   if (!s->display || wl_display_init_shm(s->display) < 0 ||
       !wl_global_create(s->display, &wl_compositor_interface, 4, s,
                         bind_compositor) ||
       (setup->dmabuf &&
        !wl_global_create(s->display, &zwp_linux_dmabuf_v1_interface, 4, s,
                          bind_dmabuf)) ||
       !wl_client_create(s->display, sv[0])) {
      fprintf(stderr, "cannot set up the Wayland server\n");
      exit(2);
   }

   if (pthread_create(&s->thread, NULL, server_run, s)) {
      fprintf(stderr, "pthread_create failed\n");
      exit(2);
   }

   return sv[1];
}

static void
server_stop(struct server *s)
{
   wl_display_terminate(s->display);
   pthread_join(s->thread, NULL);
   wl_display_destroy(s->display);
}

/* ------------------------------------------------------------------------ */
/* Client                                                                   */
/* ------------------------------------------------------------------------ */

static void
registry_global(void *data, struct wl_registry *registry, uint32_t name,
                const char *interface, uint32_t version)
{
   struct wl_compositor **compositor = data;
   if (!strcmp(interface, wl_compositor_interface.name))
      *compositor = wl_registry_bind(registry, name, &wl_compositor_interface, 4);
}

static void
registry_global_remove(void *data, struct wl_registry *registry, uint32_t name)
{
}

static const struct wl_registry_listener registry_listener = {
   .global = registry_global,
   .global_remove = registry_global_remove,
};

static bool
run_setup(VkInstance instance, VkPhysicalDevice pdev, const struct setup *setup)
{
   struct server server;
   int fd = server_start(&server, setup);

   struct wl_display *wl = wl_display_connect_to_fd(fd);
   if (!wl) {
      fprintf(stderr, "wl_display_connect_to_fd failed\n");
      exit(2);
   }
   struct wl_compositor *compositor = NULL;
   struct wl_registry *registry = wl_display_get_registry(wl);
   wl_registry_add_listener(registry, &registry_listener, &compositor);
   wl_display_roundtrip(wl);
   if (!compositor) {
      fprintf(stderr, "no wl_compositor\n");
      exit(2);
   }
   struct wl_surface *wl_surface = wl_compositor_create_surface(compositor);

   const VkWaylandSurfaceCreateInfoKHR surface_info = {
      .sType = VK_STRUCTURE_TYPE_WAYLAND_SURFACE_CREATE_INFO_KHR,
      .display = wl,
      .surface = wl_surface,
   };
   VkSurfaceKHR surface;
   CHECK(vkCreateWaylandSurfaceKHR(instance, &surface_info, NULL, &surface));

   uint32_t num_families = 0;
   vkGetPhysicalDeviceQueueFamilyProperties(pdev, &num_families, NULL);

   bool supported = false, display_supported = false;
   for (uint32_t i = 0; i < num_families; i++) {
      VkBool32 s = VK_FALSE;
      CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(pdev, i, surface, &s));
      supported |= s;
      display_supported |=
         vkGetPhysicalDeviceWaylandPresentationSupportKHR(pdev, i, wl);
   }

   uint32_t num_formats = 0;
   VkResult fr =
      vkGetPhysicalDeviceSurfaceFormatsKHR(pdev, surface, &num_formats, NULL);
   VkSurfaceFormatKHR *formats =
      calloc(num_formats ? num_formats : 1, sizeof(*formats));
   if (fr == VK_SUCCESS && num_formats)
      fr = vkGetPhysicalDeviceSurfaceFormatsKHR(pdev, surface, &num_formats,
                                                formats);
   if (fr != VK_SUCCESS)
      num_formats = 0;

   bool has_bgra8 = false, has_undefined = false;
   for (uint32_t i = 0; i < num_formats; i++) {
      has_bgra8 |= formats[i].format == VK_FORMAT_B8G8R8A8_UNORM;
      has_undefined |= formats[i].format == VK_FORMAT_UNDEFINED;
   }
   free(formats);

   bool ok = true;
   const char *why = "";
   if (supported != (num_formats > 0)) {
      ok = false;
      why = supported ? "supported with an empty format list"
                      : "formats listed for an unsupported surface";
   } else if (supported != setup->expect_supported) {
      ok = false;
      why = "wrong support answer";
   } else if (display_supported != supported) {
      ok = false;
      why = "vkGetPhysicalDeviceWaylandPresentationSupportKHR disagrees";
   } else if (setup->expect_supported && !has_bgra8) {
      ok = false;
      why = "B8G8R8A8_UNORM not listed";
   } else if (has_undefined) {
      ok = false;
      why = "VK_FORMAT_UNDEFINED listed";
   }

   printf("%-36s surface %s, display %s, %u formats (result %d): %s%s%s\n",
          setup->name, supported ? "supported" : "unsupported",
          display_supported ? "supported" : "unsupported", num_formats, fr,
          ok ? "ok" : "FAIL", ok ? "" : ": ", why);

   vkDestroySurfaceKHR(instance, surface, NULL);
   wl_proxy_destroy((struct wl_proxy *)wl_surface);
   wl_proxy_destroy((struct wl_proxy *)compositor);
   wl_registry_destroy(registry);
   wl_display_roundtrip(wl);
   wl_display_disconnect(wl);
   server_stop(&server);

   return ok;
}

static const struct format_entry no_vulkan_format[] = {
   {DRM_FORMAT_NV12, 0, DRM_FORMAT_MOD_LINEAR},
   {DRM_FORMAT_R8, 0, DRM_FORMAT_MOD_LINEAR},
   {DRM_FORMAT_YUYV, 0, DRM_FORMAT_MOD_LINEAR},
};

static const struct format_entry opaque_only[] = {
   {DRM_FORMAT_XRGB8888, 0, DRM_FORMAT_MOD_LINEAR},
};

static const struct format_entry argb_xrgb[] = {
   {DRM_FORMAT_ARGB8888, 0, DRM_FORMAT_MOD_LINEAR},
   {DRM_FORMAT_XRGB8888, 0, DRM_FORMAT_MOD_LINEAR},
};

static const struct setup setups[] = {
   {"no linux-dmabuf global", false, argb_xrgb, 2, false},
   {"no format with a Vulkan equivalent", true, no_vulkan_format, 3, false},
   {"XRGB8888 only", true, opaque_only, 1, false},
   {"ARGB8888 + XRGB8888", true, argb_xrgb, 2, true},
};

int
main(void)
{
   const char *extensions[] = {
      VK_KHR_SURFACE_EXTENSION_NAME,
      VK_KHR_WAYLAND_SURFACE_EXTENSION_NAME,
   };
   const VkApplicationInfo app = {
      .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
      .pApplicationName = "hk-wsi-wayland-formats",
      .apiVersion = VK_API_VERSION_1_3,
   };
   const VkInstanceCreateInfo instance_info = {
      .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
      .pApplicationInfo = &app,
      .enabledExtensionCount = 2,
      .ppEnabledExtensionNames = extensions,
   };
   VkInstance instance;
   CHECK(vkCreateInstance(&instance_info, NULL, &instance));

   uint32_t num_pdevs = 1;
   VkPhysicalDevice pdev;
   VkResult r = vkEnumeratePhysicalDevices(instance, &num_pdevs, &pdev);
   if ((r != VK_SUCCESS && r != VK_INCOMPLETE) || num_pdevs == 0) {
      fprintf(stderr, "no physical device (%d)\n", r);
      return 2;
   }
   VkPhysicalDeviceProperties props;
   vkGetPhysicalDeviceProperties(pdev, &props);
   printf("device: %s\n", props.deviceName);

   bool ok = true;
   for (unsigned i = 0; i < sizeof(setups) / sizeof(setups[0]); i++)
      ok &= run_setup(instance, pdev, &setups[i]);

   vkDestroyInstance(instance, NULL);
   printf("%s\n", ok ? "PASS" : "FAIL");
   return ok ? 0 : 1;
}
