/* SPDX-License-Identifier: MIT */

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xf86drm.h>
#include <xf86drmMode.h>

#include "vk_alloc.h"
#include "vk_physical_device.h"
#include "wsi_common.h"
#include "wsi_common_display.h"
#include "wsi_common_entrypoints.h"
#include "wsi_common_private.h"

struct mock_connector {
   uint32_t id;
   drmModeConnection connection;
   bool has_crtc_id;
   bool has_dpms;
   bool get_connector_fails;
   int get_connector_errno;
};

struct mock_drm_state {
   bool is_master;
   bool atomic_supported;
   bool get_resources_fails;
   int get_resources_errno;
   bool get_property_fails;
   uint32_t get_property_fail_id;
   int get_property_errno;
   int drop_master_calls;
   int atomic_cap_calls;
   int get_resources_calls;
   unsigned num_connectors;
   struct mock_connector connectors[4];
};

static struct mock_drm_state mock;

static void
require(bool condition, const char *message)
{
   if (!condition) {
      fprintf(stderr, "FAIL: %s\n", message);
      abort();
   }
}

static void
mock_reset(void)
{
   memset(&mock, 0, sizeof(mock));
}

int
drmAuthMagic(int fd, drm_magic_t magic)
{
   (void)fd;
   (void)magic;
   return mock.is_master ? -EINVAL : -EACCES;
}

int
drmDropMaster(int fd)
{
   (void)fd;
   mock.drop_master_calls++;
   return 0;
}

int
drmSetClientCap(int fd, uint64_t capability, uint64_t value)
{
   (void)fd;
   if (capability == DRM_CLIENT_CAP_ATOMIC && value == 1) {
      mock.atomic_cap_calls++;
      if (!mock.atomic_supported) {
         errno = EOPNOTSUPP;
         return -1;
      }
   }
   return 0;
}

drmModeResPtr
drmModeGetResources(int fd)
{
   (void)fd;
   mock.get_resources_calls++;
   if (mock.get_resources_fails) {
      errno = mock.get_resources_errno;
      return NULL;
   }

   drmModeResPtr res = calloc(1, sizeof(*res));
   require(res != NULL, "alloc drmModeRes");
   res->count_connectors = (int)mock.num_connectors;
   if (mock.num_connectors > 0) {
      res->connectors = calloc(mock.num_connectors, sizeof(uint32_t));
      require(res->connectors != NULL, "alloc connectors");
      for (unsigned i = 0; i < mock.num_connectors; i++)
         res->connectors[i] = mock.connectors[i].id;
   }
   return res;
}

void
drmModeFreeResources(drmModeResPtr ptr)
{
   if (!ptr)
      return;
   free(ptr->connectors);
   free(ptr);
}

static const struct mock_connector *
find_mock_connector(uint32_t connector_id)
{
   for (unsigned i = 0; i < mock.num_connectors; i++) {
      if (mock.connectors[i].id == connector_id)
         return &mock.connectors[i];
   }
   return NULL;
}

static drmModeConnectorPtr
build_mock_connector(uint32_t connector_id)
{
   const struct mock_connector *mc = find_mock_connector(connector_id);
   if (!mc) {
      errno = ENOENT;
      return NULL;
   }
   if (mc->get_connector_fails) {
      errno = mc->get_connector_errno;
      return NULL;
   }

   drmModeConnectorPtr conn = calloc(1, sizeof(*conn));
   require(conn != NULL, "alloc drmModeConnector");
   conn->connector_id = mc->id;
   conn->connection = mc->connection;

   uint32_t prop_ids[2];
   uint64_t prop_vals[2];
   int count = 0;
   if (mc->has_dpms) {
      prop_ids[count] = 1;
      prop_vals[count] = 0;
      count++;
   }
   if (mc->has_crtc_id) {
      prop_ids[count] = 2;
      prop_vals[count] = 0;
      count++;
   }

   conn->count_props = count;
   if (count > 0) {
      conn->props = calloc(count, sizeof(uint32_t));
      conn->prop_values = calloc(count, sizeof(uint64_t));
      require(conn->props && conn->prop_values, "alloc connector props");
      memcpy(conn->props, prop_ids, count * sizeof(uint32_t));
      memcpy(conn->prop_values, prop_vals, count * sizeof(uint64_t));
   }
   return conn;
}

drmModeConnectorPtr
drmModeGetConnector(int fd, uint32_t connector_id)
{
   (void)fd;
   return build_mock_connector(connector_id);
}

drmModeConnectorPtr
drmModeGetConnectorCurrent(int fd, uint32_t connector_id)
{
   (void)fd;
   return build_mock_connector(connector_id);
}

void
drmModeFreeConnector(drmModeConnectorPtr ptr)
{
   if (!ptr)
      return;
   free(ptr->props);
   free(ptr->prop_values);
   free(ptr);
}

drmModePropertyPtr
drmModeGetProperty(int fd, uint32_t property_id)
{
   (void)fd;
   if (mock.get_property_fails &&
       (mock.get_property_fail_id == 0 ||
        mock.get_property_fail_id == property_id)) {
      errno = mock.get_property_errno;
      return NULL;
   }
   drmModePropertyPtr prop = calloc(1, sizeof(*prop));
   require(prop != NULL, "alloc drmModeProperty");
   prop->prop_id = property_id;
   if (property_id == 1)
      snprintf(prop->name, sizeof(prop->name), "DPMS");
   else if (property_id == 2)
      snprintf(prop->name, sizeof(prop->name), "CRTC_ID");
   else {
      free(prop);
      return NULL;
   }
   return prop;
}

void
drmModeFreeProperty(drmModePropertyPtr ptr)
{
   free(ptr);
}

struct test_pdev {
   struct vk_physical_device vk;
   struct wsi_device wsi;
};

static bool
mock_can_present(VkPhysicalDevice physicalDevice, int fd)
{
   (void)physicalDevice;
   (void)fd;
   return true;
}

static void
test_pdev_init(struct test_pdev *tp, int display_fd)
{
   memset(tp, 0, sizeof(*tp));
   vk_object_base_init(NULL, &tp->vk.base, VK_OBJECT_TYPE_PHYSICAL_DEVICE);
   tp->vk.wsi_device = &tp->wsi;
   tp->wsi.pdevice = vk_physical_device_to_handle(&tp->vk);
   tp->wsi.can_present_on_device = mock_can_present;

   VkResult res =
      wsi_display_init_wsi(&tp->wsi, vk_default_allocator(), display_fd);
   require(res == VK_SUCCESS, "wsi_display_init_wsi must succeed");
}

static void
test_pdev_finish(struct test_pdev *tp)
{
   wsi_display_finish_wsi(&tp->wsi, vk_default_allocator());
   vk_object_base_finish(&tp->vk.base);
}

/* Reproduces nouveau default (nouveau.atomic=0) on an eGPU where no
 * compositor holds DRM master: open() becomes master, DRM_CLIENT_CAP_ATOMIC
 * fails with EOPNOTSUPP, and connectors expose DPMS without CRTC_ID.
 */
static void
test_non_atomic_master_fd_returns_empty_planes(void)
{
   mock_reset();
   mock.is_master = true;
   mock.atomic_supported = false;
   mock.num_connectors = 2;
   mock.connectors[0] = (struct mock_connector){
      .id = 40,
      .connection = DRM_MODE_CONNECTED,
      .has_dpms = true,
      .has_crtc_id = false,
   };
   mock.connectors[1] = (struct mock_connector){
      .id = 41,
      .connection = DRM_MODE_DISCONNECTED,
      .has_dpms = true,
      .has_crtc_id = false,
   };

   struct test_pdev tp;
   test_pdev_init(&tp, 7);

   require(mock.atomic_cap_calls == 1,
           "wsi_display_init_wsi must probe DRM_CLIENT_CAP_ATOMIC");
   require(mock.drop_master_calls == 1,
           "wsi_display_init_wsi must drop DRM master even without atomic KMS");

   uint32_t plane_count = 99;
   VkResult res = wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &plane_count, NULL);
   require(res == VK_SUCCESS,
           "display plane query on non-atomic DRM device must return VK_SUCCESS");
   require(plane_count == 0,
           "display plane query on non-atomic DRM device must report 0 planes");

   uint32_t disp_count = 99;
   res = wsi_GetPhysicalDeviceDisplayPropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &disp_count, NULL);
   require(res == VK_SUCCESS,
           "display query on non-atomic DRM device must return VK_SUCCESS");
   require(disp_count == 0,
           "display query on non-atomic DRM device must report 0 displays");
   require(mock.get_resources_calls == 0,
           "non-atomic DRM fd must not query KMS resources");

   test_pdev_finish(&tp);
}

/* Atomic-capable DRM master fd enumerates valid connectors normally. */
static void
test_atomic_master_fd_enumerates_connectors(void)
{
   mock_reset();
   mock.is_master = true;
   mock.atomic_supported = true;
   mock.num_connectors = 2;
   mock.connectors[0] = (struct mock_connector){
      .id = 50,
      .connection = DRM_MODE_CONNECTED,
      .has_dpms = true,
      .has_crtc_id = true,
   };
   mock.connectors[1] = (struct mock_connector){
      .id = 51,
      .connection = DRM_MODE_DISCONNECTED,
      .has_dpms = true,
      .has_crtc_id = true,
   };

   struct test_pdev tp;
   test_pdev_init(&tp, 8);

   uint32_t plane_count = 0;
   VkResult res = wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &plane_count, NULL);
   require(res == VK_SUCCESS && plane_count == 2,
           "atomic KMS device must enumerate both connectors as display planes");

   uint32_t disp_count = 0;
   res = wsi_GetPhysicalDeviceDisplayPropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &disp_count, NULL);
   require(res == VK_SUCCESS && disp_count == 1,
           "atomic KMS device must enumerate the connected display");

   test_pdev_finish(&tp);
}

/* Non-ENOMEM drmModeGetResources failure returns empty list, ENOMEM returns OOM. */
static void
test_get_resources_error_mapping(void)
{
   mock_reset();
   mock.is_master = true;
   mock.atomic_supported = true;
   mock.get_resources_fails = true;
   mock.get_resources_errno = EOPNOTSUPP;

   struct test_pdev tp;
   test_pdev_init(&tp, 9);

   uint32_t count = 99;
   VkResult res = wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &count, NULL);
   require(res == VK_SUCCESS && count == 0,
           "EOPNOTSUPP from drmModeGetResources must return VK_SUCCESS with 0 planes");

   mock.get_resources_errno = ENOMEM;
   res = wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &count, NULL);
   require(res == VK_ERROR_OUT_OF_HOST_MEMORY && count == 0,
           "ENOMEM from drmModeGetResources must return VK_ERROR_OUT_OF_HOST_MEMORY");

   test_pdev_finish(&tp);
}

/* A connector lacking required properties is skipped without poisoning the
 * connector list or failing enumeration with OUT_OF_HOST_MEMORY.
 */
static void
test_skip_unusable_connector_without_leaking(void)
{
   mock_reset();
   mock.is_master = true;
   mock.atomic_supported = true;
   mock.num_connectors = 2;
   mock.connectors[0] = (struct mock_connector){
      .id = 60,
      .connection = DRM_MODE_CONNECTED,
      .has_dpms = true,
      .has_crtc_id = false,
   };
   mock.connectors[1] = (struct mock_connector){
      .id = 61,
      .connection = DRM_MODE_CONNECTED,
      .has_dpms = true,
      .has_crtc_id = true,
   };

   struct test_pdev tp;
   test_pdev_init(&tp, 10);

   uint32_t plane_count = 0;
   VkResult res = wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &plane_count, NULL);
   require(res == VK_SUCCESS && plane_count == 1,
           "unusable connector must be skipped without leaving a stale entry");

   test_pdev_finish(&tp);
}

/* drmModeGetConnector returning ENOENT skips the connector; ENOMEM returns OOM. */
static void
test_get_connector_error_mapping(void)
{
   mock_reset();
   mock.is_master = true;
   mock.atomic_supported = true;
   mock.num_connectors = 2;
   mock.connectors[0] = (struct mock_connector){
      .id = 62,
      .get_connector_fails = true,
      .get_connector_errno = ENOENT,
   };
   mock.connectors[1] = (struct mock_connector){
      .id = 63,
      .connection = DRM_MODE_CONNECTED,
      .has_dpms = true,
      .has_crtc_id = true,
   };

   struct test_pdev tp;
   test_pdev_init(&tp, 10);

   uint32_t plane_count = 0;
   VkResult res = wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &plane_count, NULL);
   require(res == VK_SUCCESS && plane_count == 1,
           "ENOENT on one connector must skip it and keep valid connectors");

   /* Recover the transiently missing connector: the previous partial scan
    * must remain retryable so the next enumeration discovers it.
    */
   mock.connectors[0] = (struct mock_connector){
      .id = 62,
      .connection = DRM_MODE_CONNECTED,
      .has_dpms = true,
      .has_crtc_id = true,
   };
   plane_count = 0;
   res = wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &plane_count, NULL);
   require(res == VK_SUCCESS && plane_count == 2,
           "partial scan after ENOENT must retry and discover recovered connector");

   test_pdev_finish(&tp);

   mock.connectors[0].get_connector_fails = true;
   mock.connectors[0].get_connector_errno = ENOMEM;
   test_pdev_init(&tp, 10);

   plane_count = 99;
   res = wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &plane_count, NULL);
   require(res == VK_ERROR_OUT_OF_HOST_MEMORY && plane_count == 0,
           "ENOMEM from drmModeGetConnector must return VK_ERROR_OUT_OF_HOST_MEMORY");

   test_pdev_finish(&tp);
}

/* Acquire/GetDrmDisplayEXT reject a non-atomic DRM fd cleanly. */
static void
test_drm_display_ext_rejects_non_atomic_fd(void)
{
   mock_reset();
   mock.is_master = false;
   mock.atomic_supported = false;
   mock.num_connectors = 1;
   mock.connectors[0] = (struct mock_connector){
      .id = 70,
      .connection = DRM_MODE_CONNECTED,
      .has_dpms = true,
      .has_crtc_id = true,
   };

   struct test_pdev tp;
   test_pdev_init(&tp, -1);

   VkDisplayKHR display = (VkDisplayKHR)1;
   VkResult res = wsi_GetDrmDisplayEXT(vk_physical_device_to_handle(&tp.vk),
                                       11, 70, &display);
   require(res == VK_ERROR_INITIALIZATION_FAILED && display == VK_NULL_HANDLE,
           "GetDrmDisplayEXT must return VK_ERROR_INITIALIZATION_FAILED on non-atomic DRM fd");

   mock.atomic_supported = true;
   res = wsi_GetDrmDisplayEXT(vk_physical_device_to_handle(&tp.vk),
                              11, 70, &display);
   require(res == VK_SUCCESS && display != VK_NULL_HANDLE,
           "GetDrmDisplayEXT must accept an atomic DRM fd");

   mock.is_master = true;
   mock.atomic_supported = false;
   res = wsi_AcquireDrmDisplayEXT(vk_physical_device_to_handle(&tp.vk),
                                  12, display);
   require(res == VK_ERROR_INITIALIZATION_FAILED,
           "AcquireDrmDisplayEXT must reject a non-atomic DRM fd");

   test_pdev_finish(&tp);
}

/* ENOMEM while fetching a required connector property propagates OOM and
 * leaves the scan retryable without publishing the failed connector.
 */
static void
test_property_lookup_enomem_propagates_oom(void)
{
   mock_reset();
   mock.is_master = true;
   mock.atomic_supported = true;
   mock.num_connectors = 1;
   mock.connectors[0] = (struct mock_connector){
      .id = 80,
      .connection = DRM_MODE_CONNECTED,
      .has_dpms = true,
      .has_crtc_id = true,
   };
   mock.get_property_fails = true;
   mock.get_property_fail_id = 2; /* CRTC_ID */
   mock.get_property_errno = ENOMEM;

   struct test_pdev tp;
   test_pdev_init(&tp, 13);

   uint32_t plane_count = 99;
   VkResult res = wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &plane_count, NULL);
   require(res == VK_ERROR_OUT_OF_HOST_MEMORY && plane_count == 0,
           "ENOMEM in drmModeGetProperty must propagate VK_ERROR_OUT_OF_HOST_MEMORY");

   mock.get_property_fails = false;
   plane_count = 0;
   res = wsi_GetPhysicalDeviceDisplayPlanePropertiesKHR(
      vk_physical_device_to_handle(&tp.vk), &plane_count, NULL);
   require(res == VK_SUCCESS && plane_count == 1,
           "subsequent scan after property ENOMEM must retry and succeed");

   test_pdev_finish(&tp);
}

int
main(void)
{
   test_non_atomic_master_fd_returns_empty_planes();
   test_atomic_master_fd_enumerates_connectors();
   test_get_resources_error_mapping();
   test_skip_unusable_connector_without_leaking();
   test_get_connector_error_mapping();
   test_drm_display_ext_rejects_non_atomic_fd();
   test_property_lookup_enomem_propagates_oom();
   return 0;
}
