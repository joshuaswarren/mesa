/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */

/* Verify that Gallium Asahi reports the actual GPU generation, variant, and
 * revision in its browser-safe GL renderer string (asahi_hide_apple_renderer)
 * instead of a hardcoded "AGX G13/G14", while omitting "Apple" and leaving
 * non-browser renderer strings unchanged. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "pipe/p_screen.h"
#include "util/driconf.h"
#include "util/macros.h"
#include "util/xmlconfig.h"
#include "agx_public.h"
#include "agx_state.h"

#define CHECK(expr)                                                            \
   do {                                                                        \
      if (!(expr)) {                                                           \
         fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #expr);            \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static void
check_renderer_for_exec(const char *exec_name, bool expect_browser)
{
   int fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
   CHECK(fd >= 0);

   driInjectExecName(exec_name);

   static const driOptionDescription options[] = {
      DRI_CONF_SECTION_DEBUG
         DRI_CONF_FORCE_GL_RENDERER()
      DRI_CONF_SECTION_END
#include "driinfo_asahi.h"
   };
   driOptionCache info, cache;
   driParseOptionInfo(&info, options, ARRAY_SIZE(options));
   struct pipe_screen_config config = {.options = &cache, .options_info = &info};

   struct pipe_screen *screen = agx_screen_create(fd, NULL, &config);
   CHECK(screen != NULL);

   struct agx_device *dev = agx_device(screen);
   const char *name = screen->get_name(screen);
   CHECK(name != NULL);

   char expected_gpu[32];
   snprintf(expected_gpu, sizeof(expected_gpu), "G%u%c %02X",
            dev->params.gpu_generation, dev->params.gpu_variant,
            dev->params.gpu_revision + 0xA0);

   if (expect_browser) {
      char expected_browser[64];
      snprintf(expected_browser, sizeof(expected_browser), "AGX %s",
               expected_gpu);
      CHECK(strstr(name, "Apple") == NULL);
      CHECK(strcmp(name, "AGX G13/G14") != 0);
      CHECK(strcmp(name, expected_browser) == 0);
      CHECK(driQueryOptionb(&cache, "asahi_hide_apple_renderer"));
      CHECK(driQueryOptionb(&cache, "asahi_no_fp16"));
      const char *forced = driQueryOptionstr(&cache, "force_gl_renderer");
      CHECK(!forced || forced[0] == '\0');
   } else {
      CHECK(strstr(name, "Apple") != NULL);
      CHECK(strstr(name, expected_gpu) != NULL);
      CHECK(strcmp(name, dev->name) == 0);
      CHECK(!driQueryOptionb(&cache, "asahi_hide_apple_renderer"));
   }

   screen->destroy(screen);
   driDestroyOptionCache(&cache);
   driDestroyOptionInfo(&info);
}

int
main(void)
{
   check_renderer_for_exec("glxgears", false);
   check_renderer_for_exec("chrome", true);
   check_renderer_for_exec("chromium-browser", true);
   check_renderer_for_exec("firefox", true);

   return 0;
}
