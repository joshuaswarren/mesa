// SPDX-License-Identifier: MIT
/* aurora-dmabuf-image: GL compute writes a dma-buf it imported, through a
 * writable shader image.
 *
 * The dma-buf comes from udmabuf, so the GPU driver did not allocate it, as
 * with a camera or video decoder buffer. A compute shader stores a pattern
 * through a write-only rgba8 image of the import (after a loop whose result
 * it depends on, so the dispatch takes a while), then:
 *
 * - while the dispatch runs, the dma-buf must report a pending write
 *   (POLLIN not ready), so another process waits for the GPU;
 * - after glFinish, the pattern must be in the memfd behind the dma-buf.
 *
 * A driver that copies the import into memory of its own on the first
 * writable binding fails both.
 *
 * usage: aurora-dmabuf-image [loop count]
 * Exit status: 0 pass, 1 fail, 2 error, 77 skipped (no /dev/udmabuf).
 */
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/udmabuf.h>
#include <poll.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include "drm-uapi/drm_fourcc.h"

#define W    1024
#define H    1024
#define SIZE (W * H * 4)

#define die(...)                                                              \
   do {                                                                       \
      printf("FATAL " __VA_ARGS__);                                           \
      putchar('\n');                                                          \
      exit(2);                                                                \
   } while (0)

static const char *cs =
   "#version 310 es\n"
   "layout(local_size_x = 64) in;\n"
   "layout(rgba8, binding = 0) writeonly uniform highp image2D img;\n"
   "uniform uint loops;\n"
   "void main() {\n"
   "  uint x = gl_GlobalInvocationID.x, acc = x;\n"
   "  for (uint i = 0u; i < loops; i++)\n"
   "    acc = acc * 1664525u + 1013904223u;\n"
   "  for (uint y = 0u; y < 1024u; y++)\n"
   "    imageStore(img, ivec2(x, y), unpackUnorm4x8(acc ^ (y * 2654435761u)));\n"
   "}\n";

int
main(int argc, char **argv)
{
   unsigned loops = argc > 1 ? strtoul(argv[1], NULL, 0) : 1000000;

   int udmabuf = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
   if (udmabuf < 0) {
      printf("SKIP /dev/udmabuf: %s\n", strerror(errno));
      return 77;
   }
   int memfd = memfd_create("aurora-dmabuf-image", MFD_ALLOW_SEALING);
   if (memfd < 0 || ftruncate(memfd, SIZE) ||
       fcntl(memfd, F_ADD_SEALS, F_SEAL_SHRINK))
      die("memfd: %s", strerror(errno));
   uint32_t *cpu = mmap(NULL, SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, memfd, 0);
   if (cpu == MAP_FAILED)
      die("mmap: %s", strerror(errno));
   memset(cpu, 0, SIZE);
   struct udmabuf_create create = {
      .memfd = memfd, .flags = UDMABUF_FLAGS_CLOEXEC, .size = SIZE};
   int dmabuf = ioctl(udmabuf, UDMABUF_CREATE, &create);
   if (dmabuf < 0)
      die("UDMABUF_CREATE: %s", strerror(errno));

   EGLDisplay dpy = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                          EGL_DEFAULT_DISPLAY, NULL);
   if (!eglInitialize(dpy, NULL, NULL) || !eglBindAPI(EGL_OPENGL_ES_API))
      die("EGL init");
   EGLContext ctx = eglCreateContext(
      dpy, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT,
      (EGLint[]){EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1,
                 EGL_NONE});
   if (!ctx || !eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, ctx))
      die("EGL context");
   printf("renderer: %s\n", glGetString(GL_RENDERER));

   EGLImage image = eglCreateImage(
      dpy, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, NULL,
      (EGLAttrib[]){EGL_WIDTH, W, EGL_HEIGHT, H, EGL_LINUX_DRM_FOURCC_EXT,
                    DRM_FORMAT_ABGR8888, EGL_DMA_BUF_PLANE0_FD_EXT, dmabuf,
                    EGL_DMA_BUF_PLANE0_OFFSET_EXT, 0,
                    EGL_DMA_BUF_PLANE0_PITCH_EXT, W * 4,
                    EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,
                    DRM_FORMAT_MOD_LINEAR & 0xffffffff,
                    EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,
                    DRM_FORMAT_MOD_LINEAR >> 32, EGL_NONE});
   if (image == EGL_NO_IMAGE)
      die("eglCreateImage: 0x%x", eglGetError());
   PFNGLEGLIMAGETARGETTEXSTORAGEEXTPROC tex_storage =
      (void *)eglGetProcAddress("glEGLImageTargetTexStorageEXT");
   if (!tex_storage)
      die("no glEGLImageTargetTexStorageEXT");

   GLuint tex;
   glGenTextures(1, &tex);
   glBindTexture(GL_TEXTURE_2D, tex);
   tex_storage(GL_TEXTURE_2D, image, NULL);
   glBindImageTexture(0, tex, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);

   GLuint sh = glCreateShader(GL_COMPUTE_SHADER), prog = glCreateProgram();
   glShaderSource(sh, 1, &cs, NULL);
   glCompileShader(sh);
   GLint ok;
   glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
   if (!ok) {
      char log[2048];
      glGetShaderInfoLog(sh, sizeof(log), NULL, log);
      die("compile: %s", log);
   }
   glAttachShader(prog, sh);
   glLinkProgram(prog);
   glUseProgram(prog);
   glUniform1ui(glGetUniformLocation(prog, "loops"), loops);

   glDispatchCompute(W / 64, 1, 1);
   GLsync sync = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
   glFlush();

   struct pollfd pfd = {.fd = dmabuf, .events = POLLIN};
   bool write_visible = poll(&pfd, 1, 0) == 0;
   bool gpu_busy = glClientWaitSync(sync, 0, 0) == GL_TIMEOUT_EXPIRED;
   glClientWaitSync(sync, GL_SYNC_FLUSH_COMMANDS_BIT, UINT64_MAX);
   glFinish();
   if (glGetError() != GL_NO_ERROR)
      die("GL error");

   unsigned wrong = 0;
   for (uint32_t x = 0; x < W; x++) {
      uint32_t acc = x;
      for (unsigned i = 0; i < loops; i++)
         acc = acc * 1664525u + 1013904223u;
      for (uint32_t y = 0; y < H; y++) {
         uint32_t want = acc ^ (y * 2654435761u);
         if (cpu[y * W + x] != want && wrong++ < 4)
            printf("texel (%u, %u): 0x%08x, want 0x%08x\n", x, y,
                   cpu[y * W + x], want);
      }
   }

   int fails = 0;
   if (!gpu_busy) {
      printf("fence: not checked, the GPU finished first; raise the loop count\n");
   } else if (!write_visible) {
      printf("FAIL fence: the dma-buf reported no pending write during the dispatch\n");
      fails++;
   } else {
      printf("PASS fence: pending write visible on the dma-buf\n");
   }
   if (wrong) {
      printf("FAIL data: %u of %u texels did not reach the dma-buf\n", wrong,
             W * H);
      fails++;
   } else {
      printf("PASS data: every texel reached the dma-buf\n");
   }
   return fails ? 1 : 0;
}
