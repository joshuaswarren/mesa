/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: GPL-2.0-only
 */

/* EGL/GLES readback for the server-wait sequence. The submit shim test
 * also checks disjoint batches directly, without Mesa's implicit waits on
 * a shared screen or on the producer's BO.
 *
 * cc -std=c11 -Wall -Wextra -Werror test-agx-gl-server-wait.c \
 *    $(pkg-config --cflags --libs egl glesv2) -o agx-gl-server-wait
 * ./agx-gl-server-wait
 */

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define CHECK(x) do {                                                        \
   if (!(x)) {                                                               \
      fprintf(stderr, "%s:%u: %s (EGL %#x, GL %#x)\n",                         \
              __FILE__, __LINE__, #x, eglGetError(), glGetError());            \
      exit(EXIT_FAILURE);                                                    \
   }                                                                         \
} while (0)

static GLuint
compute_program(void)
{
   const char *source =
      "#version 310 es\n"
      "layout(local_size_x = 64) in;\n"
      "layout(binding = 0, r32ui) readonly uniform highp uimage2D input_image;\n"
      "layout(std430, binding = 0) buffer Output { uint value[]; };\n"
      "void main() {\n"
      "   value[gl_GlobalInvocationID.x] = imageLoad(input_image, ivec2(0)).r;\n"
      "}\n";
   GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
   glShaderSource(shader, 1, &source, NULL);
   glCompileShader(shader);
   GLint ok;
   glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
   if (!ok) {
      char log[1024];
      glGetShaderInfoLog(shader, sizeof(log), NULL, log);
      fprintf(stderr, "%s\n", log);
   }
   CHECK(ok);

   GLuint program = glCreateProgram();
   glAttachShader(program, shader);
   glLinkProgram(program);
   glDeleteShader(shader);
   glGetProgramiv(program, GL_LINK_STATUS, &ok);
   if (!ok) {
      char log[1024];
      glGetProgramInfoLog(program, sizeof(log), NULL, log);
      fprintf(stderr, "%s\n", log);
   }
   CHECK(ok);
   return program;
}

int
main(void)
{
   EGLDisplay display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,
                                              EGL_DEFAULT_DISPLAY, NULL);
   CHECK(display != EGL_NO_DISPLAY);
   CHECK(eglInitialize(display, NULL, NULL));
   CHECK(eglBindAPI(EGL_OPENGL_ES_API));
   const EGLint config_attrs[] = {
      EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
      EGL_NONE,
   };
   EGLConfig config;
   EGLint count;
   CHECK(eglChooseConfig(display, config_attrs, &config, 1, &count) && count);
   const EGLint surface_attrs[] = {EGL_WIDTH, 1, EGL_HEIGHT, 1, EGL_NONE};
   EGLSurface surface = eglCreatePbufferSurface(display, config, surface_attrs);
   CHECK(surface != EGL_NO_SURFACE);
   const EGLint context_attrs[] = {
      EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE,
   };
   EGLContext producer = eglCreateContext(display, config, EGL_NO_CONTEXT,
                                           context_attrs);
   CHECK(producer != EGL_NO_CONTEXT);
   EGLContext consumer = eglCreateContext(display, config, producer, context_attrs);
   CHECK(consumer != EGL_NO_CONTEXT);

   CHECK(eglMakeCurrent(display, surface, surface, producer));
   GLuint texture, framebuffer;
   glGenTextures(1, &texture);
   glBindTexture(GL_TEXTURE_2D, texture);
   glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32UI, 1, 1);
   glGenFramebuffers(1, &framebuffer);
   glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
   glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D,
                          texture, 0);
   CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
   const GLuint expected[] = {0x12345678, 0, 0, 0};
   glClearBufferuiv(GL_COLOR, 0, expected);
   GLsync fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
   CHECK(fence && glGetError() == GL_NO_ERROR);
   glFlush();

   CHECK(eglMakeCurrent(display, surface, surface, consumer));
   GLuint program = compute_program();
   const unsigned groups = 4096, invocations = 64 * groups;
   const GLsizeiptr size = invocations * sizeof(uint32_t);
   GLuint output;
   glGenBuffers(1, &output);
   glBindBuffer(GL_SHADER_STORAGE_BUFFER, output);
   glBufferData(GL_SHADER_STORAGE_BUFFER, size, NULL, GL_STREAM_READ);
   glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, output);
   glBindImageTexture(0, texture, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32UI);
   glUseProgram(program);
   CHECK(glGetError() == GL_NO_ERROR);

   glWaitSync(fence, 0, GL_TIMEOUT_IGNORED);
   /* Submit unrelated render work first, then read the guarded texture. */
   glClearColor(0.0f, 0.0f, 1.0f, 1.0f);
   glClear(GL_COLOR_BUFFER_BIT);
   glFlush();
   glDispatchCompute(groups, 1, 1);
   glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
   CHECK(glGetError() == GL_NO_ERROR);
   const uint32_t *data =
      glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, size, GL_MAP_READ_BIT);
   CHECK(data);
   for (unsigned i = 0; i < invocations; ++i)
      CHECK(data[i] == expected[0]);
   CHECK(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER));
   printf("PASS server wait readback on %s\n", glGetString(GL_RENDERER));
   glDeleteSync(fence);
   glDeleteBuffers(1, &output);
   glDeleteProgram(program);
   CHECK(eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT));
   CHECK(eglDestroyContext(display, consumer));
   CHECK(eglDestroyContext(display, producer));
   CHECK(eglDestroySurface(display, surface));
   CHECK(eglTerminate(display));
   return EXIT_SUCCESS;
}
