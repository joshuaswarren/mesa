/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_memory_budget.h"

#include <errno.h>
#include <inttypes.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* mountinfo escapes whitespace and backslashes with octal sequences. */
static bool
unescape(char *s)
{
   if (!s)
      return false;

   char *out = s;
   while (*s) {
      if (s[0] == '\\' && s[1] >= '0' && s[1] <= '7' &&
          s[2] >= '0' && s[2] <= '7' && s[3] >= '0' && s[3] <= '7') {
         const unsigned val = (unsigned)(s[1] - '0') * 64u +
                              (unsigned)(s[2] - '0') * 8u +
                              (unsigned)(s[3] - '0');
         if (val == 0 || val > 255u)
            return false;
         *out++ = (char)(unsigned char)val;
         s += 4;
      } else {
         *out++ = *s++;
      }
   }
   *out = 0;
   return true;
}

static bool
path_is_safe_absolute(const char *path)
{
   if (!path || path[0] != '/')
      return false;

   const size_t len = strlen(path);
   if (strstr(path, "/../") || !strcmp(path, "/..") ||
       (len >= 3 && !strcmp(path + len - 3, "/..")))
      return false;

   return true;
}

static bool
read_counter(const char *directory, const char *name, uint64_t *value)
{
   if (!directory || !name || !value)
      return false;

   char path[PATH_MAX];
   const int n = !strcmp(directory, "/")
                    ? snprintf(path, sizeof(path), "/%s", name)
                    : snprintf(path, sizeof(path), "%s/%s", directory, name);
   if (n < 0 || (size_t)n >= sizeof(path))
      return false;

   FILE *file = fopen(path, "re");
   if (!file)
      return false;

   char text[64];
   const size_t got = fread(text, 1, sizeof(text) - 1, file);
   const bool io_err = ferror(file) != 0;
   const bool overflow =
      got == sizeof(text) - 1 && fgetc(file) != EOF;
   fclose(file);
   if (io_err || overflow || got == 0 || memchr(text, '\0', got) != NULL)
      return false;
   text[got] = 0;

   if (text[0] < '0' || text[0] > '9')
      return false;

   errno = 0;
   char *end = NULL;
   unsigned long long result = strtoull(text, &end, 10);
   if (errno || end == text)
      return false;
   if (end != text + got && !(*end == '\n' && end + 1 == text + got))
      return false;
   *value = (uint64_t)result;
   return true;
}

static bool
available_in_hierarchy(const char *mount, const char *relative,
                       uint64_t *available)
{
   if (!mount || !relative || !available || mount[0] != '/')
      return false;

   size_t root_len = strlen(mount);
   while (root_len > 1 && mount[root_len - 1] == '/')
      root_len--;
   if (root_len >= PATH_MAX)
      return false;

   char path[PATH_MAX];
   const int n =
      (root_len == 1 && relative[0] == '/')
         ? snprintf(path, sizeof(path), "%s", relative)
         : snprintf(path, sizeof(path), "%.*s%s", (int)root_len, mount,
                    relative);
   if (n < 0 || (size_t)n >= sizeof(path))
      return false;

   size_t path_len = (size_t)n;
   while (path_len > root_len && path[path_len - 1] == '/')
      path[--path_len] = 0;

   bool limited = false;
   uint64_t remaining = UINT64_MAX;
   for (;;) {
      uint64_t max, current;
      /* An unlimited node, or the hierarchy root without memory.max, can
       * still have a limited descendant or ancestor. */
      if (read_counter(path, "memory.max", &max) &&
          read_counter(path, "memory.current", &current)) {
         uint64_t free_bytes = current < max ? max - current : 0;
         if (free_bytes < remaining)
            remaining = free_bytes;
         limited = true;
      }

      if (path_len <= root_len)
         break;
      char *slash = strrchr(path, '/');
      if (!slash || (size_t)(slash - path) < root_len) {
         path[root_len] = 0;
         path_len = root_len;
      } else {
         *slash = 0;
         path_len = (size_t)(slash - path);
      }
   }

   if (limited)
      *available = remaining;
   return limited;
}

bool
hk_get_cgroup_memory_available(const char *proc_cgroup,
                               const char *proc_mountinfo,
                               uint64_t *available)
{
   if (!proc_cgroup || !proc_mountinfo || !available)
      return false;

   FILE *file = fopen(proc_cgroup, "re");
   if (!file)
      return false;

   char group[PATH_MAX] = {0};
   char *line = NULL;
   size_t capacity = 0;
   ssize_t nread;
   while ((nread = getline(&line, &capacity, file)) >= 0) {
      if (memchr(line, '\0', (size_t)nread) != NULL)
         continue;
      if (!strncmp(line, "0::/", 4)) {
         size_t length = strcspn(line + 3, "\n");
         if (length < sizeof(group)) {
            memcpy(group, line + 3, length);
            group[length] = 0;
         }
         break;
      }
   }
   fclose(file);

   /* A cgroup namespace outside the mounted hierarchy may expose ../ paths.
    * Do not follow those out of the cgroup mount. */
   if (!path_is_safe_absolute(group)) {
      free(line);
      return false;
   }

   file = fopen(proc_mountinfo, "re");
   if (!file) {
      free(line);
      return false;
   }

   bool limited = false;
   uint64_t remaining = UINT64_MAX;
   while ((nread = getline(&line, &capacity, file)) >= 0) {
      if (memchr(line, '\0', (size_t)nread) != NULL)
         continue;

      char *save = NULL;
      char *root = NULL, *mount = NULL, *fstype = NULL;
      unsigned field = 0;
      bool saw_sep = false;
      for (char *token = strtok_r(line, " \n", &save); token;
           token = strtok_r(NULL, " \n", &save)) {
         ++field;
         if (field == 4) {
            root = token;
         } else if (field == 5) {
            mount = token;
         } else if (field >= 7) {
            if (!saw_sep) {
               if (!strcmp(token, "-"))
                  saw_sep = true;
            } else {
               fstype = token;
               break;
            }
         }
      }
      if (!root || !mount || !fstype || strcmp(fstype, "cgroup2") != 0)
         continue;
      if (!unescape(root) || !unescape(mount) ||
          !path_is_safe_absolute(root) || !path_is_safe_absolute(mount))
         continue;

      size_t root_len = strlen(root);
      while (root_len > 1 && root[root_len - 1] == '/')
         root[--root_len] = 0;

      const char *relative;
      if (!strcmp(root, "/")) {
         relative = group;
      } else if (!strncmp(group, root, root_len) &&
                 (group[root_len] == '/' || group[root_len] == 0)) {
         relative = group + root_len;
      } else {
         continue;
      }

      uint64_t free_bytes;
      if (available_in_hierarchy(mount, relative, &free_bytes)) {
         if (free_bytes < remaining)
            remaining = free_bytes;
         limited = true;
      }
   }
   free(line);
   fclose(file);
   if (limited)
      *available = remaining;
   return limited;
}
