/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#include "hk_host_alias.h"

#include <errno.h>
#include <limits.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/fs.h>
#include <sys/ioctl.h>
#endif

static bool
parse_hex64(const char **p, const char *end, uint64_t *out)
{
   const char *s = *p;
   uint64_t v = 0;
   unsigned digits = 0;
   for (; s < end; ++s, ++digits) {
      unsigned d;
      if (*s >= '0' && *s <= '9')
         d = *s - '0';
      else if (*s >= 'a' && *s <= 'f')
         d = *s - 'a' + 10;
      else if (*s >= 'A' && *s <= 'F')
         d = *s - 'A' + 10;
      else
         break;
      if (v > (UINT64_MAX >> 4))
         return false;
      v = (v << 4) | d;
   }
   if (!digits)
      return false;
   *p = s;
   *out = v;
   return true;
}

/* Addresses fit the process's pointer width; the file offset does not
 * (a 32-bit process maps DRM buffers at offsets above 4 GiB). */
static bool
parse_hex(const char **p, const char *end, uintptr_t *out)
{
   uint64_t v;
   if (!parse_hex64(p, end, &v) || v > UINTPTR_MAX)
      return false;
   *out = (uintptr_t)v;
   return true;
}

static bool
parse_dec(const char **p, const char *end, uint64_t *out)
{
   const char *s = *p;
   uint64_t v = 0;
   for (; s < end && *s >= '0' && *s <= '9'; ++s) {
      const uint64_t digit = (uint64_t)(*s - '0');
      if (v > (UINT64_MAX - digit) / 10)
         return false;
      v = v * 10 + digit;
   }
   if (s == *p)
      return false;
   *p = s;
   *out = v;
   return true;
}

static bool
expect(const char **p, const char *end, char c)
{
   if (*p == end || **p != c)
      return false;
   ++*p;
   return true;
}

static bool
starts_with(const char *s, size_t len, const char *prefix)
{
   const size_t n = strlen(prefix);
   return len >= n && !memcmp(s, prefix, n);
}

static enum hk_host_map_class
hk_host_maps_classify_vma(bool shared, uint64_t major, uint64_t minor,
                          uint64_t inode, const char *path, size_t path_len)
{
   if (shared)
      return HK_HOST_MAP_OTHER;

   if (path_len == 0 || (path_len == 6 && !memcmp(path, "[heap]", 6)) ||
       starts_with(path, path_len, "[anon:")) {
      /* An anonymous mapping has no inode; anything else here is not. */
      return inode == 0 && major == 0 && minor == 0
                ? HK_HOST_MAP_PRIVATE_ANON
                : HK_HOST_MAP_OTHER;
   }

   if (path[0] == '/' && !starts_with(path, path_len, "/dev/") &&
       !starts_with(path, path_len, "/dmabuf"))
      return HK_HOST_MAP_PRIVATE;

   return HK_HOST_MAP_OTHER;
}

/* start-end perms offset major:minor inode [pathname], the pathname padded
 * with spaces and possibly holding spaces itself. */
bool
hk_host_maps_parse_line(const char *line, size_t len, uintptr_t *start,
                        uintptr_t *end, enum hk_host_map_class *cls)
{
   if (!line || !start || !end || !cls)
      return false;

   const char *p = line, *e = line + len;
   uintptr_t lo, hi, major, minor;
   uint64_t offset, inode;
   if (!parse_hex(&p, e, &lo) || !expect(&p, e, '-') ||
       !parse_hex(&p, e, &hi) || !expect(&p, e, ' ') || e - p < 5 ||
       p[4] != ' ' || hi <= lo)
      return false;

   const char *perms = p;
   if ((perms[0] != 'r' && perms[0] != '-') ||
       (perms[1] != 'w' && perms[1] != '-') ||
       (perms[2] != 'x' && perms[2] != '-'))
      return false;

   p += 5;
   if (!parse_hex64(&p, e, &offset) || !expect(&p, e, ' ') ||
       !parse_hex(&p, e, &major) || !expect(&p, e, ':') ||
       !parse_hex(&p, e, &minor) || !expect(&p, e, ' ') ||
       !parse_dec(&p, e, &inode))
      return false;
   if (p != e && *p != ' ')
      return false;
   while (p != e && *p == ' ')
      ++p;
   const char *path = p;
   const size_t path_len = e - p;

   if (perms[3] != 's' && perms[3] != 'p')
      return false;

   *start = lo;
   *end = hi;
   *cls = hk_host_maps_classify_vma(perms[3] == 's', major, minor, inode, path,
                                    path_len);
   return true;
}

void
hk_host_maps_cover_init(struct hk_host_maps_cover *c, uintptr_t start,
                        uintptr_t end)
{
   if (!c)
      return;

   c->next = start;
   c->end = end;
   c->done = start >= end;
   c->cls = c->done ? HK_HOST_MAP_OTHER : HK_HOST_MAP_PRIVATE_ANON;
}

bool
hk_host_maps_cover_line(struct hk_host_maps_cover *c, const char *line,
                        size_t len)
{
   if (!c)
      return true;
   if (c->done)
      return true;
   if (c->next >= c->end) {
      c->cls = HK_HOST_MAP_OTHER;
      c->done = true;
      return true;
   }

   uintptr_t lo, hi;
   enum hk_host_map_class cls;
   if (!hk_host_maps_parse_line(line, len, &lo, &hi, &cls)) {
      c->cls = HK_HOST_MAP_OTHER;
      c->done = true;
      return true;
   }

   if (hi <= c->next)
      return false;

   if (lo > c->next) {
      /* Nothing maps [next, lo). */
      c->cls = HK_HOST_MAP_OTHER;
      c->done = true;
      return true;
   }

   if (cls > c->cls)
      c->cls = cls;
   c->next = hi;
   c->done = c->cls == HK_HOST_MAP_OTHER || c->next >= c->end;
   return c->done;
}

enum hk_host_map_class
hk_host_maps_cover_result(const struct hk_host_maps_cover *c)
{
   if (!c)
      return HK_HOST_MAP_OTHER;
   return c->done ? c->cls : HK_HOST_MAP_OTHER;
}

enum hk_host_map_class
hk_host_maps_classify_text(const char *text, size_t len, uintptr_t start,
                           uintptr_t end)
{
   if (!text)
      return HK_HOST_MAP_OTHER;

   struct hk_host_maps_cover c;
   hk_host_maps_cover_init(&c, start, end);
   const char *p = text, *e = text + len;
   while (!c.done && p != e) {
      const char *nl = memchr(p, '\n', e - p);
      const char *line_end = nl ? nl : e;
      hk_host_maps_cover_line(&c, p, line_end - p);
      p = nl ? nl + 1 : e;
   }
   return hk_host_maps_cover_result(&c);
}

bool
hk_host_maps_classify_fd_procmap(int fd, uintptr_t start, uintptr_t end,
                                 enum hk_host_map_class *out)
{
#ifdef PROCMAP_QUERY
   if (fd < 0 || !out || start >= end)
      return false;

   /* PATH_MAX plus room for a " (deleted)" suffix and NUL terminator. */
   char name[4160];
   uintptr_t cur = start;
   enum hk_host_map_class cls = HK_HOST_MAP_PRIVATE_ANON;
   bool queried = false;

   while (cur < end && cls != HK_HOST_MAP_OTHER) {
      struct procmap_query q = {
         .size = sizeof(q),
         .query_flags = 0,
         .query_addr = (uint64_t)cur,
         .vma_name_size = sizeof(name),
         .vma_name_addr = (uint64_t)(uintptr_t)name,
      };
      int ret;
      do {
         ret = ioctl(fd, PROCMAP_QUERY, &q);
      } while (ret < 0 && errno == EINTR);

      if (ret < 0) {
         if (!queried && (errno == ENOTTY || errno == EINVAL ||
                          errno == EOPNOTSUPP || errno == ENOSYS))
            return false;
         *out = HK_HOST_MAP_OTHER;
         return true;
      }
      queried = true;

      if (q.vma_start > (uint64_t)cur || q.vma_end <= (uint64_t)cur ||
          q.vma_name_size > sizeof(name)) {
         *out = HK_HOST_MAP_OTHER;
         return true;
      }

      size_t name_len = q.vma_name_size;
      if (name_len > 0 && name[name_len - 1] == '\0')
         name_len--;

      const enum hk_host_map_class vma_cls = hk_host_maps_classify_vma(
         (q.vma_flags & PROCMAP_QUERY_VMA_SHARED) != 0, q.dev_major,
         q.dev_minor, q.inode, name, name_len);
      if (vma_cls > cls)
         cls = vma_cls;

      if (q.vma_end >= (uint64_t)end)
         break;
      cur = (uintptr_t)q.vma_end;
   }

   *out = cls;
   return true;
#else
   (void)fd;
   (void)start;
   (void)end;
   (void)out;
   return false;
#endif
}

enum hk_host_map_class
hk_host_maps_classify_fd_text(int fd, uintptr_t start, uintptr_t end)
{
   if (fd < 0 || start >= end)
      return HK_HOST_MAP_OTHER;

   struct hk_host_maps_cover c;
   hk_host_maps_cover_init(&c, start, end);

   /* A line holds at most a PATH_MAX pathname after its fixed fields. */
   char buf[8192];
   size_t have = 0;
   while (!c.done) {
      const ssize_t n = read(fd, buf + have, sizeof(buf) - have);
      if (n < 0 && errno == EINTR)
         continue;
      if (n < 0)
         return HK_HOST_MAP_OTHER;
      if (n == 0) {
         if (have)
            hk_host_maps_cover_line(&c, buf, have);
         break;
      }
      have += (size_t)n;

      char *p = buf, *e = buf + have, *nl;
      while (!c.done && (nl = memchr(p, '\n', e - p))) {
         hk_host_maps_cover_line(&c, p, nl - p);
         p = nl + 1;
      }
      have = e - p;
      if (have == sizeof(buf))
         return HK_HOST_MAP_OTHER;
      memmove(buf, p, have);
   }
   return hk_host_maps_cover_result(&c);
}

enum hk_host_map_class
hk_host_maps_classify_fd(int fd, uintptr_t start, uintptr_t end)
{
   if (fd < 0 || start >= end)
      return HK_HOST_MAP_OTHER;

   enum hk_host_map_class cls;
   if (hk_host_maps_classify_fd_procmap(fd, start, end, &cls))
      return cls;

   return hk_host_maps_classify_fd_text(fd, start, end);
}

static bool
hk_host_vma_is_memfd(uint64_t major, uint64_t minor, uint64_t inode,
                     const char *path, size_t path_len)
{
   return major == 0 && minor <= UINT32_MAX && inode != 0 &&
          starts_with(path, path_len, "/memfd:");
}

static int
hk_host_extent_cmp(const void *va, const void *vb)
{
   const struct hk_host_extent *a = va;
   const struct hk_host_extent *b = vb;
   if (a->dev_major != b->dev_major)
      return a->dev_major < b->dev_major ? -1 : 1;
   if (a->dev_minor != b->dev_minor)
      return a->dev_minor < b->dev_minor ? -1 : 1;
   if (a->inode != b->inode)
      return a->inode < b->inode ? -1 : 1;
   if (a->file_start != b->file_start)
      return a->file_start < b->file_start ? -1 : 1;
   if (a->file_end != b->file_end)
      return a->file_end < b->file_end ? -1 : 1;
   return 0;
}

static bool
hk_host_extent_same_obj(const struct hk_host_extent *a,
                        const struct hk_host_extent *b)
{
   return a->dev_major == b->dev_major && a->dev_minor == b->dev_minor &&
          a->inode == b->inode;
}

static bool
hk_host_extents_finalize(struct hk_host_extent *extents, uint32_t *count)
{
   uint32_t n = *count;
   if (n <= 1)
      return true;

   qsort(extents, n, sizeof(*extents), hk_host_extent_cmp);

   uint32_t out = 0;
   for (uint32_t i = 1; i < n; ++i) {
      if (hk_host_extent_same_obj(&extents[out], &extents[i])) {
         if (extents[i].file_start < extents[out].file_end)
            return false; /* Self-aliasing within a single import. */
         if (extents[i].file_start == extents[out].file_end) {
            extents[out].file_end = extents[i].file_end;
            continue;
         }
      }
      extents[++out] = extents[i];
   }
   *count = out + 1;
   return true;
}

static bool
hk_host_extents_overlap(const struct hk_host_extent *a, uint32_t na,
                        const struct hk_host_extent *b, uint32_t nb)
{
   uint32_t i = 0, j = 0;
   while (i < na && j < nb) {
      const struct hk_host_extent *ea = &a[i];
      const struct hk_host_extent *eb = &b[j];
      if (ea->dev_major != eb->dev_major) {
         if (ea->dev_major < eb->dev_major)
            ++i;
         else
            ++j;
      } else if (ea->dev_minor != eb->dev_minor) {
         if (ea->dev_minor < eb->dev_minor)
            ++i;
         else
            ++j;
      } else if (ea->inode != eb->inode) {
         if (ea->inode < eb->inode)
            ++i;
         else
            ++j;
      } else if (ea->file_end <= eb->file_start) {
         ++i;
      } else if (eb->file_end <= ea->file_start) {
         ++j;
      } else {
         return true;
      }
   }
   return false;
}

void
hk_host_map_info_fini(struct hk_host_map_info *info)
{
   if (!info)
      return;
   free(info->extents);
   info->extents = NULL;
   info->extent_count = 0;
   info->memfd_tracked = false;
}

bool
hk_host_map_extents_equal(const struct hk_host_map_info *a,
                          const struct hk_host_map_info *b)
{
   if (!a || !b || !a->memfd_tracked || !b->memfd_tracked)
      return false;
   if (a->extent_count != b->extent_count)
      return false;
   if (a->extent_count == 0)
      return true;
   if (!a->extents || !b->extents)
      return false;
   return memcmp(a->extents, b->extents,
                 (size_t)a->extent_count * sizeof(*a->extents)) == 0;
}

struct hk_host_inspect_acc {
   uintptr_t start, end, next;
   enum hk_host_map_class cls;
   bool memfd_ok;
   bool done;
   struct hk_host_extent *extents;
   uint32_t count;
   uint32_t capacity;
};

static void
hk_host_inspect_acc_init(struct hk_host_inspect_acc *a, uintptr_t start,
                         uintptr_t end)
{
   memset(a, 0, sizeof(*a));
   a->start = start;
   a->end = end;
   a->next = start;
   a->done = start >= end;
   a->cls = a->done ? HK_HOST_MAP_OTHER : HK_HOST_MAP_PRIVATE_ANON;
   a->memfd_ok = !a->done;
}

static void
hk_host_inspect_acc_fail_memfd(struct hk_host_inspect_acc *a)
{
   a->memfd_ok = false;
   free(a->extents);
   a->extents = NULL;
   a->count = a->capacity = 0;
}

static void
hk_host_inspect_acc_push_extent(struct hk_host_inspect_acc *a, uint32_t major,
                                uint32_t minor, uint64_t inode,
                                uint64_t fstart, uint64_t fend)
{
   if (!a->memfd_ok)
      return;
   if (fstart >= fend) {
      hk_host_inspect_acc_fail_memfd(a);
      return;
   }
   /* Fast-path coalescing for ascending adjacent VMAs of the same memfd. */
   if (a->count > 0) {
      struct hk_host_extent *prev = &a->extents[a->count - 1];
      if (prev->dev_major == major && prev->dev_minor == minor &&
          prev->inode == inode && prev->file_end == fstart) {
         prev->file_end = fend;
         return;
      }
   }
   if (a->count >= HK_HOST_MAX_EXTENTS) {
      hk_host_inspect_acc_fail_memfd(a);
      return;
   }
   if (a->count == a->capacity) {
      uint32_t cap = a->capacity ? a->capacity * 2u : 16u;
      if (cap > HK_HOST_MAX_EXTENTS)
         cap = HK_HOST_MAX_EXTENTS;
      struct hk_host_extent *n =
         realloc(a->extents, (size_t)cap * sizeof(*n));
      if (!n) {
         hk_host_inspect_acc_fail_memfd(a);
         return;
      }
      a->extents = n;
      a->capacity = cap;
   }
   a->extents[a->count++] = (struct hk_host_extent){
      .dev_major = major,
      .dev_minor = minor,
      .inode = inode,
      .file_start = fstart,
      .file_end = fend,
   };
}

static bool
hk_host_inspect_acc_feed_vma(struct hk_host_inspect_acc *a, uintptr_t lo,
                             uintptr_t hi, bool shared, uint64_t offset,
                             uint64_t major, uint64_t minor, uint64_t inode,
                             const char *path, size_t path_len)
{
   if (a->done)
      return true;
   if (hi <= a->next)
      return false;
   if (lo > a->next) {
      a->cls = HK_HOST_MAP_OTHER;
      hk_host_inspect_acc_fail_memfd(a);
      a->done = true;
      return true;
   }

   const enum hk_host_map_class vma_cls =
      hk_host_maps_classify_vma(shared, major, minor, inode, path, path_len);
   if (vma_cls > a->cls)
      a->cls = vma_cls;

   if (a->memfd_ok) {
      if (vma_cls == HK_HOST_MAP_PRIVATE_ANON) {
         /* Covered by CPU VA overlap; no backing-file extent needed. */
      } else if (hk_host_vma_is_memfd(major, minor, inode, path, path_len)) {
         const uintptr_t v_lo = lo > a->start ? lo : a->start;
         const uintptr_t v_hi = hi < a->end ? hi : a->end;
         uint64_t fstart, fend;
         if (v_hi <= v_lo ||
             __builtin_add_overflow(offset, (uint64_t)(v_lo - lo), &fstart) ||
             __builtin_add_overflow(fstart, (uint64_t)(v_hi - v_lo), &fend)) {
            hk_host_inspect_acc_fail_memfd(a);
         } else {
            hk_host_inspect_acc_push_extent(a, (uint32_t)major, (uint32_t)minor,
                                            inode, fstart, fend);
         }
      } else {
         hk_host_inspect_acc_fail_memfd(a);
      }
   }

   a->next = hi;
   a->done = a->next >= a->end || (!a->memfd_ok && a->cls == HK_HOST_MAP_OTHER);
   return a->done;
}

static void
hk_host_inspect_acc_finish(struct hk_host_inspect_acc *a,
                           struct hk_host_map_info *out)
{
   memset(out, 0, sizeof(*out));
   if (!a->done || a->next < a->end) {
      out->cls = HK_HOST_MAP_OTHER;
      hk_host_inspect_acc_fail_memfd(a);
      return;
   }
   out->cls = a->cls;
   if (a->memfd_ok && hk_host_extents_finalize(a->extents, &a->count)) {
      out->memfd_tracked = true;
      out->extents = a->extents;
      out->extent_count = a->count;
      a->extents = NULL;
      a->count = a->capacity = 0;
   } else {
      hk_host_inspect_acc_fail_memfd(a);
   }
}

static bool
hk_host_maps_parse_line_raw(const char *line, size_t len, uintptr_t *start,
                            uintptr_t *end, bool *shared, uint64_t *offset,
                            uint64_t *major, uint64_t *minor, uint64_t *inode,
                            const char **path, size_t *path_len)
{
   if (!line)
      return false;

   const char *p = line, *e = line + len;
   uintptr_t lo, hi, maj, min;
   uint64_t off, ino;
   if (!parse_hex(&p, e, &lo) || !expect(&p, e, '-') ||
       !parse_hex(&p, e, &hi) || !expect(&p, e, ' ') || e - p < 5 ||
       p[4] != ' ' || hi <= lo)
      return false;

   const char *perms = p;
   if ((perms[0] != 'r' && perms[0] != '-') ||
       (perms[1] != 'w' && perms[1] != '-') ||
       (perms[2] != 'x' && perms[2] != '-') ||
       (perms[3] != 's' && perms[3] != 'p'))
      return false;

   p += 5;
   if (!parse_hex64(&p, e, &off) || !expect(&p, e, ' ') ||
       !parse_hex(&p, e, &maj) || !expect(&p, e, ':') ||
       !parse_hex(&p, e, &min) || !expect(&p, e, ' ') ||
       !parse_dec(&p, e, &ino))
      return false;
   if (p != e && *p != ' ')
      return false;
   while (p != e && *p == ' ')
      ++p;

   *start = lo;
   *end = hi;
   *shared = perms[3] == 's';
   *offset = off;
   *major = maj;
   *minor = min;
   *inode = ino;
   *path = p;
   *path_len = (size_t)(e - p);
   return true;
}

static bool
hk_host_inspect_acc_feed_line(struct hk_host_inspect_acc *a, const char *line,
                              size_t len)
{
   if (a->done)
      return true;
   uintptr_t lo, hi;
   bool shared;
   uint64_t offset, major, minor, inode;
   const char *path;
   size_t path_len;
   if (!hk_host_maps_parse_line_raw(line, len, &lo, &hi, &shared, &offset,
                                    &major, &minor, &inode, &path, &path_len)) {
      a->cls = HK_HOST_MAP_OTHER;
      hk_host_inspect_acc_fail_memfd(a);
      a->done = true;
      return true;
   }
   return hk_host_inspect_acc_feed_vma(a, lo, hi, shared, offset, major, minor,
                                       inode, path, path_len);
}

void
hk_host_maps_inspect_text(const char *text, size_t len, uintptr_t start,
                          uintptr_t end, struct hk_host_map_info *out)
{
   if (!out)
      return;
   memset(out, 0, sizeof(*out));
   out->cls = HK_HOST_MAP_OTHER;
   if (!text || start >= end)
      return;

   struct hk_host_inspect_acc a;
   hk_host_inspect_acc_init(&a, start, end);
   const char *p = text, *e = text + len;
   while (!a.done && p != e) {
      const char *nl = memchr(p, '\n', e - p);
      const char *line_end = nl ? nl : e;
      hk_host_inspect_acc_feed_line(&a, p, (size_t)(line_end - p));
      p = nl ? nl + 1 : e;
   }
   hk_host_inspect_acc_finish(&a, out);
}

bool
hk_host_maps_inspect_fd_procmap(int fd, uintptr_t start, uintptr_t end,
                                struct hk_host_map_info *out)
{
#ifdef PROCMAP_QUERY
   if (fd < 0 || !out || start >= end)
      return false;

   char name[4160];
   struct hk_host_inspect_acc a;
   hk_host_inspect_acc_init(&a, start, end);
   bool queried = false;

   while (!a.done) {
      struct procmap_query q = {
         .size = sizeof(q),
         .query_flags = 0,
         .query_addr = (uint64_t)a.next,
         .vma_name_size = sizeof(name),
         .vma_name_addr = (uint64_t)(uintptr_t)name,
      };
      int ret;
      do {
         ret = ioctl(fd, PROCMAP_QUERY, &q);
      } while (ret < 0 && errno == EINTR);

      if (ret < 0) {
         if (!queried && (errno == ENOTTY || errno == EINVAL ||
                          errno == EOPNOTSUPP || errno == ENOSYS)) {
            hk_host_inspect_acc_fail_memfd(&a);
            return false;
         }
         a.cls = HK_HOST_MAP_OTHER;
         hk_host_inspect_acc_fail_memfd(&a);
         a.done = true;
         break;
      }
      queried = true;

      if (q.vma_start > (uint64_t)a.next || q.vma_end <= (uint64_t)a.next ||
          q.vma_name_size > sizeof(name)) {
         a.cls = HK_HOST_MAP_OTHER;
         hk_host_inspect_acc_fail_memfd(&a);
         a.done = true;
         break;
      }

      size_t name_len = q.vma_name_size;
      if (name_len > 0 && name[name_len - 1] == '\0')
         name_len--;

      hk_host_inspect_acc_feed_vma(
         &a, (uintptr_t)q.vma_start, (uintptr_t)q.vma_end,
         (q.vma_flags & PROCMAP_QUERY_VMA_SHARED) != 0, q.vma_offset,
         q.dev_major, q.dev_minor, q.inode, name, name_len);
   }

   hk_host_inspect_acc_finish(&a, out);
   return true;
#else
   (void)fd;
   (void)start;
   (void)end;
   (void)out;
   return false;
#endif
}

void
hk_host_maps_inspect_fd_text(int fd, uintptr_t start, uintptr_t end,
                             struct hk_host_map_info *out)
{
   if (!out)
      return;
   memset(out, 0, sizeof(*out));
   out->cls = HK_HOST_MAP_OTHER;
   if (fd < 0 || start >= end)
      return;

   struct hk_host_inspect_acc a;
   hk_host_inspect_acc_init(&a, start, end);

   char buf[8192];
   size_t have = 0;
   while (!a.done) {
      const ssize_t n = read(fd, buf + have, sizeof(buf) - have);
      if (n < 0 && errno == EINTR)
         continue;
      if (n < 0) {
         hk_host_inspect_acc_fail_memfd(&a);
         return;
      }
      if (n == 0) {
         if (have)
            hk_host_inspect_acc_feed_line(&a, buf, have);
         break;
      }
      have += (size_t)n;

      char *p = buf, *e = buf + have, *nl;
      while (!a.done && (nl = memchr(p, '\n', e - p))) {
         hk_host_inspect_acc_feed_line(&a, p, (size_t)(nl - p));
         p = nl + 1;
      }
      have = (size_t)(e - p);
      if (have == sizeof(buf)) {
         hk_host_inspect_acc_fail_memfd(&a);
         return;
      }
      memmove(buf, p, have);
   }
   hk_host_inspect_acc_finish(&a, out);
}

void
hk_host_maps_inspect_fd(int fd, uintptr_t start, uintptr_t end,
                        struct hk_host_map_info *out)
{
   if (!out)
      return;
   memset(out, 0, sizeof(*out));
   out->cls = HK_HOST_MAP_OTHER;
   if (fd < 0 || start >= end)
      return;

   if (hk_host_maps_inspect_fd_procmap(fd, start, end, out))
      return;

   hk_host_maps_inspect_fd_text(fd, start, end, out);
}

static bool
hk_host_imports_overlap(const struct hk_host_import *a,
                        const struct hk_host_import *b)
{
   if (!a->gpu_writes && !b->gpu_writes)
      return false;
   if (a->start < b->end && b->start < a->end)
      return true;
   if (a->extent_count && b->extent_count)
      return hk_host_extents_overlap(a->extents, a->extent_count, b->extents,
                                     b->extent_count);
   return false;
}

static bool
hk_host_imports_state_valid(const struct hk_host_imports *set)
{
   return set && set->count <= set->capacity &&
          (set->capacity == 0 || set->items != NULL);
}

int
hk_host_imports_add(struct hk_host_imports *set,
                    const struct hk_host_import *import)
{
   if (!hk_host_imports_state_valid(set) || !import)
      return -1;

   /* Copy before any realloc so an aliased pointer into set->items is safe. */
   struct hk_host_import added = *import;
   added.overlaps = 0;
   added.extents = NULL;

   if (!added.owner || added.start >= added.end ||
       set->count >= (unsigned)INT_MAX)
      return -1;

   if (added.extent_count > 0) {
      if (!import->extents || added.extent_count > HK_HOST_MAX_EXTENTS)
         return -1;
      for (uint32_t i = 0; i < added.extent_count; ++i) {
         if (import->extents[i].file_start >= import->extents[i].file_end)
            return -1;
      }
      size_t ext_bytes = (size_t)added.extent_count * sizeof(*added.extents);
      added.extents = malloc(ext_bytes);
      if (!added.extents)
         return -1;
      memcpy(added.extents, import->extents, ext_bytes);
      if (!hk_host_extents_finalize(added.extents, &added.extent_count)) {
         /* Self-overlapping backing extents alias within this import itself. */
         added.maps_alias = true;
         free(added.extents);
         added.extents = NULL;
         added.extent_count = 0;
      }
   }

   for (unsigned i = 0; i < set->count; ++i) {
      const struct hk_host_import *other = &set->items[i];
      if (other->owner == added.owner ||
          (hk_host_imports_overlap(other, &added) &&
           other->overlaps == UINT32_MAX)) {
         free(added.extents);
         return -1;
      }
   }

   if (set->count == set->capacity) {
      unsigned capacity;
      if (!set->capacity) {
         capacity = 16;
      } else if (set->capacity > UINT_MAX / 2u) {
         free(added.extents);
         return -1;
      } else {
         capacity = set->capacity * 2u;
      }
      size_t alloc_bytes = 0;
      if (__builtin_mul_overflow((size_t)capacity, sizeof(*set->items),
                                 &alloc_bytes)) {
         free(added.extents);
         return -1;
      }
      struct hk_host_import *items = realloc(set->items, alloc_bytes);
      if (!items) {
         free(added.extents);
         return -1;
      }
      set->items = items;
      set->capacity = capacity;
   }

   int began = 0;
   for (unsigned i = 0; i < set->count; ++i) {
      struct hk_host_import *other = &set->items[i];
      if (!hk_host_imports_overlap(other, &added))
         continue;
      began += !hk_host_import_aliases(other);
      other->overlaps++;
      added.overlaps++;
   }
   began += hk_host_import_aliases(&added);
   set->items[set->count++] = added;
   return began;
}

unsigned
hk_host_imports_remove(struct hk_host_imports *set, const void *owner)
{
   if (!hk_host_imports_state_valid(set) || !owner)
      return 0;

   unsigned index = 0;
   while (index < set->count && set->items[index].owner != owner)
      ++index;
   if (index == set->count)
      return 0;

   const struct hk_host_import removed = set->items[index];
   set->items[index] = set->items[--set->count];

   unsigned stopped = hk_host_import_aliases(&removed);
   for (unsigned i = 0; i < set->count; ++i) {
      struct hk_host_import *other = &set->items[i];
      if (!hk_host_imports_overlap(other, &removed))
         continue;
      if (other->overlaps > 0) {
         other->overlaps--;
         stopped += !hk_host_import_aliases(other);
      }
   }
   free(removed.extents);
   return stopped;
}

void
hk_host_imports_fini(struct hk_host_imports *set)
{
   if (!set)
      return;

   for (unsigned i = 0; i < set->count; ++i)
      free(set->items[i].extents);
   free(set->items);
   set->items = NULL;
   set->count = set->capacity = 0;
}
