/* Copyright 2026 Aurora Silicon
 * SPDX-License-Identifier: MIT
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#undef NDEBUG
#include "hk_host_alias.h"
#include <assert.h>
#include <fcntl.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static enum hk_host_map_class
classify(const char *text, uintptr_t start, uintptr_t end)
{
   return hk_host_maps_classify_text(text, strlen(text), start, end);
}

static const char maps[] =
   "aaaa0000-aaab0000 r-xp 00000000 103:05 1234                       /usr/bin/app\n"
   "aaab0000-aaac0000 rw-p 00010000 103:05 1234                       /usr/bin/app\n"
   "aaac0000-aaae0000 rw-p 00000000 00:00 0                          [heap]\n"
   "b0000000-b0100000 rw-p 00000000 00:00 0 \n"
   "b0100000-b0200000 rw-p 00000000 00:00 0                  [anon:glibc: malloc]\n"
   "b0300000-b0400000 rw-s 00000000 00:01 77                 /memfd:pool (deleted)\n"
   "b0400000-b0500000 rw-s 100000000 00:0e 12                /dev/dri/renderD128\n"
   "b0500000-b0600000 r--p 00000000 103:05 99                /data/weights with space.bin\n"
   "b0600000-b0700000 rw-p 00000000 00:05 4                  /dev/zero\n"
   "b0700000-b0800000 rw-s 00000000 00:01 5                  /SYSV00000000 (deleted)\n"
   "b0800000-b0900000 rw-p 00000000 00:00 0\n"
   "b0900000-b0a00000 rw-s 00000000 00:0f 3                  anon_inode:dmabuf\n"
   "b0a00000-b0b00000 rw-p 00000000 00:00 0                  [stack]\n";

static void
test_maps(void)
{
   /* Private anonymous: plain, [heap], named, and across adjacent ones. */
   assert(classify(maps, 0xaaac0000, 0xaaae0000) == HK_HOST_MAP_PRIVATE_ANON);
   assert(classify(maps, 0xaaad0000, 0xaaad4000) == HK_HOST_MAP_PRIVATE_ANON);
   assert(classify(maps, 0xb0000000, 0xb0100000) == HK_HOST_MAP_PRIVATE_ANON);
   assert(classify(maps, 0xb00f0000, 0xb0110000) == HK_HOST_MAP_PRIVATE_ANON);

   /* Private mappings of a file: page cache until written. */
   assert(classify(maps, 0xaaab0000, 0xaaac0000) == HK_HOST_MAP_PRIVATE);
   assert(classify(maps, 0xb0500000, 0xb0504000) == HK_HOST_MAP_PRIVATE);
   assert(classify(maps, 0xaaab8000, 0xaaac8000) == HK_HOST_MAP_PRIVATE);

   /* Shared, device, special and absent memory. */
   assert(classify(maps, 0xb0300000, 0xb0304000) == HK_HOST_MAP_OTHER);
   assert(classify(maps, 0xb0400000, 0xb0404000) == HK_HOST_MAP_OTHER);
   assert(classify(maps, 0xb0600000, 0xb0604000) == HK_HOST_MAP_OTHER);
   assert(classify(maps, 0xb0700000, 0xb0704000) == HK_HOST_MAP_OTHER);
   assert(classify(maps, 0xb0900000, 0xb0904000) == HK_HOST_MAP_OTHER);
   assert(classify(maps, 0xb0a00000, 0xb0a04000) == HK_HOST_MAP_OTHER);
   /* Private anonymous, then the gap before a shared mapping. */
   assert(classify(maps, 0xb01f0000, 0xb0310000) == HK_HOST_MAP_OTHER);
   /* A gap: [b0200000, b0300000) is unmapped. */
   assert(classify(maps, 0xb0100000, 0xb0300000) == HK_HOST_MAP_OTHER);
   assert(classify(maps, 0xb0200000, 0xb0204000) == HK_HOST_MAP_OTHER);
   /* Past the last line, and empty. */
   assert(classify(maps, 0xb0b00000, 0xb0c00000) == HK_HOST_MAP_OTHER);
   assert(classify(maps, 0x1000, 0x2000) == HK_HOST_MAP_OTHER);
   assert(classify(maps, 0xaaac0000, 0xaaac0000) == HK_HOST_MAP_OTHER);
   /* An anonymous mapping with no trailing pathname padding. */
   assert(classify(maps, 0xb0800000, 0xb0900000) == HK_HOST_MAP_PRIVATE_ANON);

   /* Unparseable lines decide nothing in favour of the range. */
   assert(classify("garbage\n", 0x1000, 0x2000) == HK_HOST_MAP_OTHER);
   assert(classify("1000-2000 rw-x 0 00:00 0\n", 0x1000, 0x2000) ==
          HK_HOST_MAP_OTHER);
   assert(classify("1000-2000 rw-p 0 00:00 0\n", 0x1000, 0x2000) ==
          HK_HOST_MAP_PRIVATE_ANON);
   assert(classify("1000-2000 rw-p 0 00:00 0", 0x1000, 0x2000) ==
          HK_HOST_MAP_PRIVATE_ANON);
   assert(classify("2000-1000 rw-p 0 00:00 0\n", 0x1000, 0x2000) ==
          HK_HOST_MAP_OTHER);
   /* An anonymous name with an inode is not anonymous. */
   assert(classify("1000-2000 rw-p 0 00:05 7\n", 0x1000, 0x2000) ==
          HK_HOST_MAP_OTHER);

   /* The walk stops at the line that decides: later garbage is unread. */
   assert(classify("1000-2000 rw-p 0 00:00 0\ngarbage\n", 0x1000, 0x2000) ==
          HK_HOST_MAP_PRIVATE_ANON);
}

static void
assert_fd_parity(uintptr_t start, uintptr_t end, enum hk_host_map_class expected)
{
   int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
   assert(fd >= 0);
   assert(hk_host_maps_classify_fd(fd, start, end) == expected);
   close(fd);

   fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
   assert(fd >= 0);
   assert(hk_host_maps_classify_fd_text(fd, start, end) == expected);
   close(fd);

   fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
   assert(fd >= 0);
   enum hk_host_map_class ioctl_cls = HK_HOST_MAP_OTHER;
   if (hk_host_maps_classify_fd_procmap(fd, start, end, &ioctl_cls))
      assert(ioctl_cls == expected);
   close(fd);
}

static void
test_self(void)
{
   const size_t page = (size_t)sysconf(_SC_PAGESIZE);
   const size_t size = 4 * page;
   int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
   if (fd < 0)
      return;
   close(fd);

   uint8_t *anon = mmap(NULL, size, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
   assert(anon != MAP_FAILED);
   assert_fd_parity((uintptr_t)anon, (uintptr_t)anon + size,
                    HK_HOST_MAP_PRIVATE_ANON);

   /* Split into two adjacent private anonymous VMAs with different perms. */
   assert(!mprotect(anon + 2 * page, 2 * page, PROT_READ));
   assert_fd_parity((uintptr_t)anon, (uintptr_t)anon + size,
                    HK_HOST_MAP_PRIVATE_ANON);
   assert(!mprotect(anon + 2 * page, 2 * page, PROT_READ | PROT_WRITE));

   uint8_t *shared = mmap(NULL, size, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_ANONYMOUS, -1, 0);
   assert(shared != MAP_FAILED);
   assert_fd_parity((uintptr_t)shared, (uintptr_t)shared + size,
                    HK_HOST_MAP_OTHER);

   /* Private and shared mappings of a regular file. */
   char tmpl[] = "/tmp/hk-host-alias-XXXXXX";
   int tfd = mkstemp(tmpl);
   if (tfd >= 0) {
      unlink(tmpl);
      assert(ftruncate(tfd, (off_t)size) == 0);
      uint8_t *fpriv = mmap(NULL, size, PROT_READ, MAP_PRIVATE, tfd, 0);
      uint8_t *fshr = mmap(NULL, size, PROT_READ, MAP_SHARED, tfd, 0);
      assert(fpriv != MAP_FAILED && fshr != MAP_FAILED);
      assert_fd_parity((uintptr_t)fpriv, (uintptr_t)fpriv + size,
                       HK_HOST_MAP_PRIVATE);
      assert_fd_parity((uintptr_t)fshr, (uintptr_t)fshr + size,
                       HK_HOST_MAP_OTHER);
      munmap(fpriv, size);
      munmap(fshr, size);
      close(tfd);
   }

   /* /dev/zero private mapping must classify as OTHER. */
   int zfd = open("/dev/zero", O_RDONLY | O_CLOEXEC);
   if (zfd >= 0) {
      uint8_t *zmap = mmap(NULL, size, PROT_READ, MAP_PRIVATE, zfd, 0);
      if (zmap != MAP_FAILED) {
         assert_fd_parity((uintptr_t)zmap, (uintptr_t)zmap + size,
                          HK_HOST_MAP_OTHER);
         munmap(zmap, size);
      }
      close(zfd);
   }

   /* Stack variable sits in [stack] -> OTHER. */
   volatile uint8_t stack_var = 0;
   const uintptr_t sp_page = (uintptr_t)&stack_var & ~(uintptr_t)(page - 1);
   assert_fd_parity(sp_page, sp_page + page, HK_HOST_MAP_OTHER);

   /* A hole punched into the private mapping. */
   assert(!munmap(anon + page, page));
   assert_fd_parity((uintptr_t)anon, (uintptr_t)anon + size,
                    HK_HOST_MAP_OTHER);

   /* Non-procfs fd falls back from PROCMAP_QUERY to text parsing cleanly. */
   int pipefd[2];
   assert(pipe(pipefd) == 0);
   assert(write(pipefd[1], maps, sizeof(maps) - 1) == (ssize_t)(sizeof(maps) - 1));
   close(pipefd[1]);
   enum hk_host_map_class dummy_cls = HK_HOST_MAP_OTHER;
   assert(!hk_host_maps_classify_fd_procmap(pipefd[0], 0xb0000000, 0xb0100000,
                                           &dummy_cls));
   assert(hk_host_maps_classify_fd(pipefd[0], 0xb0000000, 0xb0100000) ==
          HK_HOST_MAP_PRIVATE_ANON);
   close(pipefd[0]);

   munmap(anon, size);
   munmap(shared, size);
}

static void
test_imports(void)
{
   struct hk_host_imports set = {0};
   int a, b, c, d;

   /* A private import aliases nothing. */
   const struct hk_host_import i0 = {0x10000, 0x20000, &a, true, false, 0};
   assert(hk_host_imports_add(&set, &i0) == 0);

   /* A second import of the same pages: both alias. */
   const struct hk_host_import i1 = {0x18000, 0x1c000, &b, true, false, 0};
   assert(hk_host_imports_add(&set, &i1) == 2);

   /* Adjacent, not overlapping. */
   const struct hk_host_import i2 = {0x20000, 0x30000, &c, true, false, 0};
   assert(hk_host_imports_add(&set, &i2) == 0);

   /* Removing the second leaves the first unaliased. */
   assert(hk_host_imports_remove(&set, &b) == 2);
   assert(hk_host_imports_remove(&set, &b) == 0);

   /* Read-only imports overlapping each other do not alias; one overlapping
    * a writable import does, with it. */
   const struct hk_host_import r0 = {0x40000, 0x50000, &b, false, false, 0};
   const struct hk_host_import r1 = {0x40000, 0x48000, &d, false, false, 0};
   assert(hk_host_imports_add(&set, &r0) == 0);
   assert(hk_host_imports_add(&set, &r1) == 0);
   assert(hk_host_imports_remove(&set, &d) == 0);
   const struct hk_host_import w = {0x4c000, 0x60000, &d, true, false, 0};
   assert(hk_host_imports_add(&set, &w) == 2);

   /* Removing the read-only one ends the aliasing of both. */
   assert(hk_host_imports_remove(&set, &b) == 2);
   assert(hk_host_imports_remove(&set, &d) == 0);
   assert(set.count == 2);
   hk_host_imports_fini(&set);

   /* An import whose own mappings alias counts once, and keeps aliasing
    * when its overlap goes. */
   const struct hk_host_import s0 = {0x10000, 0x20000, &a, true, true, 0};
   const struct hk_host_import s1 = {0x10000, 0x20000, &b, true, false, 0};
   assert(hk_host_imports_add(&set, &s0) == 1);
   assert(hk_host_imports_add(&set, &s1) == 1);
   assert(hk_host_imports_remove(&set, &b) == 1);
   assert(hk_host_imports_remove(&set, &a) == 1);
   assert(set.count == 0);
   hk_host_imports_fini(&set);

   /* The read-only rule of the mappings. */
   assert(!hk_host_import_maps_alias(true, HK_HOST_MAP_PRIVATE_ANON));
   assert(hk_host_import_maps_alias(true, HK_HOST_MAP_PRIVATE));
   assert(hk_host_import_maps_alias(true, HK_HOST_MAP_OTHER));
   assert(!hk_host_import_maps_alias(false, HK_HOST_MAP_PRIVATE_ANON));
   assert(!hk_host_import_maps_alias(false, HK_HOST_MAP_PRIVATE));
   assert(hk_host_import_maps_alias(false, HK_HOST_MAP_OTHER));
}

static void
check_imports_capacity_and_validation(void)
{
   int a, b, c;

   /* Negative control: capacity-doubling overflow (0x80000001u * 2 wraps to 2
    * and would realloc to 2 slots then walk/write past the allocation). */
   struct hk_host_import *dummy = calloc(1, sizeof(*dummy));
   assert(dummy != NULL);
   struct hk_host_imports corrupt = {
      .items = dummy,
      .count = 0x80000001u,
      .capacity = 0x80000001u,
   };
   const struct hk_host_import valid = {0x10000, 0x20000, &a, true, false, 0};
   assert(hk_host_imports_add(&corrupt, &valid) == -1);
   assert(corrupt.items == dummy);
   assert(corrupt.count == 0x80000001u);
   assert(corrupt.capacity == 0x80000001u);

   /* Negative control: count > capacity or NULL items with non-zero count. */
   corrupt.count = 2;
   corrupt.capacity = 1;
   assert(hk_host_imports_add(&corrupt, &valid) == -1);
   corrupt.items = NULL;
   corrupt.count = 1;
   corrupt.capacity = 1;
   assert(hk_host_imports_add(&corrupt, &valid) == -1);
   assert(hk_host_imports_remove(&corrupt, &a) == 0);
   free(dummy);

   /* Negative controls: invalid ranges, NULL owner, duplicate owner, and
    * overlap-counter saturation must all fail transactionally. */
   struct hk_host_imports set = {0};
   const struct hk_host_import empty_range = {0x10000, 0x10000, &a, true, false, 0};
   const struct hk_host_import inv_range = {0x20000, 0x10000, &a, true, false, 0};
   const struct hk_host_import null_owner = {0x10000, 0x20000, NULL, true, false, 0};
   assert(hk_host_imports_add(&set, &empty_range) == -1);
   assert(hk_host_imports_add(&set, &inv_range) == -1);
   assert(hk_host_imports_add(&set, &null_owner) == -1);
   assert(set.count == 0);

   assert(hk_host_imports_add(&set, &valid) == 0);
   assert(set.count == 1);

   /* Duplicate owner must be rejected without self-overlapping or mutating. */
   const struct hk_host_import dup = {0x14000, 0x18000, &a, true, false, 0};
   assert(hk_host_imports_add(&set, &dup) == -1);
   assert(set.count == 1);
   assert(set.items[0].overlaps == 0);

   /* Saturated overlap counter must be rejected without wrapping to 0. */
   set.items[0].overlaps = UINT32_MAX;
   const struct hk_host_import ovf = {0x14000, 0x18000, &b, true, false, 0};
   assert(hk_host_imports_add(&set, &ovf) == -1);
   assert(set.count == 1);
   assert(set.items[0].overlaps == UINT32_MAX);
   set.items[0].overlaps = 0;

   /* Positive control: grow past initial capacity (16 -> 32) and verify
    * aliasing transitions and clean removal. */
   int owners[24];
   for (unsigned i = 0; i < 24; ++i) {
      const uintptr_t base = 0x100000 + (uintptr_t)i * 0x10000;
      const struct hk_host_import item = {
         base, base + 0x10000, &owners[i], true, false, 0,
      };
      assert(hk_host_imports_add(&set, &item) == 0);
   }
   assert(set.count == 25);
   assert(set.capacity >= 32);

   const struct hk_host_import span_two = {
      0x108000, 0x118000, &c, true, false, 0,
   };
   assert(hk_host_imports_add(&set, &span_two) == 3);
   assert(hk_host_imports_remove(&set, &c) == 3);
   for (unsigned i = 0; i < 24; ++i)
      assert(hk_host_imports_remove(&set, &owners[i]) == 0);
   assert(hk_host_imports_remove(&set, &a) == 0);
   assert(set.count == 0);
   hk_host_imports_fini(&set);
}

static void
check_imports_remove_underflow(void)
{
   struct hk_host_imports set = {0};
   int a, b;

   const struct hk_host_import i0 = {0x10000, 0x20000, &a, true, false, 0};
   const struct hk_host_import i1 = {0x18000, 0x28000, &b, true, false, 0};
   assert(hk_host_imports_add(&set, &i0) == 0);
   assert(hk_host_imports_add(&set, &i1) == 2);

   /* Negative control: a zeroed/desynced overlap counter must not underflow to
    * UINT32_MAX when the overlapping import is removed. */
   set.items[0].overlaps = 0;
   assert(hk_host_imports_remove(&set, &b) == 1);
   assert(set.count == 1);
   assert(set.items[0].overlaps == 0);
   assert(!hk_host_import_aliases(&set.items[0]));

   /* Positive control: normal pair remove drops overlap 1 -> 0 and stops 2. */
   assert(hk_host_imports_add(&set, &i1) == 2);
   assert(set.items[0].overlaps == 1);
   assert(hk_host_imports_remove(&set, &b) == 2);
   assert(set.items[0].overlaps == 0);
   assert(!hk_host_import_aliases(&set.items[0]));
   hk_host_imports_fini(&set);
}

static void
check_maps_parse_boundaries(void)
{
   uintptr_t start = 0xdeadbeefu;
   uintptr_t end = 0xcafebabeu;
   enum hk_host_map_class cls = HK_HOST_MAP_PRIVATE;

   /* Exact UINT64_MAX decimal inode (18446744073709551615) must parse cleanly,
    * while UINT64_MAX + 1 (18446744073709551616) must be rejected. */
   const char max_inode[] =
      "1000-2000 rw-p ffffffffffffffff 00:01 18446744073709551615 /data/max.bin";
   assert(hk_host_maps_parse_line(max_inode, strlen(max_inode),
                                  &start, &end, &cls));
   assert(start == 0x1000 && end == 0x2000 && cls == HK_HOST_MAP_PRIVATE);

   start = 0xdeadbeefu;
   end = 0xcafebabeu;
   cls = HK_HOST_MAP_PRIVATE;
   const char ovf_inode[] =
      "1000-2000 rw-p 0 00:01 18446744073709551616 /data/ovf.bin";
   assert(!hk_host_maps_parse_line(ovf_inode, strlen(ovf_inode),
                                   &start, &end, &cls));
   assert(start == 0xdeadbeefu && end == 0xcafebabeu &&
          cls == HK_HOST_MAP_PRIVATE);

   /* Invalid permission characters in perms[0..2] must be rejected without
    * modifying caller outputs. */
   const char bad_perms[] = "1000-2000 zzzp 0 00:00 0";
   assert(!hk_host_maps_parse_line(bad_perms, strlen(bad_perms),
                                   &start, &end, &cls));
   assert(start == 0xdeadbeefu && end == 0xcafebabeu &&
          cls == HK_HOST_MAP_PRIVATE);

   /* Positive controls: all valid Linux /proc/<pid>/maps perm letters. */
   const char no_perms[] = "1000-2000 ---p 0 00:00 0";
   assert(hk_host_maps_parse_line(no_perms, strlen(no_perms),
                                  &start, &end, &cls));
   assert(start == 0x1000 && end == 0x2000 && cls == HK_HOST_MAP_PRIVATE_ANON);

   const char rwx_shared[] = "1000-2000 rwxp 0 00:00 0 [heap]";
   assert(hk_host_maps_parse_line(rwx_shared, strlen(rwx_shared),
                                  &start, &end, &cls));
   assert(start == 0x1000 && end == 0x2000 && cls == HK_HOST_MAP_PRIVATE_ANON);
}

static void
check_null_guards(void)
{
   uintptr_t start = 0x1234, end = 0x5678;
   enum hk_host_map_class cls = HK_HOST_MAP_PRIVATE;
   const char valid_line[] = "1000-2000 rw-p 0 00:00 0";

   assert(!hk_host_maps_parse_line(NULL, 16, &start, &end, &cls));
   assert(!hk_host_maps_parse_line(NULL, 0, &start, &end, &cls));
   assert(!hk_host_maps_parse_line(valid_line, strlen(valid_line),
                                   NULL, &end, &cls));
   assert(!hk_host_maps_parse_line(valid_line, strlen(valid_line),
                                   &start, NULL, &cls));
   assert(!hk_host_maps_parse_line(valid_line, strlen(valid_line),
                                   &start, &end, NULL));
   assert(start == 0x1234 && end == 0x5678 && cls == HK_HOST_MAP_PRIVATE);

   hk_host_maps_cover_init(NULL, 0x1000, 0x2000);
   assert(hk_host_maps_cover_line(NULL, valid_line, strlen(valid_line)));
   assert(hk_host_maps_cover_result(NULL) == HK_HOST_MAP_OTHER);

   struct hk_host_maps_cover cover;
   hk_host_maps_cover_init(&cover, 0x1000, 0x2000);
   assert(hk_host_maps_cover_line(&cover, NULL, 16));
   assert(hk_host_maps_cover_result(&cover) == HK_HOST_MAP_OTHER);

   assert(hk_host_maps_classify_text(NULL, 16, 0x1000, 0x2000) ==
          HK_HOST_MAP_OTHER);
   assert(hk_host_maps_classify_text(NULL, 0, 0x1000, 0x2000) ==
          HK_HOST_MAP_OTHER);
   assert(hk_host_maps_classify_fd(-1, 0x1000, 0x2000) == HK_HOST_MAP_OTHER);
   assert(hk_host_maps_classify_fd_text(-1, 0x1000, 0x2000) ==
          HK_HOST_MAP_OTHER);
   enum hk_host_map_class out_cls = HK_HOST_MAP_PRIVATE;
   assert(!hk_host_maps_classify_fd_procmap(-1, 0x1000, 0x2000, &out_cls));
   assert(!hk_host_maps_classify_fd_procmap(0, 0x1000, 0x2000, NULL));
   assert(!hk_host_maps_classify_fd_procmap(0, 0x2000, 0x1000, &out_cls));

   assert(!hk_host_import_aliases(NULL));

   struct hk_host_imports set = {0};
   int a;
   const struct hk_host_import imp = {0x10000, 0x20000, &a, true, false, 0};
   assert(hk_host_imports_add(NULL, &imp) == -1);
   assert(hk_host_imports_add(&set, NULL) == -1);
   assert(hk_host_imports_remove(NULL, &a) == 0);
   assert(hk_host_imports_remove(&set, NULL) == 0);
   hk_host_imports_fini(NULL);
   hk_host_imports_fini(&set);
}

static void
assert_inspect_memfd_parity(uintptr_t start, uintptr_t end,
                            bool expected_tracked, uint32_t expected_extents)
{
   struct hk_host_map_info info_fd = {0}, info_text = {0}, info_proc = {0};

   int fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
   assert(fd >= 0);
   hk_host_maps_inspect_fd(fd, start, end, &info_fd);
   close(fd);
   assert(info_fd.memfd_tracked == expected_tracked);
   assert(info_fd.extent_count == expected_extents);

   fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
   assert(fd >= 0);
   hk_host_maps_inspect_fd_text(fd, start, end, &info_text);
   close(fd);
   assert(info_text.cls == info_fd.cls);
   assert(info_text.memfd_tracked == expected_tracked);
   assert(info_text.extent_count == expected_extents);
   if (expected_tracked)
      assert(hk_host_map_extents_equal(&info_fd, &info_text));

   fd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
   assert(fd >= 0);
   if (hk_host_maps_inspect_fd_procmap(fd, start, end, &info_proc)) {
      assert(info_proc.cls == info_fd.cls);
      assert(info_proc.memfd_tracked == expected_tracked);
      assert(info_proc.extent_count == expected_extents);
      if (expected_tracked)
         assert(hk_host_map_extents_equal(&info_fd, &info_proc));
   }
   close(fd);

   hk_host_map_info_fini(&info_fd);
   hk_host_map_info_fini(&info_text);
   hk_host_map_info_fini(&info_proc);
}

static void
test_memfd_extents(void)
{
   static const char mmaps[] =
      "10000000-10020000 rw-s 00040000 00:01 777                 /memfd:wine-mapping (deleted)\n"
      "10020000-10040000 rw-s 00060000 00:01 777                 /memfd:wine-mapping (deleted)\n"
      "10040000-10060000 rw-s 00000000 00:01 777                 /memfd:wine-mapping (deleted)\n"
      "10060000-10080000 rw-p 00000000 00:00 0\n"
      "20000000-20020000 rw-s 00050000 00:01 777                 /memfd:wine-mapping (deleted)\n"
      "30000000-30020000 rw-s 00000000 00:01 777                 /memfd:wine-mapping (deleted)\n"
      "30020000-30040000 rw-s 00000000 00:01 777                 /memfd:wine-mapping (deleted)\n"
      "40000000-40020000 rw-s 00000000 00:01 888                 /SYSV00000000 (deleted)\n"
      "50000000-50020000 rw-p 00050000 00:01 777                 /memfd:wine-mapping (deleted)\n";

   /* Adjacent contiguous file offsets coalesce; non-contiguous sort cleanly;
    * trailing private-anon VMA mixes cleanly. */
   struct hk_host_map_info a = {0}, b = {0}, c = {0};
   hk_host_maps_inspect_text(mmaps, strlen(mmaps), 0x10000000, 0x10080000, &a);
   assert(a.cls == HK_HOST_MAP_OTHER);
   assert(a.memfd_tracked);
   assert(a.extent_count == 2);
   assert(a.extents[0].inode == 777 && a.extents[0].file_start == 0x00000 &&
          a.extents[0].file_end == 0x20000);
   assert(a.extents[1].inode == 777 && a.extents[1].file_start == 0x40000 &&
          a.extents[1].file_end == 0x80000);

   /* Disjoint sub-slice clamped within the first VMA does not alias 0x10040000. */
   hk_host_maps_inspect_text(mmaps, strlen(mmaps), 0x10004000, 0x10010000, &b);
   assert(b.memfd_tracked && b.extent_count == 1);
   assert(b.extents[0].file_start == 0x44000 && b.extents[0].file_end == 0x50000);
   assert(!hk_host_map_extents_equal(&a, &b));

   /* Second mapping at a different VA [0x20000000, 0x20020000) maps file
    * [0x50000, 0x70000) which overlaps a's [0x40000, 0x80000). */
   hk_host_maps_inspect_text(mmaps, strlen(mmaps), 0x20000000, 0x20020000, &c);
   assert(c.memfd_tracked && c.extent_count == 1);

   /* Self-aliasing mirror ring inside a single import must fail tracking. */
   struct hk_host_map_info ring = {0};
   hk_host_maps_inspect_text(mmaps, strlen(mmaps), 0x30000000, 0x30040000, &ring);
   assert(!ring.memfd_tracked && ring.extent_count == 0);
   hk_host_map_info_fini(&ring);

   /* Non-memfd shared mapping (/SYSV) must fail tracking. */
   struct hk_host_map_info sysv = {0};
   hk_host_maps_inspect_text(mmaps, strlen(mmaps), 0x40000000, 0x40020000, &sysv);
   assert(!sysv.memfd_tracked && sysv.extent_count == 0);
   hk_host_map_info_fini(&sysv);

   /* Private mapping of memfd records its extent so RO/RW aliasing is caught. */
   struct hk_host_map_info priv_mfd = {0};
   hk_host_maps_inspect_text(mmaps, strlen(mmaps), 0x50000000, 0x50020000,
                             &priv_mfd);
   assert(priv_mfd.memfd_tracked && priv_mfd.extent_count == 1);
   assert(priv_mfd.extents[0].file_start == 0x50000 &&
          priv_mfd.extents[0].file_end == 0x70000);

   /* Set tracking: disjoint memfd slices -> 0 aliasing; overlapping slices at
    * distinct VAs -> both alias, then clear on removal. */
   struct hk_host_imports set = {0};
   int o1, o2, o3, o4;
   struct hk_host_map_info d0 = {0}, d1 = {0};
   hk_host_maps_inspect_text(mmaps, strlen(mmaps), 0x10040000, 0x10060000, &d0);
   hk_host_maps_inspect_text(mmaps, strlen(mmaps), 0x10000000, 0x10020000, &d1);
   const struct hk_host_import imp_d0 = {
      0x10040000, 0x10060000, &o1, true, false, 0, d0.extents, d0.extent_count
   };
   const struct hk_host_import imp_d1 = {
      0x10000000, 0x10020000, &o2, true, false, 0, d1.extents, d1.extent_count
   };
   assert(hk_host_imports_add(&set, &imp_d0) == 0);
   assert(hk_host_imports_add(&set, &imp_d1) == 0);

   /* Aliasing slice at distinct VA 0x20000000 (file 0x50000..0x70000 overlaps
    * imp_d1's file 0x40000..0x60000): both imp_d1 and imp_c begin aliasing. */
   const struct hk_host_import imp_c = {
      0x20000000, 0x20020000, &o3, true, false, 0, c.extents, c.extent_count
   };
   assert(hk_host_imports_add(&set, &imp_c) == 2);

   /* Adding read-only private memfd alias at 0x50000000 overlaps imp_d1 & imp_c. */
   const struct hk_host_import imp_p = {
      0x50000000, 0x50020000, &o4, false, false, 0,
      priv_mfd.extents, priv_mfd.extent_count
   };
   assert(hk_host_imports_add(&set, &imp_p) == 1);
   assert(hk_host_imports_remove(&set, &o4) == 1);
   assert(hk_host_imports_remove(&set, &o3) == 2);
   assert(hk_host_imports_remove(&set, &o2) == 0);
   assert(hk_host_imports_remove(&set, &o1) == 0);

   /* Validation: bad extent array or inverted file range rejected cleanly. */
   const struct hk_host_import bad_null = {
      0x60000000, 0x60010000, &o1, true, false, 0, NULL, 1
   };
   assert(hk_host_imports_add(&set, &bad_null) == -1);
   struct hk_host_extent bad_ext = { 0, 1, 777, 0x2000, 0x1000 };
   const struct hk_host_import bad_inv = {
      0x60000000, 0x60010000, &o1, true, false, 0, &bad_ext, 1
   };
   assert(hk_host_imports_add(&set, &bad_inv) == -1);
   assert(set.count == 0);

   hk_host_imports_fini(&set);
   hk_host_map_info_fini(&a);
   hk_host_map_info_fini(&b);
   hk_host_map_info_fini(&c);
   hk_host_map_info_fini(&d0);
   hk_host_map_info_fini(&d1);
   hk_host_map_info_fini(&priv_mfd);

   /* Live kernel memfd_create() parity between PROCMAP_QUERY and text parser. */
   int mfd = memfd_create("hk-host-alias-test", MFD_CLOEXEC);
   if (mfd >= 0) {
      const size_t page = (size_t)sysconf(_SC_PAGESIZE);
      if (ftruncate(mfd, (off_t)(4 * page)) == 0) {
         uint8_t *m0 = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE,
                            MAP_SHARED, mfd, 0);
         uint8_t *m1 = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE,
                            MAP_SHARED, mfd, (off_t)(2 * page));
         uint8_t *m_dup = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE,
                               MAP_SHARED, mfd, 0);
         if (m0 != MAP_FAILED && m1 != MAP_FAILED && m_dup != MAP_FAILED) {
            assert_inspect_memfd_parity((uintptr_t)m0, (uintptr_t)m0 + 2 * page,
                                        true, 1);
            assert_inspect_memfd_parity((uintptr_t)m1, (uintptr_t)m1 + 2 * page,
                                        true, 1);
            struct hk_host_map_info i0 = {0}, i1 = {0}, idup = {0};
            int pfd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
            assert(pfd >= 0);
            hk_host_maps_inspect_fd(pfd, (uintptr_t)m0, (uintptr_t)m0 + 2 * page, &i0);
            close(pfd);
            pfd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
            hk_host_maps_inspect_fd(pfd, (uintptr_t)m1, (uintptr_t)m1 + 2 * page, &i1);
            close(pfd);
            pfd = open("/proc/self/maps", O_RDONLY | O_CLOEXEC);
            hk_host_maps_inspect_fd(pfd, (uintptr_t)m_dup, (uintptr_t)m_dup + 2 * page, &idup);
            close(pfd);
            assert(i0.memfd_tracked && i1.memfd_tracked && idup.memfd_tracked);
            assert(!hk_host_map_extents_equal(&i0, &i1));
            assert(hk_host_map_extents_equal(&i0, &idup));
            struct hk_host_imports live_set = {0};
            const struct hk_host_import k0 = {
               (uintptr_t)m0, (uintptr_t)m0 + 2 * page, m0, true, false, 0,
               i0.extents, i0.extent_count
            };
            const struct hk_host_import k1 = {
               (uintptr_t)m1, (uintptr_t)m1 + 2 * page, m1, true, false, 0,
               i1.extents, i1.extent_count
            };
            const struct hk_host_import kd = {
               (uintptr_t)m_dup, (uintptr_t)m_dup + 2 * page, m_dup, true, false, 0,
               idup.extents, idup.extent_count
            };
            assert(hk_host_imports_add(&live_set, &k0) == 0);
            assert(hk_host_imports_add(&live_set, &k1) == 0);
            assert(hk_host_imports_add(&live_set, &kd) == 2);
            assert(hk_host_imports_remove(&live_set, m_dup) == 2);
            hk_host_imports_fini(&live_set);
            hk_host_map_info_fini(&i0);
            hk_host_map_info_fini(&i1);
            hk_host_map_info_fini(&idup);
         }
         if (m0 != MAP_FAILED) munmap(m0, 2 * page);
         if (m1 != MAP_FAILED) munmap(m1, 2 * page);
         if (m_dup != MAP_FAILED) munmap(m_dup, 2 * page);
      }
      close(mfd);
   }
}

int
main(int argc, char **argv)
{
   if (argc == 2) {
      if (!strcmp(argv[1], "--check-imports-capacity-and-validation")) {
         check_imports_capacity_and_validation();
         return 0;
      }
      if (!strcmp(argv[1], "--check-imports-remove-underflow")) {
         check_imports_remove_underflow();
         return 0;
      }
      if (!strcmp(argv[1], "--check-maps-parse-boundaries")) {
         check_maps_parse_boundaries();
         return 0;
      }
      if (!strcmp(argv[1], "--check-null-guards")) {
         check_null_guards();
         return 0;
      }
      if (!strcmp(argv[1], "--check-memfd-extents")) {
         test_memfd_extents();
         return 0;
      }
      fprintf(stderr, "unknown check: %s\n", argv[1]);
      return 2;
   }

   test_maps();
   test_self();
   test_imports();
   test_memfd_extents();
   check_imports_capacity_and_validation();
   check_imports_remove_underflow();
   check_maps_parse_boundaries();
   check_null_guards();
   printf("hk_host_alias: ok\n");
   return 0;
}
