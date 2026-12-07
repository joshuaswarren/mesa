#include <stdio.h>
#include <stdlib.h>

#include "pipe/p_screen.h"
#include "zink_kopper.h"

#define CHECK(cond)                                                            \
   do {                                                                        \
      if (!(cond)) {                                                           \
         fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);      \
         exit(1);                                                              \
      }                                                                        \
   } while (0)

static void
check_present_rect_invariants(const VkRectLayerKHR *r, uint32_t img_w, uint32_t img_h)
{
   CHECK(r->offset.x >= 0);
   CHECK(r->offset.y >= 0);
   CHECK((int64_t)r->offset.x + (int64_t)r->extent.width <= (int64_t)img_w);
   CHECK((int64_t)r->offset.y + (int64_t)r->extent.height <= (int64_t)img_h);
}

static void
check_render_area_invariants(const VkRect2D *a, uint32_t w, uint32_t h)
{
   CHECK(a->offset.x >= 0);
   CHECK(a->offset.y >= 0);
   CHECK((int64_t)a->offset.x + (int64_t)a->extent.width <= (int64_t)w);
   CHECK((int64_t)a->offset.y + (int64_t)a->extent.height <= (int64_t)h);
}

static void
test_present_rect_clipping(void)
{
   VkRectLayerKHR out;

   /* Normal interior rect (EGL lower-left y=10..30 on height=100 -> Vulkan y=70..90). */
   struct pipe_box interior = {.x = 12, .y = 10, .z = 2, .width = 30, .height = 20};
   zink_kopper_clip_present_rect(&interior, 100, 100, &out);
   CHECK(out.offset.x == 12 && out.offset.y == 70);
   CHECK(out.extent.width == 30 && out.extent.height == 20 && out.layer == 2);

   /* Top-edge overhang after swapchain shrink (y=80, h=50 on img_h=100 -> y0=-30..20). */
   struct pipe_box top_over = {.x = 5, .y = 80, .z = 0, .width = 40, .height = 50};
   zink_kopper_clip_present_rect(&top_over, 100, 100, &out);
   CHECK(out.offset.x == 5 && out.offset.y == 0);
   CHECK(out.extent.width == 40 && out.extent.height == 20);
   check_present_rect_invariants(&out, 100, 100);

   /* Left-edge overhang (x=-10, w=40 -> clipped to x=0, w=30). */
   struct pipe_box left_over = {.x = -10, .y = 20, .z = 0, .width = 40, .height = 25};
   zink_kopper_clip_present_rect(&left_over, 100, 100, &out);
   CHECK(out.offset.x == 0 && out.offset.y == 55);
   CHECK(out.extent.width == 30 && out.extent.height == 25);
   check_present_rect_invariants(&out, 100, 100);

   /* Bottom-edge overhang (EGL y=-10, h=30 -> Vulkan y=80..110 -> clipped to y=80, h=20). */
   struct pipe_box bottom_over = {.x = 0, .y = -10, .z = 0, .width = 100, .height = 30};
   zink_kopper_clip_present_rect(&bottom_over, 100, 100, &out);
   CHECK(out.offset.x == 0 && out.offset.y == 80);
   CHECK(out.extent.width == 100 && out.extent.height == 20);
   check_present_rect_invariants(&out, 100, 100);

   /* Completely past right edge: must not underflow unsigned width subtraction. */
   struct pipe_box past_right = {.x = 120, .y = 10, .z = 0, .width = 20, .height = 20};
   zink_kopper_clip_present_rect(&past_right, 100, 100, &out);
   CHECK(out.offset.x == 0 && out.offset.y == 0);
   CHECK(out.extent.width == 0 && out.extent.height == 0);
   check_present_rect_invariants(&out, 100, 100);

   /* Completely past top edge (EGL y=150, h=20 on img_h=100). */
   struct pipe_box past_top = {.x = 10, .y = 150, .z = 0, .width = 20, .height = 20};
   zink_kopper_clip_present_rect(&past_top, 100, 100, &out);
   CHECK(out.offset.x == 0 && out.offset.y == 0);
   CHECK(out.extent.width == 0 && out.extent.height == 0);
   check_present_rect_invariants(&out, 100, 100);

   /* Non-positive dimensions and negative layer. */
   struct pipe_box neg_dims = {.x = 10, .y = 10, .z = -1, .width = -5, .height = 10};
   zink_kopper_clip_present_rect(&neg_dims, 100, 100, &out);
   CHECK(out.offset.x == 0 && out.offset.y == 0);
   CHECK(out.extent.width == 0 && out.extent.height == 0 && out.layer == 0);

   /* Zero-sized swapchain extent must still satisfy offset + extent <= extent. */
   zink_kopper_clip_present_rect(&past_right, 0, 0, &out);
   check_present_rect_invariants(&out, 0, 0);

   /* Exhaustive small-grid invariant sweep. */
   for (uint32_t img = 0; img <= 6; img += 3) {
      for (int x = -4; x <= 8; x += 2) {
         for (int y = -4; y <= 8; y += 2) {
            for (int w = -2; w <= 8; w += 2) {
               for (int h = -2; h <= 8; h += 2) {
                  struct pipe_box b = {
                     .x = x, .y = y, .z = 0, .width = w, .height = h
                  };
                  zink_kopper_clip_present_rect(&b, img, img, &out);
                  check_present_rect_invariants(&out, img, img);
               }
            }
         }
      }
   }
}

static void
test_render_area_clamping(void)
{
   /* Non-zero offset partially overhanging after late swapchain shrink. */
   VkRect2D area = {.offset = {700, 500}, .extent = {200, 200}};
   zink_clamp_render_area_to_extent(&area, 800, 600);
   CHECK(area.offset.x == 700 && area.offset.y == 500);
   CHECK(area.extent.width == 100 && area.extent.height == 100);
   check_render_area_invariants(&area, 800, 600);

   /* Offset completely past shrunk extent. */
   area = (VkRect2D){.offset = {900, 700}, .extent = {100, 100}};
   zink_clamp_render_area_to_extent(&area, 800, 600);
   CHECK(area.offset.x == 0 && area.offset.y == 0);
   CHECK(area.extent.width == 0 && area.extent.height == 0);
   check_render_area_invariants(&area, 800, 600);

   /* Negative offset partially overlapping. */
   area = (VkRect2D){.offset = {-20, -10}, .extent = {50, 40}};
   zink_clamp_render_area_to_extent(&area, 800, 600);
   CHECK(area.offset.x == 0 && area.offset.y == 0);
   CHECK(area.extent.width == 30 && area.extent.height == 30);
   check_render_area_invariants(&area, 800, 600);

   /* Full-surface shrink with zero offset. */
   area = (VkRect2D){.offset = {0, 0}, .extent = {1920, 1080}};
   zink_clamp_render_area_to_extent(&area, 800, 600);
   CHECK(area.offset.x == 0 && area.offset.y == 0);
   CHECK(area.extent.width == 800 && area.extent.height == 600);
   check_render_area_invariants(&area, 800, 600);

   /* Zero target extent. */
   area = (VkRect2D){.offset = {10, 10}, .extent = {50, 50}};
   zink_clamp_render_area_to_extent(&area, 0, 0);
   check_render_area_invariants(&area, 0, 0);
}

int
main(void)
{
   test_present_rect_clipping();
   test_render_area_clamping();
   return 0;
}
