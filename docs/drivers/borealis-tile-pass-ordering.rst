Borealis tile-pass ordering and merging
=======================================

Use this when a change to Borealis removes, narrows or moves a wait between
renders, changes which render pass instances share one tile pass, or changes
attachment loads or stores. The code involved is the dependency tracking in
``hk_sync``, the use of ``DRM_ASAHI_RENDER_FRAGMENT_BARRIERS`` and staged
prefixes, tile hazards, the in-buffer continuation of a pass instance
(``hk_m5_pass_merge_begin()``) and submit-time render packing
(``hk_render_pack.h``).

Each of those removes a wait, or a store and a reload, and each is correct
only while a condition holds. When the condition is wrong, conformance runs
and the kernel's fault count may show nothing. The picture is wrong instead,
sometimes for a single frame.

This page applies only to changes of that kind. Work that leaves the ordering
of renders, the set of merged passes and the load and store operations as they
are, such as shader compilation, CPU overhead or memory management, is outside
it and needs none of the checks below.

:doc:`asahi-barriers` covers the neighbouring question of when a barrier
inside a pass needs a physical split. :doc:`borealis-kernel-render-ordering`
covers the kernel's side. The code is the authority for exact conditions; this
page gives the model and the reasons.

What the hardware does with a pass
----------------------------------

A render runs in two halves. Tiling runs the pre-rasterization shaders and
bins primitives per tile. The fragment half works tile by tile: a background
program loads an attachment's tile from memory or clears it, the tile's draws
run in the tile buffer, and an end-of-tile program stores it, as the pass's
load and store operations require.

* Attachment memory changes only when a tile is stored. Until a render's last
  tile is stored, memory holds a mix of old and new tiles. A later load, a
  texture fetch or a compute shader can see the old contents if it runs before
  the stores it depends on.
* Loads and stores work on whole tiles. When a pass has to preserve pixels
  outside its render area, it loads and stores more than the pixels it draws
  (tile hazards, ``hk_sync.h``).
* When the tiler heap fills, a partial render runs: a fragment pass over what
  is binned so far that saves the live tile-buffer contents to memory,
  including retained depth or stencil whose final store is disabled, followed
  later by a pass that loads them again. Any render can take one, and its
  fragment work then starts before its tiling has finished.
* Between renders, the order is what the kernel was given or adds itself. A
  ring of the GPU takes its entries in order, but in the M5 workload described
  in :doc:`borealis-kernel-render-ordering` that did not keep a render from
  loading tiles while the render before it on the same queue was still storing
  them.

What Borealis decides
---------------------

* **What each stream waits for, and which half needs it.** For each subqueue
  Borealis records a stream's *cut*, the latest earlier stream that a recorded
  dependency orders it after, and tracks what it needs of work recorded before
  the command buffer (``hk_sync.h``). The dependency classes there separate
  what the fragment half needs from what the vertex half needs: a dependency
  into fragment and attachment work alone does not hold the vertex half; an
  image barrier holds it only once the render draws with a pre-rasterization
  shader that reads images; and a dependency into pre-rasterization stages
  holds it only behind the latest producer that can write memory such a stage
  reads other than through an image. Together these decide whether the vertex
  half may start before an earlier render has finished.
* **How the kernel is told.** On the ordinary path a render is sent with
  ``DRM_ASAHI_RENDER_FRAGMENT_BARRIERS`` when the kernel accepts the flag, the
  fragment half has a render dependency, the vertex half has none, and no
  staged form (separate prefixes for the two halves) was chosen. ``hk_queue.c``
  has further forms for serialized queues and for native AGX3.
* **Tile hazards.** A *footprint* records the image, level, layers and
  conservative tile area a pass writes. Footprints order renders that share a
  tile when either preserves pixels or layers. Where the kernel reports
  ``DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS``, a conflict with an earlier
  render in which both footprints cover whole tiles needs only a fragment-half
  wait (``load_hazard_frag``), unless another conflict holds both halves. That
  is sound only because the kernel then keeps every fragment pass of the later
  render, partial renders included, behind the earlier render's fragment work.
  Do not take that path on any other evidence. Other queues and other
  processes are not covered by footprints.
* **Continuing a pass instance.** ``hk_m5_pass_merge_begin()`` lets an instance
  continue the stream of the instance before it in the same command buffer.
  Render packing does the same across the command buffers of one submission.
  The attachments then skip the store and the reload at the boundary between
  the two instances, and the wait between them goes with those.

What a merge changes
--------------------

Merging instance A and the following instance B into one tile pass changes
three things, and the rules below exist because of them:

* B's tiling can run ahead of A's fragment work.
* The merged pass skips the ordinary store and reload at the boundary between
  A and B. What A drew reaches memory with the final stores or resolves of the
  merged pass, or earlier if a partial render saves the tiles.
* The merged pass begins with A's loads or clears. B's load operations are not
  performed; B continues what A left in the tiles.

Rules
-----

1. **A dependency between A and B that orders more than attachment operations
   must see the same memory as before the merge.** The tile pass itself orders
   attachment reads and writes, so a framebuffer-local dependency needs
   nothing more. For a stronger one, both streams have to pass the checks for
   writes to memory other than attachments, and nothing may read A's
   attachments from memory before the merged pass ends: no sampled read, input
   attachment, feedback loop or alias. The comment above
   ``hk_m5_ordered_refusal()`` states this for the in-buffer continuation,
   ``hk_m5_ordered_draw_hazard()`` checks the draws that follow, and render
   packing applies its own checks over the whole streams of the members it
   joins (``hk_render_pack.h``).
2. **How the code excludes a read of A's attachments differs between the two
   paths.** In one command buffer, Borealis checks pushed descriptors for
   attachment images and requires either attachment-only layouts, which no
   descriptor may name (``hk_m5_layout_excludes_descriptors()``), or that no
   descriptor buffer is active and no ordinary descriptor set is bound for
   graphics. In submit-time packing, where another command buffer's bindings
   are not known, the attachment-only layouts, the alias check and the
   pushed-image check apply when the ordered dependency makes attachment
   writes visible to shaders. A read-only layout such as
   ``DEPTH_STENCIL_READ_ONLY_OPTIMAL`` can be named by a descriptor and gives
   no such exclusion. A change that accepts more layouts, or fewer checks, has
   to say why the read cannot happen, for an application that follows the
   Vulkan rules and for the translation layers that submit most of the work.
3. **B continues A's tiles.** The two instances keep the same attachment views,
   sample count and render geometry, and B loads; in submit-time packing a
   resuming instance continues the tiles whatever its load operation says. A
   must not have resolved. Where the checks allow it, a final B may drop a
   store or end the pass with a colour resolve
   (``hk_m5_attachment_continues()``, ``hk_render_pack_continues()``,
   ``hk_render_pack_streams_match()``).
4. **A new attachment view that B adds as an input would be loaded when the
   merged pass starts**, which is earlier than B alone would have loaded it. No
   current path does this; a resolve target, which is written only at the end,
   is the one addition made today. A change that adds a loaded attachment has
   to order the merged pass behind every writer of it that A was not ordered
   behind (earlier passes in the command buffer, earlier command buffers of the
   submission, earlier submissions on the queue), and has to extend the
   footprint, the attachment list given to the kernel and the partial-render
   load and store state.
5. **A packed run keeps every dependency into and out of its members.** The run
   waits for what any member waited for, and what waited for a member waits for
   the run. Packing may move eligible auxiliary streams before or after the
   combined render and rebuilds their cuts in the new order. A change to which
   streams join or move has to derive those waits again.
6. **Partial renders are part of every condition.** A partial render saves and
   reloads live tile contents, including a retained plane whose final store is
   disabled. A merged pass bins more than each of its members and can overflow
   where they did not.
7. **A wait moved to the fragment half requires that the vertex half reads
   nothing the dependency writes**: vertex, index and indirect buffers,
   everything a pre-rasterization shader reads, transform feedback and
   conditional rendering. The kernel feature bits mean different things:
   ``DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS`` says the flag is accepted,
   ``DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS`` that the named renders are
   still waited for, ``DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS`` that partial
   renders are held back as well. Rely on an order only where the bit that
   promises it is set.
8. **Do not weaken a wait to make it cheaper.** Remove the dependency by
   merging, under the rules above, or keep the wait.

Checking a change
-----------------

These apply to a change in the scope given at the top, and to nothing else. A
wrong condition may show nothing in any of these:

* Frame rate. A missing wait or a missing store usually makes the frame faster.
* The kernel's fault count. Loading a tile too early, or sampling an attachment
  that has not been stored, is a valid memory access.
* Vulkan conformance. A failure is a reason to stop; a pass is not evidence
  that the order is right.
* The ``ASAHI_MESA_DEBUG=perf`` barrier counters and the frame-anatomy merge
  notes (``HK_FRAME_ANATOMY_MERGE_NOTES=1``). They count barriers that kept a
  render open or split it, and report continuation and packing decisions. They
  do not say that a decision was right.

These can show it:

* **The picture.** Run a deferred renderer that draws several dependent
  full-screen passes per frame and watch it, or record the screen and look for
  single frames that differ from both neighbours. Tile-aligned blocks that lose
  one pass's output for one frame can mean a load ran before a store. A region
  that stays wrong, or lags by a frame, can mean a dropped store or a shader
  that read an attachment before it was stored. ``ASAHI_MESA_DEBUG=nocompress``
  tests whether a symptom depends on lossless compression. Do this run with
  ``HK_FRAME_ANATOMY_TS=none`` or with the profiler off: sampling timestamps
  can add host waits and change the order under test.
* **Stage timestamps, as a pointer.** ``HK_FRAME_ANATOMY`` logs, for sampled
  submissions, each render's stage stamps (``ts_ns=`` in ``R`` lines; a stamp
  can be zero) next to the prefixes in the submitted command and the resolved
  tiling requirement. It does not show the barriers the kernel published. A
  render whose fragment start precedes the fragment end of the render it
  depends on is a candidate, not a verdict: a start stamp can precede the
  resolution of a barrier. Confirm with the picture.
* **A unit test for the case you were unsure about.** These run without a GPU:
  ``hk_render_pack`` covers the packing conditions, the stream links and the
  folding of dependencies; ``hk_pass_merge`` covers multisample eligibility and
  the layout support the continuation relies on; ``hk_barrier`` covers the
  in-pass classifier. A new way to merge needs its refusals next to it: the
  nearest cases that must still end the pass.

The picture check needs no run of its own: record the run that measures the
change. Keep such changes to one per build under test, so that an artifact can
be attributed to it.
