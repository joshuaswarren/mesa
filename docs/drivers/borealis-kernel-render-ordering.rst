Kernel render ordering on G17
=============================

This is the kernel half of render ordering: what the ``drm/asahi`` G17 driver
does with the waits Borealis asks for, and what it promises in return. Use it
when a change removes, narrows or moves a wait between GPU commands. In the
kernel that means kick barriers and their classes, which kick carries a wait,
host waits turned into firmware barriers, the choice of render pair or compute
channel, and the feature bits that tell userspace what it may leave to the
kernel. In Borealis it means code that leaves a wait out because one of those
bits is set. Changes of that kind have produced rendering artifacts while frame
rate, the fault count and conformance runs showed nothing.

This page applies only to changes of that kind. Work that leaves the waits
between GPU commands as they are, such as shader compilation, CPU overhead,
memory sizing or power management, is outside it and needs none of the checks
below.

Source files named below are in ``drivers/gpu/drm/asahi/g17`` in the kernel
tree unless a longer path is given. The code is the authority for exact
conditions; this page gives the model and the reasons.

The driver orders work in three ways: the order of entries on a ring, waits it
holds on the host, and barriers it publishes with a kick. In the workload
measured below, ring order alone did not give load-after-store. A change that
removes or narrows a wait is correct only when a condition holds, and the
conditions are listed in `Rules`_.

:doc:`borealis-tile-pass-ordering` covers Borealis's side, which decides what
the kernel is asked to order and which passes share one tile pass.

How a render runs
-----------------

A render command runs in two halves:

* **Tiling** (the vertex half) runs the pre-rasterization shaders and bins
  primitives per tile into the tiler heap.
* **Fragment** works tile by tile. A background program loads an attachment's
  tile from memory or clears it, the tile's draws run in the tile buffer, and
  an end-of-tile program stores the tile, as the render's load and store
  operations require.

Two properties follow, and most ordering bugs come from forgetting one of them:

* Attachment memory changes only when a tile is stored. While a render's
  fragment half runs, memory holds a mix of old and new tiles. A later load, a
  shader that samples the attachment or a compute command that reads it can
  see the old contents if it runs before the stores it depends on.
* Loads and stores work on whole tiles. When a render has to preserve pixels
  outside its render area, it loads and stores more than the pixels it draws.
  Two renders that write disjoint pixels can therefore share a tile.
  ``hazard.rs`` orders such overlaps between render pairs.

**Partial renders.** When the tiler heap fills during tiling, a fragment pass
runs over what has been binned and saves the live tile-buffer contents to
memory, including depth or stencil whose final store is disabled. Tiling then
continues, and a later fragment pass loads them again. Fragment work of a
render can therefore start before its tiling has finished. Whatever a render
must run after, its partial renders must run after as well.

Queues, rings and what they order
---------------------------------

A queue holds compute channels and one or more render pairs. A pair is a tiling
ring and a fragment ring. Each half of a render is published as a *kick*, one
entry of work on its ring. The entry before it on the same ring is its *ring
parent*.

* A ring takes its own kicks in publication order.
* **In the workload measured here, a fragment kick was not held until its ring
  parent's last tile was stored.** On a J716c (M5 Max), with six consecutive
  full-screen renders per frame where each loads what the one before stores,
  the later fragment kick's start stamp came before the earlier one's end stamp
  in 6,727 of 15,852 sampled pairs, by up to 96 us, and tile-aligned blocks of
  single frames lost the earlier render's output. Both stopped when the later
  render's tiling kick was made to wait for the earlier fragment completion.
  Ring order and a wait on the fragment kick alone did not give
  load-after-store there.
* One pair is ordered against another, or against a compute channel, only by a
  barrier or a host wait.
* ``fragment_busy`` in the tiling descriptor records that the pair's fragment
  ring has earlier kicks outstanding. It does not order fragment work on
  another pair, and clearing it did not change the artifact above.

Barriers
--------

A kick carries barriers. Each names another kick and a completion class, and
the class decides what the wait means. The lists below show what
``render_barriers()`` in ``queue/render.rs`` builds. On the measured M5 path it
uses class 1 for tiling dependencies, class 2 for waits on a whole render and
class 3 for fragment dependencies; the backend selects the class for compute.
Class 3 on the fragment kick is the wait that did not give load-after-store in
the measurement above; class 2 on the tiling kick did. In a diagnostic kernel,
moving those fragment waits to class 1 left the artifact in place, and naming
the ring parent in class 1 as well stopped every render until the watchdog
fired.

*Render prefix* below means the earlier renders the command names, resolved to
the newest live kick per ring.

* The fragment kick waits in class 1 for its own tiling kick.
* Without ``DRM_ASAHI_RENDER_FRAGMENT_BARRIERS`` and without staged prefixes
  (separate prefixes for the tiling and the fragment half), the tiling kick
  waits in class 2 for the render prefix.
* With either, the fragment kick waits in class 3 for the render prefix. Where
  the driver reports ``DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS``, the tiling
  kick waits in class 2 for the same kicks, whether they ran on this pair or on
  another. Nothing of a render runs before its tiling kick, so this also holds
  its partial renders back. Before the same-pair fix in
  aurora-silicon/linux#4316, this promotion applied only to render-prefix kicks
  on other pairs; a kick on the render's own pair is the case measured above.
* A staged command's own tiling prefix goes on the tiling kick in class 2. For
  staged commands, and for flag-only commands with a live render dependency,
  the tiling kick also waits in class 1 for live tiling kicks of the render
  prefix on other pairs, so that tiling keeps its order across pairs.
* Compute dependencies order the tiling kick, because vertex work may read what
  compute wrote. A compute wait that only the fragment half needs goes on the
  fragment kick, and so does an attachment overlap with another pair. With
  ordered partial renders, both are added to the tiling kick as well while the
  queue has more than one pair and another of them may still hold a render.

``Pair::publish()`` is the authority for what is published. It supplies the
ring parent, can add an earlier fragment kick or a cross-pair wait, and can
rewrite the classes.

What the feature bits promise
-----------------------------

* ``DRM_ASAHI_FEATURE_FRAGMENT_BARRIERS``: render commands accept
  ``DRM_ASAHI_RENDER_FRAGMENT_BARRIERS``.
* ``DRM_ASAHI_FEATURE_ORDERED_FRAGMENT_BARRIERS``: a render sent with that flag
  still waits for the renders it names; its fragment half starts after they
  finish.
* ``DRM_ASAHI_FEATURE_ORDERED_PARTIAL_RENDERS``: every fragment pass of a
  render, partial renders included, starts only after the fragment work it is
  ordered after has completed, which includes the earlier fragment work of its
  physical queue.

Userspace relies on the last one. Borealis then orders a render that only loads
whole tiles an earlier render stores by a fragment-stage dependency alone,
without asking for a tiling-half wait. The kernel has to make the promise true
on every machine that reports the bit, and on this driver it does so by holding
the tiling kick as described above. In the J716c workload above that costs
between 1 and 2 percent of frame rate.

Host waits and firmware barriers
--------------------------------

The driver can also hold a command on the host until a fence signals. A host
wait on a G17 submission's completion fence waits until all the work that fence
covers has reported completion. That is slower, since a completion event has to
reach the host first, and it is the baseline to compare against. A barrier
published with a kick promises only what its class means for the one kick it
names.

For an input fence that came from another queue, the driver can replace the
host wait with a wait in the GPU when both ends qualify. ``queue/mod.rs``
checks the source when it is submitted and the consumer when it is enqueued,
the backend checks that the fence belongs to the same VM, and publication
checks the live source again. Inputs that do not qualify stay host waits. Where
the backend requires it, a compute source must declare
``DRM_ASAHI_COMPUTE_VISIBLE_COMPLETION``: userspace ended its control stream
with a strong, memory-scoped cache flush, so that its writes are visible once
it completes.

Rules
-----

1. **Load after store needs the earlier fragment work finished.** A wait that
   stands for "the later render reads what the earlier one stored" has to hold
   the later render until the earlier render's fragment work has completed. In
   ``render_barriers()`` that is the class 2 wait on the tiling kick. Moving it
   to the fragment kick, or to another class, needs a measurement that shows
   the later render cannot load early.
2. **Do not recover the cost of a wait by weakening it.** The cheaper form is
   to remove the dependency, which is userspace's job: two passes merged into
   one tile pass do not store and reload at the boundary between them.
3. **A wait moved from the tiling kick to the fragment kick** requires that the
   vertex half reads nothing the dependency writes: vertex, index and indirect
   buffers, anything a pre-rasterization shader reads, transform feedback,
   conditional rendering. ``DRM_ASAHI_RENDER_FRAGMENT_BARRIERS`` states that
   condition for userspace.
4. **A host wait replaced by a wait in the GPU requires three things.** The
   completion that is waited for implies that the whole source submission is
   done; a submission can hold several commands, on more than one pair and on
   compute channels. The source's writes are visible at that completion. And
   the wait gates everything the consumer does with the data. Publication that
   does not take the device mutex, replay after recovery and cancellation of
   the source have to follow the same rule.
5. **More pairs and channels mean fewer implicit orders.** A change to how
   renders are spread over pairs, or compute over channels, turns work that a
   ring ordered into work that only barriers order. Check the rules above for
   the cases it newly creates.
6. **Address translation is part of ordering.** A mapping change that the GPU
   has not been made to see can look like a missing wait.

Checking a change
-----------------

These apply to a change that removes, narrows or moves a wait, and to nothing
else. A missing or misplaced wait may show nothing in any of these:

* Frame rate. A missing wait usually makes the frame faster.
* The fault count and the absence of timeouts. Loading a tile too early is a
  valid memory access.
* Vulkan conformance runs. A failure is a reason to stop; a pass is not
  evidence that the order is right.
* Counters that show how many waits took the new path.
* Tests written from the same belief as the change. Before the tiling wait was
  extended to the same pair, the host test of ``render_barriers()`` asserted
  that such a dependency stays off the tiling kick.

These can show it:

* **The picture.** Run a workload with several dependent full-screen passes per
  frame (a deferred renderer) and watch it, or record the screen and look for
  single frames that differ from both neighbours. Tile-aligned blocks that lose
  one pass's output for one frame can mean a load ran before a store. Do this
  run without command timestamps (``HK_FRAME_ANATOMY_TS=none`` if the Borealis
  profiler is on): sampling timestamps can add host waits and change the order
  under test.
* **Stage timestamps, as a pointer.** With ``HK_FRAME_ANATOMY``, Borealis logs
  the stage stamps of sampled renders (``ts_ns=`` in its ``R`` lines; a stamp
  can be zero) next to the prefixes in the submitted command and the resolved
  tiling requirement. It does not show the barriers the kernel published. A
  later render whose fragment start precedes the fragment end of the render it
  depends on is a candidate, not a verdict: a start stamp can precede the
  resolution of a barrier. Confirm with the picture. In the measurement above
  the early starts and the artifact went away together.
* **A test that fails when the condition is broken.** The KUnit suite
  ``asahi_g17_render_ordered_partial`` calls ``render_barriers()``.
  ``tools/asahi/g17-render-partial-order-tests.py`` in the kernel tree compiles
  the function as extracted from the source and, with ``--mutation``, applies
  one of a set of changes that drop, widen or mis-gate a wait and expects the
  assertions to fail. Add the case you were unsure about.

The picture check needs no run of its own: record the run that measures the
change. Keep such changes to one per kernel under test, so that an artifact can
be attributed to it.
