# G18G HK_G18_BATCH wedge bisection — M6 (T8152 / J873g)

Status: interim, 2026-12-01. The batch default stays at 8 until the wedge
is root-caused; this page records the measured arms so the next change is
evidence-driven.

## The failure

On the Qwen3-4B-Instruct-2507-4bit 2200-token decode (harness
`bench_decode.py`), the production driver wedges deterministically at the
default batch of 8: submission `ordinal=2557` fails with
`VK_ERROR_DEVICE_LOST` (`encoder=2 cv=2557 nodes=51 work=41026
command_buffer=1 wait_values=[2556] signal_values=[2557]`), the kernel
logs `G18_RECOVERY_FWQ` then `G18_APP_JOB_FAILED` (EIO,
`queues=retired session=live`). `HK_G18_BATCH` caps how many dependent
dispatches share one sealed stream (`hk_dispatch_g17g_native` in
`src/asahi/vulkan/hk_cmd_dispatch.c`), so the bisection asked whether the
wedge depends on launches-per-stream.

## Arm table

| arm | `HK_G18_BATCH` | result | reading |
|-----|----------------|--------|---------|
| b8 (default) | 8 | deterministic wedge at `ordinal=2557 nodes=51 work=41026`; `G18_APP_JOB_FAILED` EIO | baseline failure |
| b1 (00:04Z) | 1 | `rc=124` at the 780 s cap — killed mid-decode, ~228k compute records | progressing, no wedge — had not reached ordinal 2557 |
| b1 (01:54Z) | 1 | `rc=124` at the 780 s cap — 2.94M `G17P dump` lines cycling fresh stream bases in the steady 6-launch decode pattern up to the kill; 242,682 compute records; machine stayed up | progressing — reached ~73% of b4's launch count, still short of the wedge |
| b2 (23:41Z, boot cbaae9ee) | 2 | full-machine hang before the wedge job; zero wedge signature in the log | inconclusive — different failure class |
| b4 (02:13Z, boot 26e650f8) | 4 | **wedged at `ordinal=2557 nodes=51 work=41026`** — identical signature to b8; `VK_ERROR_DEVICE_LOST`; kernel recovery `session=live`, machine stayed up | the wedge is at a fixed ordinal — batch does not move it |

## Verdict

- **The wedge is batch-independent.** b4 wedged at the exact same
  submission ordinal (2557) and geometry (`nodes=51 work=41026`) as b8.
  Either the ordinal counts submissions (a cumulative-submit ceiling —
  resource exhaustion at the ~2557th submit) or dispatches (a fixed
  defect at a fixed position in the workload); both readings are
  independent of how dispatches are grouped into streams.
- The earlier ">9 launches per stream" completion-accounting theory is
  **disproven**: batch 4 stays under 9 launches/stream and wedged at the
  same ordinal anyway.
- b1's survival is explained by speed, not immunity: at 1 launch/stream
  it produced ~73% of b4's launch count before the timeout and never
  reached the wedge position.
- The b2 machine hang is a separate failure class (no wedge signature)
  and is excluded.
- Consequence for the default: raising `HK_G18_BATCH` (e.g. the
  `w7y/g18-batch64-default` proposal) still reduces sealed-stream
  overhead per token, but it does not avoid this wedge — the fix must
  address whatever exhausts at submission ordinal ~2557 (a submission
  counter, fence slot, or ring position; `wait_values=[2556]
  signal_values=[2557]` points at the fence/timeline domain).

## Reproduction

Boot `26e650f8` on the M6, production ICD
(`honeykrisp_icd.aarch64.json`,
sha256 `7f739290f1f54aa0236791fcaea04521cd4bb936e6cbff6e69a16f288eef9847`),
model config sha256
`574349e5a343236546fda55e4744a76e181f534182d7dc60ff1bad7e7a502849`:

```
HK_G18_BATCH=<n> HK_G17P_LAUNCH_TRACE=1 bench_decode.py --tokens 2200
```

Timeout wrapper: `timeout 780s`. The wedge shows
`VK_ERROR_DEVICE_LOST (ordinal=2557 ...)` plus `G18_RECOVERY_FWQ` /
`G18_APP_JOB_FAILED` in dmesg; a still-progressing arm shows
monotonically fresh `AGX3-compute-stream base=` values until the timeout
kills it.

## Open questions

- Is 2557 a submission-count ceiling (fence/timeline slot exhaustion) or
  a fixed defect in the dispatch at that position? A run with
  submissions counted from process start discriminates the two.
- Does b1 wedge at the same ordinal given enough time, or does
  stream-content grouping change which submission hits the defect? A
  longer-timeout b1 arm answers this.
