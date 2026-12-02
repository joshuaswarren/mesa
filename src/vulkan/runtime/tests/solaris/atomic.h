/* SPDX-License-Identifier: MIT */

/* Declarations needed by u_atomic.h's unused compare-exchange helpers. */
uint8_t atomic_cas_8(volatile uint8_t *, uint8_t, uint8_t);
uint16_t atomic_cas_16(volatile uint16_t *, uint16_t, uint16_t);
uint32_t atomic_cas_32(volatile uint32_t *, uint32_t, uint32_t);
uint64_t atomic_cas_64(volatile uint64_t *, uint64_t, uint64_t);

uint64_t atomic_swap_64(volatile uint64_t *, uint64_t);
uint64_t atomic_or_64_nv(volatile uint64_t *, uint64_t);

void membar_consumer(void);
void membar_exit(void);
