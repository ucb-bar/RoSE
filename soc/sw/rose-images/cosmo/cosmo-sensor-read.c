// CoSMo sensor-selection microbenchmark: request-to-available time of up to three sensor
// payloads, each on its own RoSE channel with its own bus throttle/latency (set in the
// synchronizer yaml):  part A -> DMA0 (channel 0), part B -> reqrsp0 (channel 1, core-polled
// MMIO), part C -> reqrsp1 (channel 2, core-polled MMIO).
// -DNA/-DNB/-DNC = payload bytes (0 = skip), -DITERS = reads per part.
// Reads are sequential (one outstanding request), so the times do not include contention.
#include "mmio.h"
#include <stdio.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdlib.h>
#include <riscv-pk/encoding.h>
#include "rose_port.h"
#include "rose_packet.h"

#ifndef NA
#define NA 0
#endif
#ifndef NB
#define NB 0
#endif
#ifndef NC
#define NC 0
#endif
#ifndef CS_PART_A
#define CS_PART_A 0x51
#endif
#ifndef CS_PART_B
#define CS_PART_B 0x52
#endif
#ifndef CS_PART_C
#define CS_PART_C 0x53
#endif
#ifndef ITERS
#define ITERS 3
#endif

static inline void tx(uint32_t w) { while (ROSE_TX_ENQ_READY == 0) ; reg_write32(ROSE_TX_DATA_ADDR, w); }
static void req(uint32_t cmd) { tx(cmd); tx(0); }

static uint64_t read_dma(void) {
  static uint8_t prev = 0;
  uint64_t t = rdcycle();
  req(CS_PART_A);
  uint8_t s;
  do { s = ROSE_DMA_BUFFER_0; } while (s == prev);
  prev = s;
  return rdcycle() - t;
}

#define MMIO_READ(ch, nbytes) ({                                              \
  uint64_t t = rdcycle(); uint32_t got = 0;                                   \
  req(ch == 1 ? CS_PART_B : CS_PART_C);                                       \
  while (got < (nbytes)) {                                                    \
    while (ROSE_RX_DEQ_VALID_##ch == 0) ; (void)ROSE_RX_DATA_##ch;            \
    while (ROSE_RX_DEQ_VALID_##ch == 0) ; uint32_t n = ROSE_RX_DATA_##ch;     \
    for (uint32_t b = 0; b < n; b += 4) { while (ROSE_RX_DEQ_VALID_##ch == 0) ; (void)ROSE_RX_DATA_##ch; } \
    got += n; }                                                               \
  rdcycle() - t; })

int main(void) {
  printf("COSMO sensor-read NA=%d NB=%d NC=%d iters=%d\n", NA, NB, NC, ITERS);
  if (NA) reg_write32(ROSE_DMA_CONFIG_COUNTER_ADDR_0, NA);
  for (int i = 0; i < ITERS; i++) {
    if (NA) printf("cycle_A[%d], %" PRIu64 " cycles\n", i, read_dma());
    if (NB) printf("cycle_B[%d], %" PRIu64 " cycles\n", i, MMIO_READ(1, NB));
    if (NC) printf("cycle_C[%d], %" PRIu64 " cycles\n", i, MMIO_READ(2, NC));
  }
  exit(0);
}
