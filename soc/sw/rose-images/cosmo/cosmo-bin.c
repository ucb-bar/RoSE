// CoSMo sensor-selection: the same 256x256 camera frame received raw on DMA0 (64 KB) and
// binned 2x2 by the near-sensor Pool2D block on DMA1 (16 KB), over the same throttled bus.
// Config: RoseTLRocketPool2DDMAConfig. CS_CAMERA_LEFT -> channel 0, CS_CAMERA_RIGHT -> channel 1.
#include "mmio.h"
#include <stdio.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdlib.h>
#include <riscv-pk/encoding.h>
#include "rose_port.h"
#include "rose_packet.h"
#ifndef ITERS
#define ITERS 3
#endif
static inline void tx(uint32_t w) { while (ROSE_TX_ENQ_READY == 0) ; reg_write32(ROSE_TX_DATA_ADDR, w); }
int main(void) {
  uint8_t p0 = 0, p1 = 0, s;
  reg_write32(ROSE_DMA_CONFIG_COUNTER_ADDR_0, 256 * 256);
  reg_write32(ROSE_DMA_CONFIG_COUNTER_ADDR_1, 128 * 128);
  printf("COSMO bin raw=65536 binned=16384 iters=%d\n", ITERS);
  for (int i = 0; i < ITERS; i++) {
    uint64_t t = rdcycle(); tx(CS_CAMERA_LEFT); tx(0);
    do { s = ROSE_DMA_BUFFER_0; } while (s == p0); p0 = s;
    printf("cycle_raw[%d], %" PRIu64 " cycles\n", i, rdcycle() - t);
    t = rdcycle(); tx(CS_CAMERA_RIGHT); tx(0);
    do { s = ROSE_DMA_BUFFER_1; } while (s == p1); p1 = s;
    printf("cycle_bin[%d], %" PRIu64 " cycles\n", i, rdcycle() - t);
  }
  volatile uint8_t *b = (volatile uint8_t *)ROSE_DMA_BASE_ADDR_1;
  printf("binned[0..3] = %d %d %d %d\n", b[0], b[1], b[2], b[3]);
  exit(0);
}
