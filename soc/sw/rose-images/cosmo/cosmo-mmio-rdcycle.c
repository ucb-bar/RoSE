// CoSMo microbenchmark: request-to-received latency of an image read word-by-word by
// the core over the RoSE reqrsp MMIO channel (reqrsp1 = ROSE_RX_DATA_2).
// From the artifact's airsim-packettest.c, with the image size as compile-time knobs.
// The synchronizer config routes CS_CAMERA_LEFT to channel 2.
#include "mmio.h"
#include <stdio.h>
#include <inttypes.h>
#include <string.h>
#include <stdlib.h>
#include <riscv-pk/encoding.h>
#include "rose_port.h"
#include "rose_packet.h"

#ifndef IMG_H
#define IMG_H 256
#endif
#ifndef IMG_W
#define IMG_W 256
#endif
#ifndef NUM_ITERS
#define NUM_ITERS 5
#endif
#define ORIGIN_IMG_SIZE (IMG_H * IMG_W)

uint32_t buf[ORIGIN_IMG_SIZE / 4 + 64];

static void send_img_req_left(void) {
  while (ROSE_TX_ENQ_READY == 0) ;
  reg_write32(ROSE_TX_DATA_ADDR, CS_CAMERA_LEFT);
  while (ROSE_TX_ENQ_READY == 0) ;
  reg_write32(ROSE_TX_DATA_ADDR, 0);
}

static inline uint32_t rx_word(void) {
  while (ROSE_RX_DEQ_VALID_2 == 0) ;
  return ROSE_RX_DATA_2;
}

int main(void) {
  int i, img_rcvd = 0;
  uint64_t cycles_measured[NUM_ITERS] = {0};
  printf("COSMO mmio-rdcycle size=%d\n", ORIGIN_IMG_SIZE);
  while (img_rcvd < NUM_ITERS) {
    uint64_t start = rdcycle();
    send_img_req_left();
    int words = 0;
    // each row arrives as one reqrsp packet: [cmd][num_bytes][payload...]
    while (words < ORIGIN_IMG_SIZE / 4) {
      (void)rx_word();                 // header (cmd)
      uint32_t nbytes = rx_word();     // payload size in bytes
      for (uint32_t b = 0; b < nbytes; b += 4) buf[words++] = rx_word();
    }
    uint64_t end = rdcycle();
    cycles_measured[img_rcvd++] = end - start;
  }
  for (i = 0; i < NUM_ITERS; i++)
    printf("cycle[%d], %" PRIu64 " cycles\n", i, cycles_measured[i]);
  exit(0);
}
