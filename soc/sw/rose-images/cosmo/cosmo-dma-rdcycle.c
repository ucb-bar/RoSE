// CoSMo microbenchmark: request-to-received latency of an image over the RoSE DMA
// channel (DMA0), single- or double-buffered, with or without cache warm-up.
// Merged from the artifact's airsim-packettest-{single,double}-rdcycle{,-small}.c,
// which differed only in these compile-time switches:
//   -DDOUBLE_BUF   pre-issue one request so the next image streams while the core
//                  waits on the current one (paper: "double-buffered DMA").
//   -DWARMUP       touch both DMA buffers before the first request (cache warm-up).
//   -DIMG_H=.. -DIMG_W=..  image size in bytes = IMG_H*IMG_W (256x256, 128x128, 56x168).
// Requests CS_CAMERA_LEFT; the synchronizer config routes it to channel 0 (DMA0).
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
#define NUM_ITERS 8
#endif
#define ORIGIN_IMG_SIZE (IMG_H * IMG_W)

uint8_t origin_left_buf[ORIGIN_IMG_SIZE];

static void configure_counter(void) {
  reg_write32(ROSE_DMA_CONFIG_COUNTER_ADDR_0, ORIGIN_IMG_SIZE);
}

static void send_img_req_left(void) {
  while (ROSE_TX_ENQ_READY == 0) ;
  reg_write32(ROSE_TX_DATA_ADDR, CS_CAMERA_LEFT);
  while (ROSE_TX_ENQ_READY == 0) ;
  reg_write32(ROSE_TX_DATA_ADDR, 0);
}

static void cache_warmup(int offset) {
  memcpy((uint8_t *)ROSE_DMA_BASE_ADDR_0 + offset * ORIGIN_IMG_SIZE, origin_left_buf, ORIGIN_IMG_SIZE);
}

int main(void) {
  int i, img_rcvd = 0;
  uint8_t l_status = 0, l_status_prev = 0;
  uint64_t cycles_measured[NUM_ITERS] = {0};
  printf("COSMO dma-rdcycle size=%d double=%d warmup=%d\n", ORIGIN_IMG_SIZE,
#ifdef DOUBLE_BUF
         1,
#else
         0,
#endif
#ifdef WARMUP
         1);
#else
         0);
#endif
  configure_counter();
#ifdef WARMUP
  cache_warmup(0);
  cache_warmup(1);
#endif
#ifdef DOUBLE_BUF
  send_img_req_left();
#endif
  while (img_rcvd < NUM_ITERS) {
    send_img_req_left();
    uint64_t start = rdcycle();
    do {
      l_status_prev = l_status;
      l_status = ROSE_DMA_BUFFER_0;
    } while (l_status == l_status_prev);
    uint64_t end = rdcycle();
    cycles_measured[img_rcvd] = end - start;
    img_rcvd++;
  }
  for (i = 0; i < NUM_ITERS; i++)
    printf("cycle[%d], %" PRIu64 " cycles\n", i, cycles_measured[i]);
  exit(0);
}
