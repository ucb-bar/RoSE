// CoSMo end-to-end case study: PD control of the MuJoCo cart-pole (InvertedPendulumFine-v4).
// Port of soc/sw/baremetal/inverted-pendulum-pid.c (artifact) to the generated RoSE
// register map (rose_port.h / rose_packet.h) instead of the legacy rose.h addresses.
// The observation (x, theta, x_dot, theta_dot as float32) is requested on reqrsp0
// (channel 1); the force is sent back as an action_latch packet.
// -DVERBOSE restores the artifact's per-iteration printf (slows the control loop).
#include "mmio.h"
#include <stdio.h>
#include <inttypes.h>
#include <stdint.h>
#include <riscv-pk/encoding.h>
#include <stdlib.h>
#include <string.h>
#include "rose_port.h"
#include "rose_packet.h"

// Sensor-selection knobs (all optional):
//   -DSOC_HZ=1000000000   target clock used to convert the knobs below to cycles
//   -DPERIOD_US=N         sample the sensor every N us (zero-order hold on the force in between);
//                         0 = as fast as the loop runs (the artifact's behaviour)
//   -DRUN_MS=N            exit after N ms of target time (so a run ends even if the pole falls)
#ifndef SOC_HZ
#define SOC_HZ 1000000000ULL
#endif
#ifndef PERIOD_US
#define PERIOD_US 0
#endif
#ifndef RUN_MS
#define RUN_MS 0
#endif
#define KP_ANGLE 41.20f
#define KD_ANGLE 2.16f
#define KP_POS 5.26f
#define KD_POS 1.14f

static inline void tx(uint32_t w) { while (ROSE_TX_ENQ_READY == 0) ; reg_write32(ROSE_TX_DATA_ADDR, w); }
static inline uint32_t rx(void) { while (ROSE_RX_DEQ_VALID_1 == 0) ; return ROSE_RX_DATA_1; }

static void read_obs(float *obs) {
  tx(CS_OBSERVATION); tx(0);
  uint32_t c = rx();                // cmd
  uint32_t n = rx();                // num_bytes
  uint32_t w[4] = {0, 0, 0, 0};
  for (uint32_t i = 0; i < n / 4; i++) { uint32_t v = rx(); if (i < 4) w[i] = v; }
  memcpy(obs, w, sizeof(w));   // not a uint32_t* store into float[]: -O2 strict aliasing dropped it
#ifdef DEBUG_RAW
  static int dbg = 0;
  if (dbg++ < 3) printf("raw cmd=%x n=%u w=%x %x %x %x\n", c, n, w[0], w[1], w[2], w[3]);
#else
  (void)c;
#endif
}

static void send_action(float a) {
  union { float f; uint32_t u; } c = { .f = a };
  tx(CS_ACTION); tx(4); tx(c.u);
}

int main(void) {
  float obs[4];
  uint32_t cnt = 0;
  printf("COSMO pid period_us=%d run_ms=%d\n", (int)PERIOD_US, (int)RUN_MS);
  const uint64_t period = (uint64_t)PERIOD_US * (SOC_HZ / 1000000ULL);
  const uint64_t t0 = rdcycle();
  const uint64_t t_end = RUN_MS ? t0 + (uint64_t)RUN_MS * (SOC_HZ / 1000ULL) : 0;
  uint64_t next = t0;
  while (1) {
    if (t_end && rdcycle() >= t_end) { printf("COSMO pid done iters=%u\n", cnt); exit(0); }
    if (period) { while (rdcycle() < next) ; next += period; }
    read_obs(obs);
    float a = KP_ANGLE * obs[1] + KD_ANGLE * obs[3] + KP_POS * obs[0] + KD_POS * obs[2];
#ifdef VERBOSE
    printf("obs %u: [%f, %f, %f, %f] action %f\n", cnt, obs[0], obs[1], obs[2], obs[3], a);
#endif
    send_action(a);
    cnt++;
  }
}
