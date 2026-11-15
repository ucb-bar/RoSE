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
#include "rose_port.h"
#include "rose_packet.h"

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
  uint32_t *w = (uint32_t *)obs;
  for (uint32_t i = 0; i < n / 4; i++) { uint32_t v = rx(); if (i < 4) w[i] = v; }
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
  printf("COSMO pid KP=%f KD=%f KP_POS=%f KD_POS=%f\n", KP_ANGLE, KD_ANGLE, KP_POS, KD_POS);
  while (1) {
    read_obs(obs);
    float a = KP_ANGLE * obs[1] + KD_ANGLE * obs[3] + KP_POS * obs[0] + KD_POS * obs[2];
#ifdef VERBOSE
    printf("obs %u: [%f, %f, %f, %f] action %f\n", cnt, obs[0], obs[1], obs[2], obs[3], a);
#endif
    send_action(a);
    cnt++;
  }
}
