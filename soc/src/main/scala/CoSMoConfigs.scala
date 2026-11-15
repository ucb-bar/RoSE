package chipyard.config

// CoSMo (2025 artifact) SoC configurations, ported to chipyard 1.14 / Chisel 6.
//
// Source: origin/aspolos2025-cosmo-artifact:soc/src/main/scala/RoSEConfigs.scala.
// rose-2-dev commented these out because the stereoacc generator was not carried over
// in the chipyard-1.14 migration. API drift fixed here:
//   - DstParams / DstParams_Container / CompleteDataflowConfig now live in
//     firechip.bridgeinterfaces (shared with the GoldenGate bridge elaboration).
//   - WithNBigCores moved from freechips.rocketchip.subsystem to freechips.rocketchip.rocket.
//   - BOOM configs moved to boom.v3.common (chipyard 1.14 ships boom v3 and v4).
//   - stereoacc's pure-Chisel dataflow core is compiled into firechip.bridgeinterfaces
//     (so GoldenGate can elaborate it inside the RoSE bridge); the RoCC wrapper is
//     compiled with the `rose` generator (needs rocket-chip).

import org.chipsalliance.cde.config.{Config}
import firechip.bridgeinterfaces.{DstParams_Container, DstParams, CompleteDataflowConfig}
import stereoacc.{StereoAccParams, EdgeDetAccParams, Pool2DParams, WithDefaultStereoAccConfig}

// Near-sensor dataflow StereoAcc on a reqrsp channel (paper: "dataflow" in Fig. dfvsrocc).
class RoseTLRocketStereoAccConfig extends Config(
  new rose.WithRoseAdapter(dst_ports = DstParams_Container(Seq(
    DstParams(port_type="DMA", DMA_address = 0x88000000L, name="DMA0"),
    DstParams(port_type="reqrsp", name="reqrsp0",
      df_params = Seq(CompleteDataflowConfig(StereoAccParams()))),
    DstParams(port_type="reqrsp", name="reqrsp1"),
  ))) ++
  new freechips.rocketchip.rocket.WithNBigCores(1) ++
  new chipyard.config.AbstractRoseConfig)

// Near-sensor dataflow StereoAcc on a second DMA channel (leaky-DMA study, 512 KB L2).
class RoseTLRocketStereoAccDMAConfig extends Config(
  new rose.WithRoseAdapter(dst_ports = DstParams_Container(Seq(
    DstParams(port_type="DMA", DMA_address = 0x88000000L, name="DMA0"),
    DstParams(port_type="DMA", DMA_address = 0x89000000L, name="DMA1",
      df_params = Seq(CompleteDataflowConfig(StereoAccParams()))),
    DstParams(port_type="reqrsp", name="reqrsp1"),
  ))) ++
  new freechips.rocketchip.rocket.WithNBigCores(1) ++
  new chipyard.config.AbstractRoseConfig)

// Same, with a 64 KB / 2-way / 2-bank L2 to provoke the leaky-DMA (DDIO) effect.
class RoseTLRocketStereoAccDMADDIO64kBConfig extends Config(
  new freechips.rocketchip.subsystem.WithInclusiveCache(nWays=2, capacityKB=64) ++
  new freechips.rocketchip.subsystem.WithNBanks(2) ++
  new RoseTLRocketStereoAccDMAConfig)

// Two plain DMA channels; on-chip RoCC StereoAcc (rocc-img / rocc-row studies).
class RoseTLRocketDualDMAConfig extends Config(
  new rose.WithRoseAdapter(dst_ports = DstParams_Container(Seq(
    DstParams(port_type="DMA", DMA_address = 0x88000000L, name="DMA0"),
    DstParams(port_type="DMA", DMA_address = 0x89000000L, name="DMA1"),
    DstParams(port_type="reqrsp", name="reqrsp1"),
  ))) ++
  new freechips.rocketchip.rocket.WithNBigCores(1) ++
  new chipyard.config.AbstractRoseConfig)

class RoseTLRocketStereoAccRoccConfig extends Config(
  new stereoacc.WithDefaultStereoAccConfig() ++
  new chipyard.config.RoseTLRocketConfig)

class RoseTLRocketStereoAccRoccOptConfig extends Config(
  new stereoacc.WithDefaultStereoAccConfig(use_optimization = true) ++
  new chipyard.config.RoseTLRocketConfig)

// rocc-img on the dual-DMA SoC (512 KB L2 baseline).
class RoseTLRocketStereoAccRoCCDualDMAConfig extends Config(
  new stereoacc.WithDefaultStereoAccConfig() ++
  new RoseTLRocketDualDMAConfig)

// rocc-row ("Opt" = row-granular dispatch) on the dual-DMA SoC (512 KB L2 baseline).
class RoseTLRocketStereoAccRoCCOptDualDMAConfig extends Config(
  new stereoacc.WithDefaultStereoAccConfig(use_optimization = true) ++
  new RoseTLRocketDualDMAConfig)

class RoseTLRocketStereoAccRoCCDDIO64kBConfig extends Config(
  new freechips.rocketchip.subsystem.WithInclusiveCache(nWays=2, capacityKB=64) ++
  new freechips.rocketchip.subsystem.WithNBanks(2) ++
  new RoseTLRocketStereoAccRoCCDualDMAConfig)

class RoseTLRocketStereoAccRoCCOptDDIO64kBConfig extends Config(
  new freechips.rocketchip.subsystem.WithInclusiveCache(nWays=2, capacityKB=64) ++
  new freechips.rocketchip.subsystem.WithNBanks(2) ++
  new RoseTLRocketStereoAccRoCCOptDualDMAConfig)

class RoseTLRocketEdgeDetAccConfig extends Config(
  new rose.WithRoseAdapter(dst_ports = DstParams_Container(Seq(
    DstParams(port_type="DMA", DMA_address = 0x88000000L, name="DMA0"),
    DstParams(port_type="reqrsp", name="reqrsp0",
      df_params = Seq(CompleteDataflowConfig(EdgeDetAccParams()))),
    DstParams(port_type="reqrsp", name="reqrsp1"),
  ))) ++
  new freechips.rocketchip.rocket.WithNBigCores(1) ++
  new chipyard.config.AbstractRoseConfig)

// BOOM + Gemmini (paper: trail-navigation end-to-end case study SoC).
class RoseTLBOOMGemminiConfig extends Config(
  new rose.WithRoseAdapter(dst_ports = DstParams_Container(Seq(
    DstParams(port_type="DMA", DMA_address = 0x88000000L, name="DMA0"),
    DstParams(port_type="reqrsp", name="reqrsp0"),
    DstParams(port_type="reqrsp", name="reqrsp1"),
  ))) ++
  new gemmini.GemminiFP32DefaultConfig ++
  new boom.v3.common.WithNLargeBooms(1) ++
  new chipyard.config.AbstractRoseConfig)

// Sensor-selection study (not in the artifact): near-sensor 2x2 average pooling (binning) of a
// 256x256 camera frame on DMA1, next to a raw DMA0, so the same frame can be received binned
// (16 KB) or raw (64 KB) over the same throttled camera bus.
class RoseTLRocketPool2DDMAConfig extends Config(
  new rose.WithRoseAdapter(dst_ports = DstParams_Container(Seq(
    DstParams(port_type="DMA", DMA_address = 0x88000000L, name="DMA0"),
    DstParams(port_type="DMA", DMA_address = 0x89000000L, name="DMA1",
      df_params = Seq(CompleteDataflowConfig(Pool2DParams(blockSize = 2, imgWidth = 256, imgHeight = 256, reduction = "avg")))),
    DstParams(port_type="reqrsp", name="reqrsp1"),
  ))) ++
  new freechips.rocketchip.rocket.WithNBigCores(1) ++
  new chipyard.config.AbstractRoseConfig)
