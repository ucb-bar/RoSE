package firechip.chip

// CoSMo (2025 artifact) FireSim target configurations, ported to FireSim 1.21 /
// chipyard 1.14. Source: origin/aspolos2025-cosmo-artifact:soc/src/main/scala/RoSEFireSimConfigs.scala.
// Differences from the artifact:
//   - WithDefaultMemModel is no longer a target fragment; the FASED default memory model
//     comes from the platform config (BaseXilinxAlveoU250Config includes it).
//   - WithTracerVBridge (used by the artifact's DDIO configs for instruction traces) is
//     dropped: the paper's DDIO numbers are wall-cycle latencies printed by the guest.

import org.chipsalliance.cde.config.{Config}
import firechip.bridgestubs._
import firesim.lib.bridges._

class RoseTLRocketStereoAccMMIOOnlyConfig extends Config(
  new WithRoseBridge ++
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.config.RoseTLRocketStereoAccConfig)

class RoseTLRocketStereoAccMMIOOnlyDMAConfig extends Config(
  new WithRoseBridge ++
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.config.RoseTLRocketStereoAccDMAConfig)

class RoseTLRocketStereoAccDMADDIO64kBMMIOOnlyConfig extends Config(
  new WithRoseBridge ++
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.config.RoseTLRocketStereoAccDMADDIO64kBConfig)

class RoseTLRocketStereoAccRoccMMIOOnlyConfig extends Config(
  new WithRoseBridge ++
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.config.RoseTLRocketStereoAccRoccConfig)

class RoseTLRocketStereoAccRoccOptMMIOOnlyConfig extends Config(
  new WithRoseBridge ++
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.config.RoseTLRocketStereoAccRoccOptConfig)

class RoseTLRocketStereoAccRoCCDDIO64kBMMIOOnlyConfig extends Config(
  new WithRoseBridge ++
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.config.RoseTLRocketStereoAccRoCCDDIO64kBConfig)

class RoseTLRocketStereoAccRoCCOptDDIO64kBMMIOOnlyConfig extends Config(
  new WithRoseBridge ++
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.config.RoseTLRocketStereoAccRoCCOptDDIO64kBConfig)

class RoseTLRocketDualDMAMMIOOnlyConfig extends Config(
  new WithRoseBridge ++
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.config.RoseTLRocketDualDMAConfig)

class RoseTLRocketEdgeDetAccMMIOOnlyConfig extends Config(
  new WithRoseBridge ++
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.config.RoseTLRocketEdgeDetAccConfig)

class RoseTLBOOMGemminiMMIOOnlyConfig extends Config(
  new WithRoseBridge ++
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.config.RoseTLBOOMGemminiConfig)

class RoseTLRocketPool2DDMAMMIOOnlyConfig extends Config(
  new WithRoseBridge ++
  new WithDefaultMMIOOnlyFireSimBridges ++
  new WithFireSimConfigTweaks ++
  new chipyard.config.RoseTLRocketPool2DDMAConfig)
