# Research notes: simulators and ADAS test sources

Checked 2026-12-26. **[V]** means read on the project's or organisation's own page
(or its GitHub releases API). **[S]** means seen only in web search results: check it
before relying on it.

## Simulators

### CARLA
- [V] Latest release is 1.0 (2026-11-17), on Unreal Engine 5.8, for Ubuntu 22.04/24.04
  and Windows 11. The release notes call the UE4 line (0.9.16 and earlier) obsolete and
  to be deprecated soon. They state no VRAM or disk figure.
  [Releases](https://github.com/carla-simulator/carla/releases)
- [V] UE4 packages (0.9.x): GPU like an RTX 2070 or better with at least 8 GB VRAM,
  about 20 GB disk. The page still names 0.9.15 as latest.
  [Quick start](https://carla.readthedocs.io/en/latest/start_quickstart/)
- [V] UE5 docs: RTX 3000 series or better with at least 16 GB VRAM, 225 GB disk.
  The page was not checked for which release it describes.
  [UE5 quick start](https://carla-ue5.readthedocs.io/en/latest/start_quickstart/)
### MetaDrive
- [V] Latest release 0.5.0 (2026-12-18). Python 3.10 to 3.12, Apache-2.0.
- [V] The README reports about 800 to 1,500 steps/s on a desktop CPU with graphics off
  (not measured here). Camera sensors need a GPU. The first run downloads about 130 MB
  of assets. No minimum hardware table was found.
  [Repository](https://github.com/metadriverse/metadrive),
  [releases](https://github.com/metadriverse/metadrive/releases)

### highway-env
- [V] Latest release 1.12.2 (2026-12-01). Lightweight Gymnasium driving environments.
  [Release notes](https://highway-env.farama.org/release_notes/)

### esmini and OpenSCENARIO
- [V] esmini is a basic OpenSCENARIO XML player with an OpenDRIVE road library, MPL-2.0.
  It supports selected features of OpenSCENARIO XML 1.0 to 1.4. Latest release v3.13.0
  (2026-12-21).
  [Repository](https://github.com/esmini/esmini),
  [releases](https://github.com/esmini/esmini/releases)
- [V] Current ASAM OpenSCENARIO XML is 1.4.0 (2026-05-19).
  [ASAM](https://www.asam.net/standards/detail/openscenario-xml/)

## Test sources

### Euro NCAP 2026
- [S] Four rating stages: Safe Driving, Crash Avoidance, Crash Protection, Post-Crash
  Safety. [Protocols](https://cdn.euroncap.com/en/for-engineers/protocols/2026-protocols/)
- [V] Crash Avoidance, Frontal Collisions, v1.2 (July 2026), has car and motorcyclist,
  pedestrian and cyclist scenarios: rear (CCRs, CCRm, CCRb), head-on (CCFhos, CCFhol),
  turn across path (CCFtap) and crossing (CCCscp), among others.
  [PDF](https://cdn.euroncap.com/cars/assets/Euro_NCAP_Protocol_Crash_Avoidance_Frontal_Collisions_v1_2_220d87e28a.pdf)
- [V] Car-to-car rear speed grids in that PDF (test vehicle / target):

  | Case | Test vehicle km/h | Target km/h |
  |---|---|---|
  | CCRs (stationary) | 10 to 80 | 0 |
  | CCRm (moving) | 30 to 130 | 20 to 70 |
  | CCRb (braking) | 30 to 130 | 30 to 130 before braking |

- [S] Lane departure has its own protocol (road edge and lane line cases). The current
  passenger-car version was not opened.

### UN Regulation No. 171 (DCAS, driver control assistance)
None of this was verified: unece.org refused the request and EUR-Lex timed out.
- [S] Annex 4 test families include lane keeping on curves and S-bends, stationary
  vehicle ahead (straight and curved road), lead vehicle cut-out, cut-in from the
  adjacent lane, and assisted lane change.
  [R171 PDF](https://unece.org/sites/default/files/2025-03/R171e.pdf),
  [EUR-Lex](https://eur-lex.europa.eu/eli/reg/2025/1899/oj/eng)
- [S] A draft 02 series of amendments was sent for a vote in June 2026; the outcome was
  not checked.

The scenarios in this repo are only loosely inspired by these cases. They are not an
implementation of either test programme and say nothing about compliance.

## Possible next steps

1. Parameter sweeps over the CCRs, CCRm and CCRb speed grids, reporting impact speed.
2. Add cut-out, curved-road stationary vehicle and S-bend lane-keeping cases.
3. Lane detection on rendered 3D camera frames instead of the simple built-in camera.
4. OpenSCENARIO import or export, checked by playing the files in esmini.
5. A CARLA backend.
