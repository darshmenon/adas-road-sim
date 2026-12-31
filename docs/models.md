# Car models

Models that can replace the box cars in the 3D replay. They are not included here.
Both state the Apache 2.0 license; check it again before reusing their meshes.

| Model | Files | Source |
|---|---|---|
| Prius | URDF with OBJ meshes | [osrf/car_demo](https://github.com/osrf/car_demo), `prius_description` |
| Lexus sample vehicle | xacro with a DAE mesh | [autowarefoundation/sample_vehicle_launch](https://github.com/autowarefoundation/sample_vehicle_launch), `sample_vehicle_description` |

    mkdir -p third_party && cd third_party
    git clone --depth 1 https://github.com/osrf/car_demo.git
    git clone --depth 1 https://github.com/autowarefoundation/sample_vehicle_launch.git

The Prius has been used in the Blender replay (`--prius`). The Lexus has not been used:
its mesh is a DAE file, which recent Blender versions do not import.
