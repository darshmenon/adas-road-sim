"""Describe a scenario as a static scene (no replay) for another renderer, such as Isaac Sim.

    python -m adas.scene pedestrian_crossing combined 11 runs/scene.json

The description has what a driving world needs: the road, a marked crossing, a pedestrian,
a lead vehicle, speed limit signs, caution zones, the sensor limits of the weather, and what
the simulator already knows about the case (whether no driver can pass it, and the brake
threat numbers). Positions are metres along the road (s) and across it (y, left positive),
and the centre line is in world x, y.
"""
import json
import os
import sys
from dataclasses import replace

from .env import CAR_LENGTH, CAR_WIDTH, PED_RADIUS, PED_START, SIGN_RANGE
from .evaluate import INFEASIBLE, LEVELS, early_brake_threat, perturb, stopping_room
from .scenarios import MIN_DISTANCE, SCENARIOS


def scene_description(name, level="clean", seed=0, zone=None):
    """zone: optional (start_s, end_s, speed) caution zone to add to the scenario."""
    sc = perturb(SCENARIOS[name](), level, seed)
    if zone:
        sc = replace(sc, caution_zones=[tuple(zone)])
    road = sc.road
    ped = None
    if sc.pedestrian is not None:
        s_cross, trigger, walk = sc.pedestrian
        ped = {"crossing_s": s_cross, "start_y": PED_START, "radius": PED_RADIUS,
               "walk_speed": walk, "starts_walking_when_gap_below": trigger}
    lead = None
    if sc.lead_gap is not None or sc.cut_in:
        lead = {"start_gap": sc.lead_gap, "speed": sc.lead_speed, "length": CAR_LENGTH,
                "brake_events": [list(e) for e in sc.lead_events], "cut_in": list(sc.cut_in) if sc.cut_in else None}
    first_sight = stopping_room(sc.ego_speed, sc.max_brake)
    return {
        "scenario": name, "level": level, "seed": seed,
        "road": {"lane_width": road.lane_width, "length": road.length,
                 "centre": [list(road.pose(i * road.ds)[:2]) for i in range(0, len(road.curv), 2)]},
        "ego": {"start_s": 0.0, "speed": sc.ego_speed, "set_speed": sc.set_speed,
                "length": CAR_LENGTH, "width": CAR_WIDTH, "start_offset": sc.init_offset},
        "lead": lead,
        "pedestrian": ped,
        "speed_limit_signs": [{"s": s, "limit": v, "read_from_m": min(SIGN_RANGE, sc.sensor_range)}
                              for s, v in sc.speed_limits],
        "caution_zones": [{"start_s": a, "end_s": b, "speed": v} for a, b, v in sc.caution_zones],
        "sensing": {"range_m": sc.sensor_range, "max_brake": sc.max_brake,
                    "gap_noise": sc.gap_noise, "speed_noise": sc.speed_noise, "lat_noise": sc.lat_noise,
                    "reaction_delay_s": sc.reaction_delay, "actuator_lag_s": sc.actuator_lag},
        "expected": {
            "infeasible_for_any_driver": (level, name) in INFEASIBLE,
            "stopping_room_m": round(first_sight, 2),
            "pedestrian_brake_threat_at_kerb_sight": round(early_brake_threat(sc, 0.0), 3) if ped else None,
            "min_distance_m": MIN_DISTANCE[name],
        },
    }


def export_scene(name, level, seed, path):
    data = scene_description(name, level, seed)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)
    return data


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) != 4 or args[1] not in LEVELS:
        sys.exit(__doc__)
    export_scene(args[0], args[1], int(args[2]), args[3])
