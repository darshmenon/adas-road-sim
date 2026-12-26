import json
from dataclasses import replace

from adas.scene import export_scene, scene_description
from adas.scenarios import SCENARIOS


def test_pedestrian_scene_has_crossing_and_kerb_sight_threat():
    s = scene_description("pedestrian_crossing", "clean")
    assert s["pedestrian"]["crossing_s"] == 150.0 and s["pedestrian"]["start_y"] < 0
    assert s["expected"]["pedestrian_brake_threat_at_kerb_sight"] < 1.0
    assert s["lead"] is None and s["caution_zones"] == []


def test_infeasible_case_is_flagged_and_matches_the_physics():
    s = scene_description("stopped_vehicle", "night_rain")
    assert s["expected"]["infeasible_for_any_driver"]
    assert s["expected"]["stopping_room_m"] > s["sensing"]["range_m"]
    assert not scene_description("stopped_vehicle", "rain")["expected"]["infeasible_for_any_driver"]


def test_lead_signs_and_weather_limits_are_exported():
    assert scene_description("lead_hard_brake")["lead"]["brake_events"]
    limit = scene_description("speed_limit_change", "night_rain")
    assert limit["speed_limit_signs"][0]["read_from_m"] == 50.0
    assert limit["sensing"]["max_brake"] == 5.0


def test_caution_zone_appears_when_set(monkeypatch):
    import adas.scene as scene
    real = SCENARIOS["pedestrian_crossing"]
    monkeypatch.setitem(scene.SCENARIOS, "pedestrian_crossing",
                        lambda: replace(real(), caution_zones=[(100.0, 170.0, 13.0)]))
    assert scene.scene_description("pedestrian_crossing")["caution_zones"][0]["speed"] == 13.0


def test_export_writes_valid_json(tmp_path):
    export_scene("cut_in", "clean", 0, str(tmp_path / "s.json"))
    data = json.load(open(tmp_path / "s.json"))
    assert data["lead"]["cut_in"] and len(data["road"]["centre"]) > 100


def test_zone_argument_adds_a_caution_zone():
    s = scene_description("pedestrian_crossing", "clean", 0, zone=(100.0, 170.0, 13.0))
    assert s["caution_zones"] == [{"start_s": 100.0, "end_s": 170.0, "speed": 13.0}]
    assert scene_description("pedestrian_crossing", "clean", 0)["caution_zones"] == []
