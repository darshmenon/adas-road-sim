import csv
import sys

import pytest

from adas import evaluate as ev
from adas.controllers import lane_change_policy, policy


def test_csv_has_one_row_per_trial_in_gate_format(tmp_path, monkeypatch):
    path = tmp_path / "trials.csv"
    monkeypatch.setattr(sys, "argv", ["evaluate", "cut_in", "--seeds", "2", "--csv", str(path)])
    ev.main()
    rows = list(csv.DictReader(open(path)))
    assert list(rows[0]) == ["seed", "success", "status", "level", "scenario", "btn", "btn_early"]
    assert len(rows) == len(ev.LEVELS) * 1 * 2
    assert [r["seed"] for r in rows] == [str(i) for i in range(len(rows))]
    assert {r["success"] for r in rows} <= {"0", "1"}
    assert {r["status"] for r in rows} == {"ok"}


def test_write_trials_csv_counts_rows(tmp_path):
    res = ev.evaluate_robust(policy, lane_change_policy, ["cut_in"], 1, levels=["clean"])
    assert ev.write_trials_csv(res, tmp_path / "x.csv") == 1


def test_filter_and_levels_options(tmp_path, monkeypatch):
    path = tmp_path / "f.csv"
    monkeypatch.setattr(sys, "argv", ["evaluate", "cut_in", "--seeds", "2", "--levels", "clean",
                                      "rain", "--filter", "--csv", str(path)])
    ev.main()
    assert len(list(csv.DictReader(open(path)))) == 4


def test_infeasible_list_matches_the_physics():
    from adas.env import WEATHER
    from adas.scenarios import SCENARIOS

    sc = SCENARIOS["stopped_vehicle"]()
    for level in ("rain", "night", "night_rain"):
        w = ev.LEVELS[level][1]
        brake = WEATHER[w].get("max_brake", 8.0)
        sensor = min(sc.sensor_range, WEATHER[w]["sensor_range"])
        impossible = ev.stopping_room(sc.ego_speed, brake) > sensor
        assert impossible == ((level, "stopped_vehicle") in ev.INFEASIBLE)


def test_infeasible_trials_are_marked_invalid(tmp_path):
    res = ev.evaluate_robust(policy, lane_change_policy, ["stopped_vehicle", "cut_in"], 2,
                             levels=["clean", "night_rain"])
    ev.write_trials_csv(res, tmp_path / "x.csv")
    rows = list(csv.DictReader(open(tmp_path / "x.csv")))
    assert [r["status"] for r in rows] == ["ok"] * 4 + ["invalid"] * 2 + ["ok"] * 2


def test_brake_threat_number():
    info = {"gap": 50.0, "speed": 25.0, "lead_speed": 0.0}
    assert ev.brake_threat(info, 5.0) == pytest.approx(25.0 ** 2 / 100.0 / 5.0)   # 1.25
    assert ev.brake_threat(info, 8.0) < 1.0
    assert ev.brake_threat({"gap": None, "speed": 25.0, "lead_speed": 0.0}, 5.0) == 0.0
    assert ev.brake_threat({"gap": 10.0, "speed": 5.0, "lead_speed": 5.0}, 5.0) == 0.0
    assert ev.brake_threat({"gap": 0.0, "speed": 25.0, "lead_speed": 0.0}, 5.0) == ev.BTN_CAP


def test_btn_column_exceeds_one_for_the_infeasible_case(tmp_path):
    res = ev.evaluate_robust(policy, lane_change_policy, ["stopped_vehicle"], 1,
                             levels=["clean", "night_rain"])
    assert res["night_rain"]["stopped_vehicle"][0]["btn"] > 1.0


def test_first_seed_picks_different_seeds():
    a = ev.evaluate_robust(policy, lane_change_policy, ["pedestrian_crossing"], 2,
                           levels=["combined"], first_seed=0)
    b = ev.evaluate_robust(policy, lane_change_policy, ["pedestrian_crossing"], 2,
                           levels=["combined"], first_seed=11)
    again = ev.evaluate_robust(policy, lane_change_policy, ["pedestrian_crossing"], 2,
                               levels=["combined"], first_seed=0)
    assert a == again and a != b


def test_csv_works_for_lane_change_scenarios_without_btn(tmp_path):
    res = ev.evaluate_robust(policy, lane_change_policy, ["lane_change_clear"], 1, levels=["clean"])
    assert ev.write_trials_csv(res, tmp_path / "lc.csv") == 1


def test_btn_early_is_lower_for_a_pedestrian_and_equal_otherwise():
    from adas.scenarios import SCENARIOS
    ped = SCENARIOS["pedestrian_crossing"]()
    assert ev.early_brake_threat(ped, 1.3) == pytest.approx(13.9 ** 2 / (2 * 45.0) / 8.0)
    assert ev.early_brake_threat(SCENARIOS["stopped_vehicle"](), 1.3) == 1.3
