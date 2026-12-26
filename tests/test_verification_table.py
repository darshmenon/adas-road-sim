import importlib.util
import pathlib

spec = importlib.util.spec_from_file_location(
    "verification_table", pathlib.Path(__file__).parent.parent / "scripts" / "verification_table.py")
vt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vt)


def row(level, scenario, success, status="ok"):
    return {"level": level, "scenario": scenario, "success": str(success), "status": status}


FIXTURE = [row("clean", "cut_in", 1), row("clean", "cut_in", 1),
           row("night_rain", "cut_in", 1), row("night_rain", "cut_in", 0),
           row("clean", "stopped_vehicle", 1), row("clean", "stopped_vehicle", 1),
           row("night_rain", "stopped_vehicle", 0, "invalid"),
           row("night_rain", "stopped_vehicle", 0, "invalid")]


def test_summarize_counts_valid_and_invalid():
    s = vt.summarize(FIXTURE)
    assert s["cut_in"]["night_rain"] == [1, 2, 0]
    assert s["stopped_vehicle"]["night_rain"] == [0, 0, 2]


def test_render_marks_invalid_unknown_failure_and_group():
    text = vt.render(FIXTURE, "3 passed, 4 xfailed")
    assert "| cut_in | 2/2 | 1/2 ? |" in text
    assert "| stopped_vehicle | 2/2 | 0/0 (2 inv) |" in text
    assert "3 passed, 4 xfailed" in text
    group_row = vt.render([row("night_rain", "stopped_vehicle", 0)], "x")
    assert "0/1 A" in group_row


def test_proof_status_parses_pytest_line():
    assert vt.proof_status("3 passed, 4 xfailed, 1 warning in 4.0s") == "3 passed, 4 xfailed"
    assert vt.proof_status("") == "not run"


def test_larger_run_replaces_the_cell_and_is_marked():
    big = [row("night_rain", "cut_in", 1)] * 9 + [row("night_rain", "cut_in", 0)]
    text = vt.render(FIXTURE, "x", big)
    assert "| cut_in | 2/2 | 9/10 † |" in text or "9/10 ? †" in text
    assert "replaced by a larger run" in text
