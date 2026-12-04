"""Offline tests for server/vlm_core.py (no GPU, no server). Run: python -m pytest tests -q"""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "server"))
from vlm_core import build_prompt, load_profiles, parse_boxes, postprocess, validate_profile  # noqa: E402

P = {"label_map": {"red apple": "apple", "apple without stem": "no_stem", "stem": "stem"},
     "classes": ["apple", "no_stem", "stem"], "conflicts": {"no_stem": "stem"}, "conflict_ratio": 0.3}


def test_parse_scales_0_1000_grid_to_pixels():
    out = parse_boxes("<ref>red apple</ref><box><100><200><300><400></box><|im_end|>junk", 1000, 500)
    assert out == [("red apple", [100.0, 100.0, 300.0, 200.0])]


def test_parse_multiple_boxes_and_skips_degenerate_and_points():
    t = ("<ref>stem</ref><box><0><0><10><10>,<5><5><5><9></box>"
         "<ref>stem</ref><point><1><1></point>")
    assert parse_boxes(t, 1000, 1000) == [("stem", [0.0, 0.0, 10.0, 10.0])]


def test_postprocess_maps_phrases_case_insensitive_and_keeps_only_classes():
    boxes = [("Red  Apple", [0, 0, 1, 1]), ("banana", [0, 0, 1, 1])]
    kept, dropped = postprocess(boxes, P)
    assert kept == [("apple", [0, 0, 1, 1])] and dropped == 0


def test_postprocess_conflict_drops_negative_overlapping_positive():
    boxes = [("stem", [0, 0, 10, 10]), ("apple without stem", [2, 2, 8, 8]), ("apple without stem", [50, 50, 60, 60])]
    kept, dropped = postprocess(boxes, P)
    assert dropped == 1 and kept == [("stem", [0, 0, 10, 10]), ("no_stem", [50, 50, 60, 60])]


def test_build_prompt_default_and_custom_template():
    assert build_prompt(["a", "b"]) == "Locate all the instances that match the following description: a. b."
    assert build_prompt(["a"], "Find: {phrases}") == "Find: a"


@pytest.mark.parametrize("bad, msg", [
    ({"classes": ["a"]}, "label_map"),
    ({"label_map": {"x": "b"}, "classes": ["a"]}, "not in classes"),
    ({"label_map": {"x": "a"}, "classes": ["a"], "conflicts": {"no_a": "a"}}, "unknown class"),
    ({"label_map": {"x": "a"}, "classes": ["a"], "prompt_template": "no slot"}, "{phrases}"),
])
def test_validate_rejects_malformed(bad, msg):
    with pytest.raises(AssertionError, match=msg):
        validate_profile("t", bad)


def test_repo_profiles_load_and_template_is_skipped_but_valid(tmp_path):
    profs = load_profiles(ROOT / "profiles")
    assert profs and all(not k.startswith("_") for k in profs)
    validate_profile("_template", yaml.safe_load((ROOT / "profiles/_template.yaml").read_text(encoding="utf-8")))
    (tmp_path / "x.yaml").write_text(yaml.safe_dump(P, sort_keys=False))
    assert load_profiles(tmp_path)["x"]["prompt"].endswith("red apple. apple without stem. stem.")


ADJ = dict(P, conflict_adjacent={"classes": ["no_stem"], "x_overlap": 0.5, "gap": 0.2})


def test_adjacent_drops_negative_stacked_under_positive_but_keeps_side_by_side():
    stem = [0, 0, 100, 100]
    below = [10, 90, 90, 190]       # dikeyde %10 örtüşme: covered (0,3) yakalamaz, adjacent yakalar
    beside = [120, 90, 200, 190]    # yan kişi: yatay hizasız -> kalır
    boxes = [("stem", stem), ("apple without stem", below), ("apple without stem", beside)]
    assert postprocess(boxes, P)[1] == 0
    kept, dropped = postprocess(boxes, ADJ)
    assert dropped == 1 and ("no_stem", beside) in kept and ("no_stem", below) not in kept


def test_adjacent_respects_gap():
    boxes = [("stem", [0, 0, 100, 100]), ("apple without stem", [0, 150, 100, 250])]  # 50 px boşluk > 0,2*100
    assert postprocess(boxes, ADJ)[1] == 0


def test_validate_rejects_adjacent_class_without_conflict():
    with pytest.raises(AssertionError, match="conflicts entry"):
        validate_profile("t", dict(P, conflict_adjacent={"classes": ["apple"]}))


def test_null_phrase_is_decoy_and_ignore_overlap_drops_covered_class_box():
    p = {"label_map": {"hand": "hand", "shoe": None}, "classes": ["hand"], "ignore_overlap": 0.5}
    validate_profile("t", p)
    boxes = [("hand", [0, 0, 10, 10]), ("shoe", [0, 0, 10, 12]), ("hand", [50, 50, 60, 60])]
    kept, dropped = postprocess(boxes, p)
    assert kept == [("hand", [50, 50, 60, 60])] and dropped == 1
    assert postprocess(boxes, dict(p, ignore_overlap=None))[0] == [("hand", [0, 0, 10, 10]), ("hand", [50, 50, 60, 60])]


def test_roi_keeps_centre_inside_and_max_box_area():
    p = {"label_map": {"hand": "hand"}, "classes": ["hand"], "roi": [[0, 0], [0.5, 0], [0.5, 1], [0, 1]]}
    boxes = [("hand", [10, 10, 20, 20]), ("hand", [80, 10, 90, 20])]
    assert postprocess(boxes, p, 100, 100) == ([("hand", [10, 10, 20, 20])], 1)
    big = {"label_map": {"hand": "hand"}, "classes": ["hand"], "max_box_area": 0.05}
    assert postprocess([("hand", [0, 0, 30, 30]), ("hand", [0, 0, 20, 20])], big, 100, 100) == ([("hand", [0, 0, 20, 20])], 1)


def test_validate_rejects_bad_roi():
    with pytest.raises(AssertionError, match="roi"):
        validate_profile("t", {"label_map": {"h": "h"}, "classes": ["h"], "roi": [[0, 0], [2, 0], [0, 1]]})


def test_roi_multiple_polygons():
    left = [[0, 0], [0.2, 0], [0.2, 1], [0, 1]]
    right = [[0.8, 0], [1, 0], [1, 1], [0.8, 1]]
    p = {"label_map": {"hand": "hand"}, "classes": ["hand"], "roi": [left, right]}
    validate_profile("t", p)
    boxes = [("hand", [5, 5, 10, 10]), ("hand", [45, 5, 55, 10]), ("hand", [90, 5, 95, 10])]
    assert postprocess(boxes, p, 100, 100)[1] == 1
