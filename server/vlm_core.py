"""Model-independent logic: profile loading, prompt building, box parsing, post-processing.

No GPU or server imports, so it is testable offline (tests/test_core.py).
The prompt and the parser follow WeVisOne-VL's own build_prompt("detection") / parse_predictions.
"""
import re
from pathlib import Path

import yaml

SYSTEM_PROMPT = "You are a helpful assistant."  # wevisone_vl.engine.SYSTEM_PROMPT
DEFAULT_TEMPLATE = "Locate all the instances that match the following description: {phrases}."
REF_RE = re.compile(r"<ref>(.*?)</ref>\s*<(box|point|polygon)>(.*?)(?:</(?:box|point|polygon)>|<ref>|$)",
                    re.DOTALL | re.IGNORECASE)  # wevisone_vl.visualization.REF_RE


def norm(s):
    return " ".join(str(s).lower().split())


def validate_profile(pid, p):
    """Fail loudly on a malformed profile instead of silently returning nothing."""
    assert isinstance(p, dict), f"{pid}: profile must be a mapping"
    lm, cls = p.get("label_map"), p.get("classes")
    assert isinstance(lm, dict) and lm, f"{pid}: label_map (phrase -> class) required"
    assert isinstance(cls, list) and cls, f"{pid}: classes required"
    missing = sorted(set(v for v in lm.values() if v is not None) - set(cls))  # None = asked, never returned
    assert not missing, f"{pid}: label_map targets not in classes: {missing}"
    for neg, pos in (p.get("conflicts") or {}).items():
        assert neg in cls and pos in cls, f"{pid}: conflict {neg}->{pos} uses an unknown class"
    if "prompt_template" in p:
        assert "{phrases}" in p["prompt_template"], f"{pid}: prompt_template needs {{phrases}}"
    r = p.get("conflict_ratio", 0.3)
    assert 0 < float(r) <= 1, f"{pid}: conflict_ratio must be in (0, 1]"
    adj = p.get("conflict_adjacent")
    if adj is not None:
        assert isinstance(adj, dict), f"{pid}: conflict_adjacent must be a mapping"
        bad = sorted(set(adj.get("classes") or []) - set(p.get("conflicts") or {}))
        assert not bad, f"{pid}: conflict_adjacent classes need a conflicts entry: {bad}"
        assert 0 < float(adj.get("x_overlap", 0.5)) <= 1, f"{pid}: conflict_adjacent.x_overlap must be in (0, 1]"
        assert float(adj.get("gap", 0.2)) >= 0, f"{pid}: conflict_adjacent.gap must be >= 0"
    if "ignore_overlap" in p:
        assert 0 < float(p["ignore_overlap"]) <= 1, f"{pid}: ignore_overlap must be in (0, 1]"
    if "max_box_area" in p:
        assert 0 < float(p["max_box_area"]) <= 1, f"{pid}: max_box_area must be in (0, 1]"
    if "roi" in p:
        for poly in roi_polygons(p["roi"]):
            assert isinstance(poly, list) and len(poly) >= 3, f"{pid}: roi needs >= 3 [x, y] points"
            assert all(len(q) == 2 and all(0 <= float(c) <= 1 for c in q) for q in poly), \
                f"{pid}: roi points are [x, y] normalised to 0-1"
    return p


def load_profiles(directory):
    """profiles/<id>.yaml -> {id: profile}. Files starting with '_' (templates) are skipped."""
    out = {}
    for f in sorted(Path(directory).glob("*.y*ml")):
        if f.name.startswith("_"):
            continue
        p = validate_profile(f.stem, yaml.safe_load(f.read_text(encoding="utf-8")))
        p.setdefault("name", f.stem)
        p["prompt"] = build_prompt(list(p["label_map"]), p.get("prompt_template", DEFAULT_TEMPLATE))
        out[f.stem] = p
    return out


def build_prompt(phrases, template=DEFAULT_TEMPLATE):  # yaml order = prompt order
    return template.format(phrases=". ".join(phrases))


def parse_boxes(text, w, h):
    """WeVisOne output (<ref>label</ref><box><x1><y1><x2><y2></box>, 0-1000 grid) -> [(label, [x1,y1,x2,y2] px)]."""
    text = (text or "").split("<|im_end|>", 1)[0].split("<|endoftext|>", 1)[0]
    out = []
    for label, shape, body in REF_RE.findall(text):
        if shape.lower() != "box":
            continue
        label = label.strip() or "object"
        for seg in body.split(","):
            v = [int(x) for x in re.findall(r"<(\d{1,4})>", seg)]
            for o in range(0, len(v) - 3, 4):
                x1, y1, x2, y2 = v[o] / 1000 * w, v[o + 1] / 1000 * h, v[o + 2] / 1000 * w, v[o + 3] / 1000 * h
                if x2 > x1 and y2 > y1:
                    out.append((label, [x1, y1, x2, y2]))
    return out


def iou(a, b):
    ar = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])  # noqa: E731
    i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / max(1e-6, ar(a) + ar(b) - i)


def covered(a, b, ratio):
    """intersection / smaller area > ratio"""
    ar = lambda r: max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])  # noqa: E731
    i = max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    return i / max(1e-6, min(ar(a), ar(b))) > ratio


def adjacent(n, q, x_overlap, gap):
    """n and q are stacked: horizontal overlap / narrower width >= x_overlap and the vertical
    gap between them <= gap * height(n) (overlapping vertically counts as a gap < 0)."""
    w = min(n[2] - n[0], q[2] - q[0])
    ix = min(n[2], q[2]) - max(n[0], q[0])
    if w <= 0 or ix / w < x_overlap:
        return False
    return max(q[1] - n[3], n[1] - q[3]) <= gap * (n[3] - n[1])


def roi_polygons(roi):
    """roi is one polygon [[x, y], ...] or several [[[x, y], ...], ...] (a box counts if inside any)."""
    return roi if roi and isinstance(roi[0][0], (list, tuple)) else [roi]


def in_polygon(x, y, poly):
    """Ray casting; poly = [[x, y], ...]."""
    inside, n = False, len(poly)
    for i in range(n):
        (x1, y1), (x2, y2) = poly[i], poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def postprocess(boxes, p, w=None, h=None):
    """phrase -> class (label_map), keep only classes, then the profile's filters:
    - label_map phrase -> null: asked as a decoy (shoe, elbow...), never returned; with ignore_overlap a class box
      whose IoU with a decoy box exceeds it is dropped (same region named twice; a hand inside an arm box stays)
    - max_box_area: drop boxes larger than this fraction of the image
    - roi: keep only boxes whose centre is inside the polygon, or any of several (0-1 coordinates)
    - conflicts / conflict_adjacent: drop a negative box that overlaps or sits stacked on its positive.
    Returns (kept, n_dropped by the filters; unmapped/decoy phrases are not counted)."""
    lm = {norm(k): v for k, v in p["label_map"].items()}
    ignored = [b for lab, b in boxes if norm(lab) in lm and lm[norm(lab)] is None]
    boxes = [(lm.get(norm(lab), lab), b) for lab, b in boxes]
    cls = set(p["classes"])
    boxes = [(lab, b) for lab, b in boxes if lab in cls]
    drop = set()
    io = p.get("ignore_overlap")
    if io is not None and ignored:
        drop |= {i for i, (_, b) in enumerate(boxes) if any(iou(b, q) > float(io) for q in ignored)}
    if p.get("max_box_area") is not None or p.get("roi") is not None:
        assert w and h, "max_box_area / roi need the image size"
        area, roi = p.get("max_box_area"), p.get("roi")
        for i, (_, b) in enumerate(boxes):
            if area is not None and (b[2] - b[0]) * (b[3] - b[1]) > float(area) * w * h:
                drop.add(i)
            elif roi is not None and not any(in_polygon((b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, q)
                                             for q in roi_polygons(roi)):
                drop.add(i)
    ratio = float(p.get("conflict_ratio", 0.3))
    adj = p.get("conflict_adjacent") or {}
    adj_cls = set(adj.get("classes") or [])
    xo, gap = float(adj.get("x_overlap", 0.5)), float(adj.get("gap", 0.2))
    for neg, pos in (p.get("conflicts") or {}).items():
        pos_b = [b for lab, b in boxes if lab == pos]
        for i, (lab, b) in enumerate(boxes):
            if lab == neg and any(covered(b, q, ratio) or (neg in adj_cls and adjacent(b, q, xo, gap))
                                  for q in pos_b):
                drop.add(i)
    return [x for i, x in enumerate(boxes) if i not in drop], len(drop)
