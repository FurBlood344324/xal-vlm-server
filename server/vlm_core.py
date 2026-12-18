"""Model-independent logic: profile loading, prompt building, box parsing, post-processing.

No GPU or server imports, so it is testable offline (tests/test_core.py).
The prompt and the parser follow WeVisOne-VL's own build_prompt("detection") / parse_predictions.
"""
from collections import Counter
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
    c_cfg = p.get("classify")
    allowed = set(cls)
    if c_cfg is not None:
        assert isinstance(c_cfg, dict), f"{pid}: classify must be a mapping"
        assert c_cfg.get("source_class") and (c_cfg.get("prompt") or c_cfg.get("prompts")) and isinstance(c_cfg.get("map"), dict), \
            f"{pid}: classify needs source_class, prompt, and map"
        bad_c = sorted(set(v for v in c_cfg["map"].values() if v is not None) - set(cls))
        assert not bad_c, f"{pid}: classify.map targets not in classes: {bad_c}"
        if c_cfg.get("default") is not None:
            assert c_cfg["default"] in cls, f"{pid}: classify.default not in classes"
        allowed.add(c_cfg["source_class"])
    missing = sorted(set(v for v in lm.values() if v is not None) - allowed)  # None = asked, never returned
    assert not missing, f"{pid}: label_map targets not in classes: {missing}"
    for neg, pos in (p.get("conflicts") or {}).items():
        assert neg in allowed and pos in allowed, f"{pid}: conflict {neg}->{pos} uses an unknown class"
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
    for key in ("ignore_overlap", "max_box_area", "min_box_area", "dedup_iou", "dedup_contain", "merge_adjacent_x", "merge_adjacent_y"):
        if key in p:
            assert 0 < float(p[key]) <= 1, f"{pid}: {key} must be in (0, 1]"
    if "temporal_smooth" in p:
        assert int(p["temporal_smooth"]) >= 1, f"{pid}: temporal_smooth must be >= 1"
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


def parse_classify(text, cfg):
    """Map a VLM classification reply via classify.map (prefers 'FINAL: <key>', else last matching token)."""
    raw = (text or "").lower()
    cmap = {norm(k): v for k, v in cfg["map"].items()}
    m = re.search(r"final\s*[:\-]\s*([a-z0-9_]+)", raw)
    if m and m.group(1) in cmap:
        return cmap[m.group(1)]
    clean = re.sub(r"[^a-z0-9_]+", " ", raw).strip()
    tokens = clean.split()
    for tok in reversed(tokens):
        if tok in cmap:
            return cmap[tok]
    for k, v in cmap.items():
        if k in clean:
            return v
    return cfg.get("default")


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


def smooth_sequence(results, window, iou_thr=0.5):
    """Majority-vote label smoothing across consecutive frames for overlapping boxes (IoU >= iou_thr).
    results: {frame_idx: {"masks": [shape_dict, ...]}}. Mutates labels in place."""
    if window <= 1 or len(results) <= 1:
        return results
    keys = sorted(results.keys())
    r = window // 2

    def rect(s):
        pts = s["points"]
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return [min(xs), min(ys), max(xs), max(ys)]

    snap = {k: [(s["label"], rect(s)) for s in results[k].get("masks", [])] for k in keys}
    for pos, k in enumerate(keys):
        lo, hi = max(0, pos - r), min(len(keys), pos + r + 1)
        nb_keys = keys[lo:hi]
        for idx, s in enumerate(results[k].get("masks", [])):
            cur_lab, cur_r = snap[k][idx]
            votes = []
            for nk in nb_keys:
                best_iou, best_lab = iou_thr, None
                for nlab, nr in snap[nk]:
                    v = iou(cur_r, nr)
                    if v >= best_iou:
                        best_iou, best_lab = v, nlab
                if best_lab is not None:
                    votes.append(best_lab)
            if votes:
                top_lab, top_cnt = Counter(votes).most_common(1)[0]
                if top_cnt > len(votes) / 2:
                    s["label"] = top_lab
    return results


def postprocess(boxes, p, w=None, h=None):
    """phrase -> class (label_map), keep only classes, then the profile's filters."""
    lm = {norm(k): v for k, v in p["label_map"].items()}
    ignored = [b for lab, b in boxes if norm(lab) in lm and lm[norm(lab)] is None]
    boxes = [(lm.get(norm(lab), lab), b) for lab, b in boxes]
    cls = set(p["classes"])
    if p.get("classify"):
        cls.add(p["classify"]["source_class"])
    boxes = [(lab, b) for lab, b in boxes if lab in cls]
    drop = set()
    io = p.get("ignore_overlap")
    if io is not None and ignored:
        drop |= {i for i, (_, b) in enumerate(boxes) if any(iou(b, q) > float(io) for q in ignored)}
    if p.get("max_box_area") is not None or p.get("min_box_area") is not None or p.get("max_aspect_ratio") is not None or p.get("roi") is not None:
        assert w and h, "max_box_area / min_box_area / roi need the image size"
        max_a, min_a, roi = p.get("max_box_area"), p.get("min_box_area"), p.get("roi")
        for i, (_, b) in enumerate(boxes):
            ba = (b[2] - b[0]) * (b[3] - b[1])
            if max_a is not None and ba > float(max_a) * w * h:
                drop.add(i)
            elif min_a is not None and ba < float(min_a) * w * h:
                drop.add(i)
            elif p.get("max_aspect_ratio") is not None and (b[2] - b[0]) / max(1e-6, b[3] - b[1]) > float(p["max_aspect_ratio"]):
                drop.add(i)
            elif roi is not None and not any(in_polygon((b[0] + b[2]) / 2 / w, (b[1] + b[3]) / 2 / h, q)
                                             for q in roi_polygons(roi)):
                drop.add(i)
    ratio = float(p.get("conflict_ratio", 0.3))
    adj = p.get("conflict_adjacent") or {}
    adj_cls = set(adj.get("classes") or [])
    xo, gap = float(adj.get("x_overlap", 0.5)), float(adj.get("gap", 0.2))
    for neg, pos in (p.get("conflicts") or {}).items():
        pos_b = [b for i, (lab, b) in enumerate(boxes) if i not in drop and lab == pos]
        for i, (lab, b) in enumerate(boxes):
            if i not in drop and lab == neg and any(
                covered(b, q, ratio) or (neg in adj_cls and adjacent(b, q, xo, gap)) for q in pos_b
            ):
                drop.add(i)
    kept = [x for i, x in enumerate(boxes) if i not in drop]
    n_drop = len(drop)
    diou, dcon = p.get("dedup_iou"), p.get("dedup_contain")
    if diou is not None or dcon is not None:
        order = sorted(range(len(kept)), key=lambda i: (kept[i][1][2] - kept[i][1][0]) * (kept[i][1][3] - kept[i][1][1]), reverse=True)
        final = []
        for idx in order:
            lab, b = kept[idx]
            dup = False
            for flab, fb in final:
                if flab != lab:
                    continue
                if (diou is not None and iou(b, fb) > float(diou)) or (dcon is not None and covered(b, fb, float(dcon))):
                    dup = True
                    break
            if dup:
                n_drop += 1
            else:
                final.append((lab, b))
        kept = final
    m_ax = p.get("merge_adjacent_x")
    if m_ax is not None and len(kept) > 1:
        max_gap = float(m_ax)
        merged = True
        while merged:
            merged = False
            for i in range(len(kept)):
                li, bi = kept[i]
                hi = bi[3] - bi[1]
                wi = bi[2] - bi[0]
                for j in range(i + 1, len(kept)):
                    lj, bj = kept[j]
                    if li != lj:
                        continue
                    hj = bj[3] - bj[1]
                    wj = bj[2] - bj[0]
                    iy = min(bi[3], bj[3]) - max(bi[1], bj[1])
                    if min(hi, hj) <= 0 or iy / min(hi, hj) < 0.75:
                        continue
                    xgap = max(bj[0] - bi[2], bi[0] - bj[2])
                    if xgap <= max_gap * min(wi, wj):
                        ub = [min(bi[0], bj[0]), min(bi[1], bj[1]), max(bi[2], bj[2]), max(bi[3], bj[3])]
                        kept[i] = (li, ub)
                        kept.pop(j)
                        n_drop += 1
                        merged = True
                        break
                if merged:
                    break
    m_ay = p.get("merge_adjacent_y")
    if m_ay is not None and len(kept) > 1:
        max_gap = float(m_ay)
        merged = True
        while merged:
            merged = False
            for i in range(len(kept)):
                li, bi = kept[i]
                hi = bi[3] - bi[1]
                wi = bi[2] - bi[0]
                for j in range(i + 1, len(kept)):
                    lj, bj = kept[j]
                    if li != lj:
                        continue
                    hj = bj[3] - bj[1]
                    wj = bj[2] - bj[0]
                    ix = min(bi[2], bj[2]) - max(bi[0], bj[0])
                    if min(wi, wj) <= 0 or ix / min(wi, wj) < 0.70:
                        continue
                    ygap = max(bj[1] - bi[3], bi[1] - bj[3])
                    if ygap <= max_gap * min(hi, hj):
                        ub = [min(bi[0], bj[0]), min(bi[1], bj[1]), max(bi[2], bj[2]), max(bi[3], bj[3])]
                        kept[i] = (li, ub)
                        kept.pop(j)
                        n_drop += 1
                        merged = True
                        break
                if merged:
                    break
    return kept, n_drop
