"""Turns sampled motion into a ranked list of suspicious moments. Pure numpy, no Blender."""
import json

import numpy as np

POP_DEG = 15.0     # one-frame rotation that departs this much from its neighbours
CONTACT = 0.03     # metres above the surface that still count as touching, for a 1.75 m person
SLIDE = 0.05       # metres a planted foot may drift
CLIP = 0.02        # metres a foot may sink into a solid
MIN_RUN = 4        # frames a contact must last
LOW_CONFIDENCE = ("twist", "drag")


def _mul(a, b):
    w1, x1, y1, z1 = np.moveaxis(a, -1, 0)
    w2, x2, y2, z2 = np.moveaxis(b, -1, 0)
    return np.stack([w1*w2 - x1*x2 - y1*y2 - z1*z2, w1*x2 + x1*w2 + y1*z2 - z1*y2,
                     w1*y2 - x1*z2 + y1*w2 + z1*x2, w1*z2 + x1*y2 - y1*x2 + z1*w2], -1)


def _inv(q):
    return q * np.array([1, -1, -1, -1.0])


def _rotvec(q):
    q = np.where(q[..., :1] < 0, -q, q)
    n = np.linalg.norm(q[..., 1:], axis=-1, keepdims=True)
    return np.degrees(2 * np.arctan2(n, q[..., :1])) * q[..., 1:] / np.maximum(n, 1e-12)


def _runs(mask, shortest):
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(a, b - 1) for a, b in zip(edges[::2], edges[1::2]) if b - a >= shortest]


def _extent(p):
    return float(np.linalg.norm(p[:, None] - p[None], axis=-1).max())


def load(path):
    with np.load(path) as z:
        data = {k: z[k] for k in z.files}
    return json.loads(str(data.pop("meta"))), data


def find_pops(rig, rot, first):
    hits = []
    for j, bone in enumerate(rig["bones"]):
        parent = rig["parents"][j]
        rel = _mul(_inv(rot[:, rig["bones"].index(parent)]), rot[:, j]) if parent else rot[:, j]
        turn = _rotvec(_mul(_inv(rel[:-1]), rel[1:]))           # in the bone's own axes; y runs along the bone
        if len(turn) < 3:
            continue
        around = np.vstack([turn[1:2], (turn[:-2] + turn[2:]) / 2, turn[-2:-1]])      # the ends have one neighbour
        spike, size = turn - around, np.linalg.norm(turn, axis=1)
        strength = np.linalg.norm(spike, axis=1)
        for i in np.flatnonzero((strength > POP_DEG) & (size > strength / 2)):          # not the still frames beside a jump
            s = spike[i]
            hits.append({"frame": int(i + 1 + first), "bone": bone, "spike": float(np.linalg.norm(s)),
                         "turn": float(size[i]), "twist": bool(abs(s[1]) > np.hypot(s[0], s[2]))})
    hits.sort(key=lambda h: h["frame"])
    groups = []
    for h in hits:
        if groups and h["frame"] - groups[-1][-1]["frame"] <= 3:
            groups[-1].append(h)
        else:
            groups.append([h])
    found = []
    for g in groups:
        visible = [h for h in g if not h["twist"]]
        top = max(visible or g, key=lambda h: h["spike"])
        found.append({"kind": "pop" if visible else "twist", "rig": rig["name"], "bone": top["bone"], "frame": top["frame"],
                      "start": g[0]["frame"], "end": g[-1]["frame"], "value": round(top["turn"], 1), "unit": "deg",
                      "score": top["spike"] / POP_DEG, "bones": sorted({h["bone"] for h in g})})
    return found


def find_feet(rig, r, data, meta):
    found, first, scale = [], meta["first"], rig["height"] / 1.75     # thresholds scale with the character
    cm = 100 * meta["unit"]
    centre = data[f"pos{r}"].mean(1)[:, :2]
    body = np.linalg.norm(np.diff(centre, axis=0), axis=1)
    if not len(body):
        return found
    body = np.convolve(np.pad(body, 2, mode="edge"), np.ones(5) / 5, "valid")
    for k, bone in enumerate(rig["feet"]):
        sole, clear, deep = (data[f"{n}{r}_{k}"] for n in ("sole", "clear", "deep"))
        base = {"rig": rig["name"], "bone": bone, "bones": [bone]}
        worst = deep.max(1)
        clipping = worst > CLIP * scale
        for a, b in _runs(clipping, 3):
            f = a + int(worst[a:b + 1].argmax())
            solid = int(data[f"solid{r}_{k}"][f, deep[f].argmax()])
            found.append({**base, "kind": "clip", "frame": f + first, "start": a + first, "end": b + first,
                          "value": round(float(worst[f]) * cm, 1), "unit": "cm", "score": float(worst[f]) / (CLIP * scale),
                          "solid": meta["solids"][solid] if solid >= 0 else None})
        height = np.where(np.isnan(clear), np.inf, clear)
        low, n = height.argmin(1), np.arange(len(height))
        touching = (height[n, low] < CONTACT * scale) & ~clipping
        step = sole[n[1:], low[:-1], :2] - sole[n[:-1], low[:-1], :2]      # same material point, next frame
        speed = np.linalg.norm(step, axis=1)
        # A planted foot is slower than the body and should not travel. A swinging foot overtakes the body.
        fast = np.r_[speed > np.maximum(body, 0.01 * scale), False]
        for kind, mask in (("slide", touching & ~fast), ("drag", touching & fast)):
            for a, b in _runs(mask, MIN_RUN):
                if b + 1 < len(touching) and touching[b + 1]:     # the mask describes the step that starts at a frame
                    b += 1
                points = np.concatenate([sole[a:b + 1, :, :2], sole[a:b + 1, :, :2].mean(1, keepdims=True)], 1)
                rolled = _extent(np.vstack([[0, 0], np.cumsum(step[a:b], 0)]))
                drift = min([rolled] + [_extent(points[:, i]) for i in range(points.shape[1])])   # one still point is enough
                if drift > SLIDE * scale:
                    f = a + int(speed[a:b].argmax())
                    found.append({**base, "kind": kind, "frame": f + first, "start": a + first, "end": b + first,
                                  "value": round(drift * cm, 1), "unit": "cm", "score": drift / (SLIDE * scale)})
    return found


def detect(meta, data):
    found = []
    for r, rig in enumerate(meta["rigs"]):
        on = data[f"on{r}"]
        items = find_pops(rig, data[f"rot{r}"], meta["first"]) + find_feet(rig, r, data, meta)
        shown = []
        for x in items:
            j = rig["bones"].index(x["bone"])
            a, b = max(0, x["start"] - meta["first"] - 1), x["end"] - meta["first"] + 1
            if not on[a:b, j].all():        # the character is switched off here; nobody sees the jump
                continue
            shown.append(x)
            # collapsed in the report: weak evidence, or a spot the camera never sees
            parts = [rig["bones"].index(b) for b in x["bones"]]
            x["hidden"] = not data[f"seen{r}"][a:b][:, parts].any()
        found += shown
    for x in found:
        x["low"] = x["kind"] in LOW_CONFIDENCE or x["hidden"]
    found.sort(key=lambda x: (x["low"], -x["score"]))
    for n, x in enumerate(found, 1):
        x["id"] = n
    return [{k: (v.item() if isinstance(v, np.generic) else v) for k, v in x.items()} for x in found]


def compare(new, old, slack=3):
    """Marks each finding as new or already there; returns the old findings that are gone."""
    family = {"twist": "pop", "drag": "slide"}

    def same(a, b):
        return (family.get(a["kind"], a["kind"]) == family.get(b["kind"], b["kind"]) and a["rig"] == b["rig"]
                and set(a["bones"]) & set(b["bones"]) and a["start"] <= b["end"] + slack and b["start"] <= a["end"] + slack)
    for x in new:
        x["status"] = "same" if any(same(x, y) for y in old) else "new"
    return [y for y in old if not any(same(x, y) for x in new)]
