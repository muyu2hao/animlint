"""Turns sampled motion into a ranked list of suspicious moments. Pure numpy, no Blender."""
import json

import numpy as np

from .pose import find_pose, leading_rig

POP_DEG = 15.0     # one-frame rotation that departs this much from its neighbours
CONTACT = 0.03     # metres above the surface that still count as touching, for a 1.75 m person
SLIDE = 0.05       # metres a planted foot may drift
CLIP = 0.02        # metres a foot may sink into a solid
MIN_RUN = 4        # frames a contact must last
SETTLED = 0.012    # metres above its lowest point where a landing or leaving foot stops counting as planted
CROSS = 0.05       # metres two body parts may sink into each other
WRING = 70.0       # degrees between the two ends of one limb; the middle is then down to 82 % of its width
WORSE = 1.25       # growth of a known problem that is worth telling
LOW_CONFIDENCE = ("twist", "drag")
# Directions tried on top of the box axes: boxes alone overrate how deep round parts sink into each other
_k = np.arange(60) + 0.5
AROUND = np.c_[np.sqrt(1 - (1 - _k / 60) ** 2) * np.cos(_k * 2.399963), np.sqrt(1 - (1 - _k / 60) ** 2) * np.sin(_k * 2.399963), 1 - _k / 60]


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
                if kind == "slide":     # the last bit of a landing and the first of a take-off are not a slide
                    lowest = height[np.arange(a, b + 1), low[a:b + 1]]
                    down = np.flatnonzero(lowest <= lowest.min() + SETTLED * scale)
                    a, b = a + down[0], a + down[-1]
                    if b - a < MIN_RUN - 1:
                        continue
                points = np.concatenate([sole[a:b + 1, :, :2], sole[a:b + 1, :, :2].mean(1, keepdims=True)], 1)
                rolled = _extent(np.vstack([[0, 0], np.cumsum(step[a:b], 0)]))
                drift = min([rolled] + [_extent(points[:, i]) for i in range(points.shape[1])])   # one still point is enough
                if drift > SLIDE * scale:
                    f = a + int(speed[a:b].argmax())
                    found.append({**base, "kind": kind, "frame": f + first, "start": a + first, "end": b + first,
                                  "value": round(drift * cm, 1), "unit": "cm", "score": drift / (SLIDE * scale)})
    return found


def _axes(points):
    """The box axes of a body part at rest: its length, and the tightest rectangle around it."""
    p = points - points.mean(0)
    long = np.linalg.svd(p, full_matrices=False)[2][0]
    side = np.cross(long, np.eye(3)[np.abs(long).argmin()])
    side /= np.linalg.norm(side)
    best = min(np.radians(np.arange(0, 90, 3)), key=lambda t: np.prod(np.ptp(p @ np.c_[_spin(side, long, t), _spin(side, long, t + np.pi / 2)], axis=0)))
    return np.array([long, _spin(side, long, best), _spin(side, long, best + np.pi / 2)])


def _spin(v, about, t):
    return v * np.cos(t) + np.cross(about, v) * np.sin(t)


def _follow(rest, now):
    """Rotation that carries the rest points to each frame, as (frames, 3, 3)."""
    p, q = rest - rest.mean(0), now - now.mean(1, keepdims=True)
    u, _, vt = np.linalg.svd(np.einsum("ki,fkj->fij", p, q))
    sign = np.sign(np.linalg.det(u @ vt))
    u[:, :, 2] *= sign[:, None]
    return np.swapaxes(u @ vt, 1, 2)


def _depth(a, b, axes_a, axes_b):
    """How far two convex parts sink into each other on each frame (separating axes). Negative when apart."""
    edges = np.cross(axes_a[:, :, None], axes_b[:, None]).reshape(len(a), 9, 3)
    size = np.linalg.norm(edges, axis=2, keepdims=True)
    axes = np.concatenate([axes_a, axes_b, edges / np.maximum(size, 1e-9), np.broadcast_to(AROUND, (len(a), *AROUND.shape))], 1)
    pa, pb = np.einsum("fki,fni->fnk", a, axes), np.einsum("fki,fni->fnk", b, axes)
    both = np.minimum(pa.max(2) - pb.min(2), pb.max(2) - pa.min(2))
    both[:, 6:15][size[..., 0] < 0.05] = np.inf         # parallel edges give no axis
    return both.min(1)


def _holds(points, axes, joint, margin):
    """Whether a joint sits in a body part, so that the limb starting there hangs on it."""
    p, q = points @ axes.T, axes @ joint
    return bool(((q > p.min(0) - margin) & (q < p.max(0) + margin)).all())


def find_crossings(rig, r, data, meta):
    """Body parts that pass through each other. Parts that hang together, or already overlap in the rest pose, are skipped."""
    if f"hull{r}" not in data:          # samples of an older version
        return []
    found, scale = [], rig["height"] / 1.75
    names, hull, rest = rig["parts"], data[f"hull{r}"].astype(float), data[f"hullrest{r}"].astype(float)
    parent = dict(zip(rig["bones"], rig["parents"]))
    still, joint = [_axes(p) for p in rest], data[f"joint{r}"].astype(float)
    axes = [np.einsum("fij,kj->fki", _follow(rest[k], hull[:, k]), still[k]) for k in range(len(names))]
    centre = hull.mean(2)
    radius = np.linalg.norm(hull - centre[:, :, None], axis=3).max(2)
    for i, a in enumerate(names):
        for j in range(i + 1, len(names)):
            b = names[j]
            joined = parent[a] == b or parent[b] == a or _holds(rest[i], still[i], joint[j], 0.03 * scale) or _holds(rest[j], still[j], joint[i], 0.03 * scale)
            if joined or _depth(rest[None, i], rest[None, j], still[i][None], still[j][None])[0] > 0.01 * scale:
                continue
            near = np.flatnonzero(np.linalg.norm(centre[:, i] - centre[:, j], axis=1) < radius[:, i] + radius[:, j])
            if not len(near):
                continue
            deep = np.zeros(len(hull))
            deep[near] = _depth(hull[near, i], hull[near, j], axes[i][near], axes[j][near])
            groups = []
            for s, e in _runs(deep > CROSS * scale, 1):
                if groups and s - groups[-1][1] <= 5:
                    groups[-1][1] = e
                else:
                    groups.append([s, e])
            for s, e in groups:
                if e - s < 2:
                    continue
                f = s + int(deep[s:e + 1].argmax())
                found.append({"kind": "cross", "rig": rig["name"], "bone": a, "other": b, "bones": [a, b], "frame": f + meta["first"],
                              "start": s + meta["first"], "end": e + meta["first"], "value": round(float(deep[f]) * 100 * meta["unit"], 1),
                              "unit": "cm", "score": float(deep[f]) / (CROSS * scale),
                              "always": bool(e - s + 1 >= 0.95 * len(hull))})      # a resting pose, not a slip of the animation
    return found


def find_wrung(rig, r, data, meta):
    """Limbs whose two ends are turned against each other like a wrung towel."""
    found = []
    for j, bone in enumerate(rig.get("limbs", [])):
        turn = np.abs(data[f"wring{r}"][:, j])
        for a, b in _runs(turn > WRING, 2):
            f = a + int(turn[a:b + 1].argmax())
            found.append({"kind": "wring", "rig": rig["name"], "bone": bone, "bones": [bone], "frame": f + meta["first"], "start": a + meta["first"],
                          "end": b + meta["first"], "value": round(float(turn[f]), 1), "unit": "deg", "score": float(turn[f]) / WRING})
    return found


def detect(meta, data, pose=None, pose_rig=None):
    found, lead = [], leading_rig(meta, data, pose_rig) if pose else None
    for r, rig in enumerate(meta["rigs"]):
        on = data[f"on{r}"]
        items = find_pops(rig, data[f"rot{r}"], meta["first"]) + find_feet(rig, r, data, meta) + find_crossings(rig, r, data, meta) + find_wrung(rig, r, data, meta)
        if pose and r == lead:
            items += find_pose(meta, data, r, pose)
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
        x["low"] = x["kind"] in LOW_CONFIDENCE or x["hidden"] or x.get("always", False)
    found.sort(key=lambda x: (x["low"], x["kind"] != "swap", -x["score"]))      # exchanged limbs are wrong all the way, however few centimetres it makes
    for n, x in enumerate(found, 1):
        x["id"] = n
    return [{k: (v.item() if isinstance(v, np.generic) else v) for k, v in x.items()} for x in found]


def compare(new, old, slack=3):
    """Marks each finding as new, already there or worse than before; returns the old findings that are gone."""
    family = {"twist": "pop", "drag": "slide"}

    def same(a, b):
        return (family.get(a["kind"], a["kind"]) == family.get(b["kind"], b["kind"]) and a["rig"] == b["rig"]
                and (set(a["bones"]) == set(b["bones"]) if a["kind"] == "cross" else set(a["bones"]) & set(b["bones"])) and a["start"] <= b["end"] + slack and b["start"] <= a["end"] + slack)
    for x in new:
        before = [y for y in old if same(x, y)]
        x["status"] = "same" if before else "new"
        if before and all(x["score"] > WORSE * y["score"] for y in before):
            x["status"], x["before"] = "worse", max(before, key=lambda y: y["score"])["value"]
    return [y for y in old if not any(same(x, y) for x in new)]
