"""Compares the animation with the person in the reference video, joint by joint.

The person is read with an RTMPose model in ONNX form. No person detector is needed: the scene camera already tells where the character is."""
import json
import subprocess
from pathlib import Path

import numpy as np

from .media import probe, project
from .names import readable

OFF = 0.20          # metres a joint may be away from the reference, as seen by the camera, for a 1.75 m person
OFF_RUN = 4         # frames it must last
SWAP = 0.12         # metres both limbs must be off before left and right are tried the other way round
SWAP_RUN = 6
SURE = 0.5          # confidence below which a joint of the reference is ignored
MIRROR = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
# joint: (left, right index in the COCO order, limb, bone that carries it, which end)
JOINTS = {"elbow": (7, 8, "arm", "forearm", 0), "wrist": (9, 10, "arm", "forearm", 1), "knee": (13, 14, "leg", "shin", 0), "ankle": (15, 16, "leg", "shin", 1)}


def _runs(mask, shortest, gap):
    runs = []
    for i in np.flatnonzero(mask):
        if runs and i - runs[-1][1] <= gap + 1:
            runs[-1][1] = int(i)
        else:
            runs.append([int(i), int(i)])
    return [(a, b) for a, b in runs if b - a + 1 >= shortest]


def joints_of(rig):
    """{(joint, side): (bone, end)}; side is 0 for left. A limb split into several bones starts at the first and ends at the last."""
    found = {}
    parent = dict(zip(rig["bones"], rig["parents"]))
    for joint, (_, _, _, part, end) in JOINTS.items():
        for side, word in enumerate(("Left ", "Right ")):
            same = [b for b in rig["bones"] if readable(b, "en") == word + part]
            if end:
                same = [b for b in same if not any(parent[c] == b for c in same)]
            else:
                same = [b for b in same if parent[b] not in same]
            if len(same) == 1:
                found[joint, side] = same[0], end
    return found


def scale_of(meta, data, i, points):
    """Image positions in pixels of the scene, and how many pixels one metre takes at the character."""
    k = data["lens"][i]
    if k < 0:
        return None
    centre, matrix = np.mean(points, 0), data["camera"][i]
    step = 0.1 / meta["unit"]
    up = matrix[:3, 1] / np.linalg.norm(matrix[:3, 1])
    uv = project(meta["cameras"][k], meta["res"], matrix, np.vstack([points, centre, centre + up * step]))
    if uv is None:
        return None
    uv = uv * meta["res"]
    return uv[:-2], np.linalg.norm(uv[-1] - uv[-2]) * 10


def leading_rig(meta, data, name=None):
    """The character the reference is compared with: the named one, or the one that is largest in the picture."""
    if name:
        for r, rig in enumerate(meta["rigs"]):
            if rig["name"] == name:
                return r
        raise RuntimeError(f"--pose-rig: no character is called {name}. There are: " + ", ".join(g["name"] for g in meta["rigs"]))
    best, size = None, 0
    for r, rig in enumerate(meta["rigs"]):
        if f"ends{r}" not in data or not joints_of(rig):
            continue
        total = 0
        for i in range(0, len(data["lens"]), max(1, len(data["lens"]) // 40)):
            got = scale_of(meta, data, i, data[f"pos{r}"][i])
            if got and np.isfinite(got[0]).all() and ((got[0] > 0) & (got[0] < meta["res"])).all(1).any() and data[f"on{r}"][i].any():
                total += got[1] * rig["height"] * meta["unit"]
        if total > size:
            best, size = r, total
    return best


def measure(meta, data, r, pose):
    """Image distance in metres between every joint of the animation and of the reference: straight, and with left and right exchanged."""
    rig, places = meta["rigs"][r], None
    places = joints_of(rig)
    n = len(data["lens"])
    seat = {key: rig["bones"].index(b) for key, (b, _) in places.items()}
    reach = np.arange(0.5, 2.45, 0.1)          # the ankle may lie before the end of the bone (foot included) or past it (only half of a split shin moves the mesh)
    want, sure = np.full((n, 17, 2), np.nan), np.zeros((n, 17))
    m = min(n, len(pose["xy"]))
    want[:m], sure[:m] = pose["xy"][:m] * meta["res"], pose["sure"][:m]
    spots, per_metre = {k: np.full((n, len(reach) if JOINTS[k[0]][4] else 1, 2), np.nan) for k in places}, np.full(n, np.nan)
    for i in range(n):
        points, cut = [], []
        for key in places:
            head, tail = data[f"ends{r}"][i, seat[key]].astype(float)
            points.append(head + np.outer(reach, tail - head) if JOINTS[key[0]][4] else head[None])
            cut.append(len(points[-1]))
        got = scale_of(meta, data, i, np.vstack(points)) if points else None
        if got:
            per_metre[i] = got[1]
            for key, part in zip(places, np.split(got[0], np.cumsum(cut)[:-1])):
                spots[key][i] = part
    straight, crossed, at = {}, {}, {}
    for joint in JOINTS:
        pair = [(joint, s) for s in (0, 1) if (joint, s) in places]
        if not pair:
            continue
        ids = JOINTS[joint][:2]
        far = [np.where(sure[:, ids[s], None] > SURE, np.linalg.norm(spots[k] - want[:, ids[s], None], axis=2), np.nan) / per_metre[:, None] for k in pair for s in (k[1],)]
        used = np.vstack(far)
        used = used[np.isfinite(used).all(1)]
        best = int(np.median(used, 0).argmin()) if len(used) else 0
        for k, d in zip(pair, far):
            straight[k], at[k] = d[:, best], spots[k][:, best]
            other = ids[1 - k[1]]
            crossed[k] = np.where(sure[:, other] > SURE, np.linalg.norm(at[k] - want[:, other], axis=1), np.nan) / per_metre
    return places, straight, crossed, at


def find_pose(meta, data, r, pose):
    """Joints that leave the reference, and limbs whose left and right are exchanged."""
    if f"ends{r}" not in data:
        return []
    rig = meta["rigs"][r]
    places, straight, crossed, at = measure(meta, data, r, pose)
    found, tall, first = [], rig["height"] * meta["unit"] / 1.75, meta["first"]
    n = len(data["lens"])
    exchanged = {"arm": np.zeros(n, bool), "leg": np.zeros(n, bool)}

    def add(kind, a, b, f, far, limit, bones, joint, side, **more):
        spot, ref = at[joint, side][a:b + 1], pose["xy"][a:b + 1, JOINTS[joint][side]]
        found.append({"kind": kind, "rig": rig["name"], "bone": bones[0], "bones": bones, "frame": f + first, "start": a + first, "end": b + first,
                      "value": round(float(far) * 100, 1), "unit": "cm", "score": float(far) / limit, "joint": joint, "side": side,
                      "spot": {str(a + first + i): [[round(float(v), 4) for v in p / meta["res"]], [round(float(v), 4) for v in q]]
                               for i, (p, q) in enumerate(zip(spot, ref)) if np.isfinite(p).all() and np.isfinite(q).all()}, **more})

    for limb, one in (("leg", "knee"), ("arm", "elbow")):
        keys = [k for k in places if JOINTS[k[0]][2] == limb]
        if len(keys) < 4:
            continue
        d, x = np.array([straight[k] for k in keys]), np.array([crossed[k] for k in keys])
        good = np.isfinite(d) & np.isfinite(x)
        count = np.maximum(good.sum(0), 1)
        d, x = np.where(good, d, 0).sum(0) / count, np.where(good, x, 0).sum(0) / count
        for a, b in _runs((good.sum(0) >= 3) & (d > SWAP * tall) & (x < d / 2), SWAP_RUN, 8):
            exchanged[limb][max(0, a - 3):b + 4] = True
            f = a + int((d[a:b + 1] - x[a:b + 1]).argmax())
            add("swap", a, b, f, d[f], SWAP * tall, [places[one, 0][0], places[one, 1][0]], one, 0, other=places[one, 1][0], limb=limb)
    for limb in ("leg", "arm"):
        for side in (0, 1):
            keys = [k for k in places if JOINTS[k[0]][2] == limb and k[1] == side]
            if not keys:
                continue
            far = np.nan_to_num(np.array([straight[k] for k in keys]))
            far[:, exchanged[limb]] = 0
            spans = sorted(s for row in far for s in _runs(row > OFF * tall, OFF_RUN, 3))
            merged = []
            for a, b in spans:          # knee and ankle of one leg make one entry
                if merged and a <= merged[-1][1] + 4:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            for a, b in merged:
                k, f = np.unravel_index(far[:, a:b + 1].argmax(), far[:, a:b + 1].shape)
                add("off", a, b, a + int(f), far[k, a + f], OFF * tall, [places[keys[k]][0]], *keys[k])
    return found


def load_pose(path):
    try:
        with np.load(path) as z:
            return {"xy": z["xy"].astype(float), "sure": z["sure"].astype(float), "source": json.loads(str(z["source"]))}
    except (KeyError, ValueError, OSError) as e:
        raise RuntimeError(f"{path} is not an animlint pose file") from e


class Reader:
    """RTMPose (SimCC) on one crop at a time."""

    def __init__(self, model):
        try:
            import onnxruntime
        except ImportError as e:
            raise RuntimeError("--pose-model needs onnxruntime: pip install onnxruntime") from e
        try:
            self.net = onnxruntime.InferenceSession(str(model), providers=onnxruntime.get_available_providers())
        except Exception as e:
            raise RuntimeError(f"could not open the pose model {model}: {e}") from e
        self.name = self.net.get_inputs()[0].name
        shape = self.net.get_inputs()[0].shape
        if len(shape) != 4 or not all(isinstance(v, int) for v in shape[2:]) or len(self.net.get_outputs()) != 2:
            raise RuntimeError(f"{model} is not an RTMPose model with SimCC outputs")
        self.h, self.w = shape[2:]

    def __call__(self, image, centre, size, turn):
        """Joints in image pixels and their confidence. `turn` rotates the crop, so that the person stands upright in it."""
        from PIL import Image
        size = max(size[0], size[1] * self.w / self.h) / self.w
        c, s = np.cos(turn) * size, np.sin(turn) * size
        ahead = np.array([[c, -s], [s, c]])
        shift = centre - ahead @ [self.w / 2, self.h / 2]
        tile = image.transform((self.w, self.h), Image.Transform.AFFINE, (*ahead[0], shift[0], *ahead[1], shift[1]), Image.Resampling.BILINEAR)
        x = ((np.asarray(tile, np.float32) - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]).astype(np.float32).transpose(2, 0, 1)

        def decode(sx, sy):
            return np.c_[sx[0].argmax(1) * self.w / sx.shape[2], sy[0].argmax(1) * self.h / sy.shape[2]][:17], np.minimum(sx[0].max(1), sy[0].max(1))[:17]
        p, a = decode(*self.net.run(None, {self.name: x[None]}))
        q, b = decode(*self.net.run(None, {self.name: x[None, :, :, ::-1].copy()}))        # mirrored: a second opinion on left and right
        q, b = q[MIRROR], b[MIRROR]
        q[:, 0] = self.w - 1 - q[:, 0]
        apart = np.linalg.norm(p - q, axis=1) > 0.06 * np.ptp(p[5:], axis=0).max()
        return p @ ahead.T + shift, np.where(apart, 0, np.minimum(a, b))


def read_video(model, video, meta, data, r, offset=0, progress=None):
    """The person of the reference on every checked frame."""
    from PIL import Image
    net, info, rig = Reader(model), probe(video), meta["rigs"][r]
    w, h = info["size"]
    n, skip = len(data["lens"]), meta["first"] - meta["start"] + offset
    lead = max(skip, 0)
    cmd = ["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"select=gte(n\\,{lead})", "-fps_mode", "passthrough", "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    xy, sure = np.full((n, 17, 2), np.nan), np.zeros((n, 17))
    names = [readable(b, "en") for b in rig["bones"]]
    top = [i for i, b in enumerate(names) if b in ("Head", "Neck")] or [i for i, b in enumerate(names) if b == "Torso"]
    low = [i for i, b in enumerate(names) if b.endswith("thigh")]
    before = None
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as run:
        for i in range(max(-skip, 0), n):
            raw = run.stdout.read(w * h * 3)
            if len(raw) < w * h * 3:
                break
            if progress:
                progress(i, n)
            got = scale_of(meta, data, i, data[f"pos{r}"][i])
            uv = got[0] / meta["res"] * [w, h] if got else np.empty((0, 2))
            known = uv[np.isfinite(uv).all(1)]
            if before is None and not len(known):
                continue
            image, turns = Image.frombuffer("RGB", (w, h), raw), [0.0]
            if len(known) == len(uv) and top and low:
                d = uv[top].mean(0) - uv[low].mean(0)
                lean = np.arctan2(d[0], -d[1])
                if abs(lean) > np.radians(50):          # upside down or lying: the model reads upright people best
                    turns.append(lean)
            options, near = [], before is not None and (not len(known) or np.linalg.norm(before.mean(0) - known.mean(0)) < np.ptp(known, axis=0).max())
            for box, pad in ((before, 1.35), (known, 1.6)):       # where the person was a moment ago, then where the animation has it
                if box is None or not len(box) or (options and near and max(o[1][5:].mean() for o in options) > 0.6):
                    continue
                lo, hi = box.min(0), box.max(0)
                for turn in turns:
                    side = (hi - lo) * pad if turn == 0 else np.repeat((hi - lo).max() * pad, 2)
                    options.append(net(image, (lo + hi) / 2, np.maximum(side, 16), turn))
            p, c = max(options, key=lambda o: o[1][5:].mean())
            xy[i], sure[i] = p / [w, h], np.minimum(c, 1)
            before = p[c > 0.35] if (c > 0.35).sum() >= 8 else None
        run.stdout.close()
        run.kill()
    if not sure.any():
        raise RuntimeError(f"no person could be read in {video}")
    return {"xy": xy, "sure": sure}


def key_of(video, meta, offset):
    """What a stored pose file belongs to."""
    stat = Path(video).stat()
    return {"video": Path(video).name, "bytes": stat.st_size, "offset": offset, "start": meta["start"], "first": meta["first"], "last": meta["last"]}


def save_pose(path, pose, source):
    np.savez_compressed(path, xy=pose["xy"].astype(np.float32), sure=pose["sure"].astype(np.float32), source=json.dumps(source))
