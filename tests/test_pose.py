import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))
from animlint import pose, report
from animlint.detect import detect

N = 60
BONES = ["forearm.L", "forearm.R", "shin.L", "shin.R", "spine"]
HEAD = {"forearm.L": (0.3, 1.2), "forearm.R": (-0.3, 1.2), "shin.L": (0.15, 0.5), "shin.R": (-0.15, 0.5), "spine": (0, 1)}
TAIL = {"forearm.L": (0.45, 1.0), "forearm.R": (-0.45, 1.0), "shin.L": (0.2, 0.1), "shin.R": (-0.2, 0.1), "spine": (0, 1.5)}


def scene(half=False):
    """A person seen from the front by a camera at 1 m = 100 px. `half`: the bones stop halfway, as in split Rigify limbs."""
    ends = np.array([[HEAD[b], TAIL[b]] for b in BONES], float)
    full = ends.copy()
    if half:
        ends[:, 1] = ends.mean(1)
    walk = np.linspace(0, 0.5, N)[:, None, None]
    def world(p):
        q = np.repeat(p[None], N, 0)
        return np.stack([q[..., 0] + walk, np.zeros(q.shape[:-1]), q[..., 1]], -1)
    ends, full = world(ends), world(full)
    camera = np.array([[1, 0, 0, 0], [0, 0, -1, -5], [0, 1, 0, 1], [0, 0, 0, 1.0]])
    rig = {"name": "Hero", "bones": BONES, "parents": [None] * 5, "feet": [], "height": 1.75, "parts": [], "limbs": []}
    meta = {"start": 1, "first": 1, "last": N, "unit": 1.0, "fps": 30, "res": [400, 300], "solids": [], "rigs": [rig],
            "cameras": [{"type": "ORTHO", "lens": 50, "sensor": 36, "sensor_height": 24, "fit": "AUTO", "shift": [0, 0], "ortho": 4.0, "panorama": None, "poly": []}]}
    data = {"camera": np.repeat(camera[None], N, 0), "lens": np.zeros(N, int), "ends0": ends, "pos0": ends.mean(2),
            "rot0": np.tile([1.0, 0, 0, 0], (N, 5, 1)), "seen0": np.ones((N, 5), bool), "on0": np.ones((N, 5), bool)}
    xy = np.full((N, 17, 2), 0.5)
    for (joint, side), (bone, end) in pose.joints_of(rig).items():
        p = full[:, BONES.index(bone), end]
        xy[:, pose.JOINTS[joint][side]] = np.c_[(p[:, 0] * 100 + 200) / 400, (150 - (p[:, 2] - 1) * 100) / 300]
    return meta, data, {"xy": xy, "sure": np.ones((N, 17))}


class Pose(unittest.TestCase):
    def test_a_faithful_animation_is_clean(self):
        for half in (False, True):
            self.assertEqual(detect(*scene(half)[:2], scene(half)[2]), [])

    def test_without_a_reference_pose_nothing_is_compared(self):
        meta, data, p = scene()
        p["xy"][:] = 0
        self.assertEqual(detect(meta, data), [])

    def test_exchanged_legs(self):
        meta, data, p = scene()
        p["xy"][20:35, [13, 14, 15, 16]] = p["xy"][20:35, [14, 13, 16, 15]]
        found = detect(meta, data, p)
        self.assertEqual([(x["kind"], x["limb"], x["start"], x["end"]) for x in found], [("swap", "leg", 21, 35)])
        self.assertAlmostEqual(found[0]["value"], 35, delta=1)      # knees are 30 cm apart, ankles 40
        p["xy"][45:55, 7, 0] += 0.25            # a joint that is further off does not push it down the list
        self.assertEqual([x["kind"] for x in detect(meta, data, p)], ["swap", "off"])

    def test_a_joint_that_leaves_the_reference(self):
        meta, data, p = scene()
        p["xy"][10:20, 7, 0] += 0.075           # the left elbow, 30 cm to the side
        found = detect(meta, data, p)
        self.assertEqual([(x["kind"], x["joint"], x["side"], x["start"], x["end"]) for x in found], [("off", "elbow", 0, 11, 20)])
        self.assertAlmostEqual(found[0]["value"], 30, delta=0.2)
        here, there = found[0]["spot"]["15"]
        self.assertAlmostEqual((there[0] - here[0]) * 4, 0.3, places=3)

    def test_unsure_and_short_readings_are_ignored(self):
        meta, data, p = scene()
        p["xy"][10:20, 7, 0] += 0.075
        p["sure"][10:20, 7] = 0.3
        p["xy"][30:32, 14, 0] += 0.2
        self.assertEqual(detect(meta, data, p), [])

    def test_the_largest_character_leads(self):
        meta, data, p = scene()
        meta["rigs"].insert(0, {**meta["rigs"][0], "name": "Child", "height": 0.9})
        for k in ("ends", "pos", "rot", "seen", "on"):
            data[k + "1"] = data[k + "0"]
        self.assertEqual(pose.leading_rig(meta, data), 1)
        self.assertEqual(pose.leading_rig(meta, data, "Child"), 0)
        self.assertRaises(RuntimeError, pose.leading_rig, meta, data, "Nobody")

    def test_split_limbs(self):
        rig = {"bones": ["DEF-shin.L", "DEF-shin.L.001", "DEF-forearm.R"], "parents": [None, "DEF-shin.L", None]}
        self.assertEqual(pose.joints_of(rig), {("knee", 0): ("DEF-shin.L", 0), ("ankle", 0): ("DEF-shin.L.001", 1),
                                               ("elbow", 1): ("DEF-forearm.R", 0), ("wrist", 1): ("DEF-forearm.R", 1)})

    def test_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path, (_, _, p) = Path(tmp) / "pose.npz", scene()
            pose.save_pose(path, p, {"video": "a.mp4"})
            back = pose.load_pose(path)
            self.assertEqual(back["source"], {"video": "a.mp4"})
            np.testing.assert_allclose(back["xy"], p["xy"], atol=1e-6)
            path.write_bytes(b"no")
            self.assertRaises(RuntimeError, pose.load_pose, path)

    def test_report(self):
        meta, data, p = scene()
        p["xy"][20:35, [13, 14, 15, 16]] = p["xy"][20:35, [14, 13, 16, 15]]
        p["xy"][45:55, 7, 0] += 0.075
        items = detect(meta, data, p)
        for x in items:
            x["frames"] = [x["frame"]]
        with tempfile.TemporaryDirectory() as tmp:
            for lang, words in (("zh", ("双腿", "左右可能做反", "左肘", "偏离原片", "自动识别")), ("en", ("Both legs", "Left elbow", "recognised automatically"))):
                page = Path(tmp) / f"{lang}.html"
                report.write(page, "a.blend", items, [], meta, lang, True, True, True)
                for word in words:
                    self.assertIn(word, page.read_text(encoding="utf-8"))


class Reading(unittest.TestCase):
    def test_crop_turn_and_mirror(self):
        """A stand-in model that finds 17 coloured dots; the reader has to bring them back to image pixels."""
        from PIL import Image
        spots = np.c_[np.linspace(60, 140, 17), 50 + (np.arange(17) * 37 % 100)]
        im = np.zeros((200, 200, 3), np.uint8)
        for k, (x, y) in enumerate(spots.astype(int)):
            im[y - 3:y + 4, x - 3:x + 4] = (40 + 12 * k, 255, 0)

        class Session:
            def __init__(self, *a, **k):
                self.calls = 0

            def get_inputs(self):
                return [types.SimpleNamespace(name="x", shape=[1, 3, 256, 192])]

            def get_outputs(self):
                return [0, 0]

            def run(self, _, feed):
                x = feed["x"][0] * np.array([58.395, 57.12, 57.375])[:, None, None] + np.array([123.675, 116.28, 103.53])[:, None, None]
                self.calls += 1
                sx, sy = np.zeros((1, 17, 384)), np.zeros((1, 17, 512))
                for k in range(17):
                    # the mirrored image holds the left joints where a model would call them right
                    want = 40 + 12 * (pose.MIRROR[k] if self.calls % 2 == 0 else k)
                    v, u = np.nonzero((np.abs(x[0] - want) < 5) & (x[1] > 250))
                    if len(u):
                        sx[0, k, int(round(np.median(u) * 2))] = sy[0, k, int(round(np.median(v) * 2))] = 0.9
                return sx, sy
        with mock.patch.dict(sys.modules, onnxruntime=types.SimpleNamespace(InferenceSession=Session, get_available_providers=list)):
            net = pose.Reader("model.onnx")
            for turn in (0.0, 0.6, np.pi):
                p, sure = net(Image.fromarray(im), np.array([100.0, 100.0]), np.array([150.0, 150.0]), turn)
                self.assertGreater((sure > 0.5).sum(), 14)
                self.assertLess(np.linalg.norm(p - spots, axis=1)[sure > 0.5].max(), 2.0)


if __name__ == "__main__":
    unittest.main()
