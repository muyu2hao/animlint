"""End to end, with Blender. Skipped when Blender is not installed."""
import hashlib
import json
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from animlint.cli import find_blender, main
from animlint.media import HEAD, TILE

try:
    BLENDER = find_blender(None)
except SystemExit:
    BLENDER = None


@unittest.skipUnless(BLENDER, "Blender not found")
class Walk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        script = Path(__file__).with_name("make_walk.py")

        def build(mode):
            subprocess.run([BLENDER, "-b", "--factory-startup", "--python-exit-code", "1", "--python", str(script), "--",
                            str(cls.dir / f"{mode}.blend"), mode], check=True, capture_output=True)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(build, ("clean", "broken")))
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i", "color=size=640x360:rate=30:duration=4",
                        "-vf", "geq=lum='20+N':cb=128:cr=128", "-crf", "1", str(cls.dir / "ref.mp4")], check=True)
        cls.before = hashlib.sha256((cls.dir / "broken.blend").read_bytes()).hexdigest()
        with ThreadPoolExecutor(2) as pool:
            a = pool.submit(main, [str(cls.dir / "clean.blend"), "--out", str(cls.dir / "c"), "--strict"])
            b = pool.submit(main, [str(cls.dir / "broken.blend"), "--ref", str(cls.dir / "ref.mp4"), "--baseline", str(cls.dir / "clean.blend"),
                                   "--out", str(cls.dir / "b"), "--strict"])
            cls.codes = a.result(), b.result()
        cls.clean, cls.broken = (json.loads((cls.dir / d / "findings.json").read_text(encoding="utf-8"))["findings"] for d in "cb")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def only(self, kind):
        found = [x for x in self.broken if x["kind"] == kind]
        self.assertEqual(len(found), 1, self.broken)
        return found[0]

    def test_clean_walk_has_no_findings(self):
        self.assertEqual(self.clean, [])
        self.assertEqual(self.codes, (0, 2))

    def test_bad_key(self):
        x = self.only("pop")
        self.assertEqual(x["bone"], "Arm_R")
        self.assertIn(x["frame"], (40, 41))

    def test_slide(self):
        x = self.only("slide")
        self.assertEqual(x["bone"], "Foot_L")
        self.assertAlmostEqual(x["value"], 15, delta=0.5)

    def test_foot_inside_crate(self):
        x = self.only("clip")
        self.assertEqual((x["bone"], x["solid"]), ("Foot_R", "Crate"))

    def test_arm_through_arm(self):
        x = self.only("cross")
        self.assertEqual({x["bone"], x["other"]}, {"Arm_L", "Arm_R"})
        self.assertTrue(50 < x["start"] <= x["frame"] <= x["end"] < 80)
        self.assertAlmostEqual(x["value"], 8, delta=1)              # the arms are 8 cm thick

    def test_wrung_arm(self):
        x = self.only("wring")
        self.assertEqual(x["bone"], "Arm_L")
        self.assertAlmostEqual(x["value"], 100, delta=12)
        self.assertTrue(5 < x["start"] and x["end"] < 30)

    def test_twist_is_low_confidence(self):
        self.assertEqual(self.only("twist")["frame"], 85)
        self.assertEqual(self.broken[-1]["kind"], "twist")

    def test_everything_is_new_and_pictured(self):
        self.assertEqual({x["status"] for x in self.broken}, {"new"})
        for x in self.broken:
            self.assertGreater((self.dir / "b" / x["image"]).stat().st_size, 5000)

    def test_reference_lines_up_when_only_a_range_is_checked(self):
        out = self.dir / "range"
        main([str(self.dir / "broken.blend"), "--ref", str(self.dir / "ref.mp4"), "--frames", "55-78", "--out", str(out)])
        x, = [x for x in json.loads((out / "findings.json").read_text(encoding="utf-8"))["findings"] if x["kind"] == "slide"]
        with Image.open(out / x["image"]) as im:
            for c, f in enumerate(x["frames"]):
                luma = im.convert("L").getpixel((c * (TILE + 4) + 60, HEAD + 60))
                self.assertAlmostEqual(luma, (20 + f - 1 - 16) * 255 / 219, delta=2.5, msg=f"frame {f}")

    def test_clips_only_for_the_main_list(self):
        for x in self.broken:
            self.assertEqual("sheet" in x, not x["low"])
            if "sheet" in x:
                self.assertTrue(x["start"] in x["clip"] and x["end"] in x["clip"])

    def test_camera_switch_is_followed(self):
        with np.load(self.dir / "b" / "samples.npz") as z:
            lens, cams = z["lens"], json.loads(str(z["meta"]))["cameras"]
        self.assertEqual([cams[lens[f - 1]]["lens"] for f in (79, 80)], [50, 85])

    def test_baseline_in_the_output_folder_survives(self):
        out = self.dir / "again"
        main([str(self.dir / "clean.blend"), "--out", str(out)])
        main([str(self.dir / "broken.blend"), "--baseline", str(out / "samples.npz"), "--out", str(out)])
        found = json.loads((out / "findings.json").read_text(encoding="utf-8"))["findings"]
        self.assertEqual({x["status"] for x in found}, {"new"})

    def test_unknown_foot_bone_is_an_error(self):
        self.assertEqual(main([str(self.dir / "clean.blend"), "--feet", "foot_ik.L", "--out", str(self.dir / "f")]), 1)

    def test_bones_are_sampled_at_both_ends(self):
        with np.load(self.dir / "c" / "samples.npz") as z:
            bones, ends = json.loads(str(z["meta"]))["rigs"][0]["bones"], z["ends0"]
        length = np.linalg.norm(ends[:, bones.index("Body"), 1] - ends[:, bones.index("Body"), 0], axis=1)
        np.testing.assert_allclose(length, 0.85, atol=1e-4)

    def test_pose_needs_elbows_or_knees(self):
        """The walker has one bone per limb, so there is nothing to compare; that must be said, not passed over."""
        pose = self.dir / "pose.npz"
        np.savez(pose, xy=np.zeros((9, 17, 2)), sure=np.ones((9, 17)), source="{}")
        self.assertEqual(main([str(self.dir / "clean.blend"), "--ref", str(self.dir / "ref.mp4"), "--pose", str(pose), "--out", str(self.dir / "p")]), 1)

    def test_blend_is_untouched(self):
        self.assertEqual(hashlib.sha256((self.dir / "broken.blend").read_bytes()).hexdigest(), self.before)


if __name__ == "__main__":
    unittest.main()
