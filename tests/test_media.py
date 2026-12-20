import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from animlint.media import CLIP_MAX, clip_frames, grab, project


class Projection(unittest.TestCase):
    CAMERA = {"type": "PERSP", "lens": 50, "sensor": 36, "sensor_height": 24, "fit": "AUTO", "shift": [0, 0]}

    def test_point_ahead_is_centred_and_edge_is_at_the_edge(self):
        uv = project(self.CAMERA, [1920, 1080], np.eye(4), np.array([[0, 0, -10], [3.6, 0, -10], [0, 0, 5]]))
        np.testing.assert_allclose(uv[:2], [[0.5, 0.5], [1.0, 0.5]], atol=1e-9)
        self.assertTrue(np.isnan(uv[2]).all())      # behind the camera


    def test_vertical_shift_of_panoramic_cameras(self):
        fisheye = {**self.CAMERA, "type": "PANO", "panorama": "FISHEYE_LENS_POLYNOMIAL", "poly": [0, -0.05, 0, 0, 0], "shift": [0, 0.1]}
        for cam, y in ((fisheye, 0.5 + 0.1), ({**self.CAMERA, "shift": [0, 0.1]}, 0.5 + 0.1 * 1920 / 1080)):
            uv = project(cam, [1920, 1080], np.eye(4), np.array([[0, 0, -10.0]]))
            np.testing.assert_allclose(uv[0], [0.5, y], atol=1e-6)


class Clips(unittest.TestCase):
    def test_clip_surrounds_the_problem_and_stays_in_range(self):
        self.assertEqual(clip_frames({"kind": "pop", "start": 5, "end": 6, "frame": 5}, 1, 12), list(range(1, 13)))
        long = clip_frames({"kind": "slide", "start": 100, "end": 300, "frame": 290}, 1, 900)
        self.assertEqual(len(long), CLIP_MAX)
        self.assertIn(290, long)


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not found")
class Grab(unittest.TestCase):
    def test_many_frames_keep_their_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "v.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:rate=30:duration=7", "-vf", "geq=lum='20+N':cb=128:cr=128",
                            "-c:v", "ffv1", "-pix_fmt", "yuv420p", str(video)], check=True)
            want = [n for n in range(200) if n % 2 or n > 150]      # more separate pieces than one ffmpeg call takes
            got = grab(video, want + [5000], Path(tmp) / "f")
            self.assertEqual(sorted(got), want)
            for n in (1, 79, 81, 83, 133, 151, 152, 199):
                with Image.open(got[n]) as im:
                    luma = np.asarray(im.convert("YCbCr"))[..., 0].mean()
                self.assertAlmostEqual(luma, (20 + n - 16) * 255 / 219, delta=1.6)
            with self.assertRaises(RuntimeError):
                grab(video, [5000], Path(tmp) / "g")


if __name__ == "__main__":
    unittest.main()
