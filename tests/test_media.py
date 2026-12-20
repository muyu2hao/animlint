import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from animlint.media import grab, project


class Projection(unittest.TestCase):
    CAMERA = {"type": "PERSP", "lens": 50, "sensor": 36, "sensor_height": 24, "fit": "AUTO", "shift": [0, 0]}

    def test_point_ahead_is_centred_and_edge_is_at_the_edge(self):
        uv = project(self.CAMERA, [1920, 1080], np.eye(4), np.array([[0, 0, -10], [3.6, 0, -10], [0, 0, 5]]))
        np.testing.assert_allclose(uv[:2], [[0.5, 0.5], [1.0, 0.5]], atol=1e-9)
        self.assertTrue(np.isnan(uv[2]).all())      # behind the camera


@unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not found")
class Grab(unittest.TestCase):
    def test_many_frames_keep_their_numbers(self):
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / "v.mkv"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=size=64x64:rate=30:duration=7", "-vf", "geq=lum='20+N':cb=128:cr=128",
                            "-c:v", "ffv1", "-pix_fmt", "yuv420p", str(video)], check=True)
            want = list(range(0, 200, 1))
            got = grab(video, want + [5000], Path(tmp) / "f")
            self.assertEqual(sorted(got), want)
            for n in (0, 39, 40, 41, 133, 199):
                with Image.open(got[n]) as im:
                    luma = np.asarray(im.convert("YCbCr"))[..., 0].mean()
                self.assertAlmostEqual(luma, (20 + n - 16) * 255 / 219, delta=1.6)
            with self.assertRaises(RuntimeError):
                grab(video, [5000], Path(tmp) / "g")


if __name__ == "__main__":
    unittest.main()
