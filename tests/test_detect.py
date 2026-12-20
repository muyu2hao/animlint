import unittest

import numpy as np

from animlint.detect import compare, detect, find_pops

RIG = {"name": "r", "bones": ["a"], "parents": [None], "feet": [], "height": 1.75}


def about(axis, degrees):
    h = np.radians(np.asarray(degrees, float)) / 2
    q = np.zeros((len(h), 1, 4))
    q[:, 0, 0], q[:, 0, 1 + axis] = np.cos(h), np.sin(h)
    return q


class Pops(unittest.TestCase):
    def test_constant_fast_rotation_is_fine(self):
        self.assertEqual(find_pops(RIG, about(0, np.arange(40) * 25), 1), [])

    def test_quaternion_sign_flip_is_not_a_pop(self):
        q = about(0, np.arange(40) * 2)
        q[20:] *= -1
        self.assertEqual(find_pops(RIG, q, 1), [])

    def test_step_is_found_on_the_frame_after_the_jump(self):
        hit, = find_pops(RIG, about(0, np.where(np.arange(40) >= 20, 30, 0)), 1)
        self.assertEqual((hit["kind"], hit["frame"], hit["value"]), ("pop", 21, 30.0))

    def test_rotation_about_the_bone_is_low_confidence(self):
        hit, = find_pops(RIG, about(1, np.where(np.arange(40) >= 20, 30, 0)), 1)
        self.assertEqual(hit["kind"], "twist")


    def test_jump_on_the_first_or_last_frame(self):
        for angles, frame in (([0, 40, 40, 40, 40], 102), ([0, 0, 0, 0, 40], 105)):
            hit, = find_pops(RIG, about(0, angles), 101)
            self.assertEqual((hit["frame"], hit["value"]), (frame, 40.0))


class Feet(unittest.TestCase):
    def run_clip(self, frames, unit=1.0, size=1.0, on=True):
        """A foot that stays 5 % of a metre-sized unit inside a solid."""
        rig = {"name": "r", "bones": ["a"], "parents": [None], "feet": ["a"], "height": 1.75 * size}
        meta = {"first": 1, "last": frames, "unit": unit, "rigs": [rig], "solids": ["Box"]}
        still = np.zeros((frames, 1, 4))
        still[..., 0] = 1
        data = {"rot0": still, "pos0": np.zeros((frames, 1, 3)), "seen0": np.ones((frames, 1), bool), "on0": np.full((frames, 1), on),
                "sole0_0": np.zeros((frames, 4, 3)), "clear0_0": np.zeros((frames, 4)), "deep0_0": np.full((frames, 4), 0.05 * size),
                "solid0_0": np.zeros((frames, 4), int)}
        return detect(meta, data)

    def test_short_ranges_are_checked(self):
        for frames in (3, 4, 5):
            hit, = self.run_clip(frames)
            self.assertEqual((hit["kind"], hit["value"], hit["solid"]), ("clip", 5.0, "Box"))

    def test_centimetres_are_real_centimetres(self):
        hit, = self.run_clip(5, unit=0.01, size=100 / 1.75)       # 100 units of 1 cm tall
        self.assertEqual(hit["value"], round(5 / 1.75, 1))

    def test_switched_off_characters_are_ignored(self):
        self.assertEqual(self.run_clip(5, on=False), [])


class Compare(unittest.TestCase):
    def item(self, start, bone="a", kind="pop"):
        return {"kind": kind, "rig": "r", "bones": [bone], "start": start, "end": start}

    def test_new_same_and_gone(self):
        new, old = [self.item(10), self.item(50)], [self.item(12), self.item(90)]
        gone = compare(new, old)
        self.assertEqual([x["status"] for x in new], ["same", "new"])
        self.assertEqual(gone, [old[1]])


if __name__ == "__main__":
    unittest.main()
