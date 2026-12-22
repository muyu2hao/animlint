import unittest

import numpy as np

from animlint.detect import compare, detect, find_crossings, find_feet, find_pops, find_wrung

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
    def run_clip(self, frames, unit=1.0, size=1.0, on=True, seen=True):
        """A foot that stays 5 % of a metre-sized unit inside a solid."""
        rig = {"name": "r", "bones": ["a"], "parents": [None], "feet": ["a"], "height": 1.75 * size}
        meta = {"first": 1, "last": frames, "unit": unit, "rigs": [rig], "solids": ["Box"]}
        still = np.zeros((frames, 1, 4))
        still[..., 0] = 1
        data = {"rot0": still, "pos0": np.zeros((frames, 1, 3)), "seen0": np.full((frames, 1), seen), "on0": np.full((frames, 1), on),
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

    def test_out_of_sight_is_low_priority(self):
        self.assertEqual([self.run_clip(5, seen=s)[0]["low"] for s in (True, False)], [False, True])

    def test_one_visible_bone_keeps_the_pop_in_the_main_list(self):
        rig = {"name": "r", "bones": ["a", "b"], "parents": [None, None], "feet": [], "height": 1.75}
        turn = np.arange(20) >= 10
        rot = np.concatenate([about(0, np.where(turn, 45, 0)), about(0, np.where(turn, 30, 0))], 1)
        for seen, low in (([False, True], False), ([False, False], True)):
            data = {"rot0": rot, "pos0": np.zeros((20, 2, 3)), "on0": np.ones((20, 2), bool), "seen0": np.tile(seen, (20, 1))}
            hit, = detect({"first": 1, "last": 20, "unit": 1, "rigs": [rig], "solids": []}, data)
            self.assertEqual((hit["bone"], hit["low"]), ("a", low))

    def test_switched_off_characters_are_ignored(self):
        self.assertEqual(self.run_clip(5, on=False), [])


CUBE = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)] * 4, float)[:26]


class Bodies(unittest.TestCase):
    """Two bars of 10 x 10 x 40 cm, 30 cm apart at rest. The second one moves."""
    def cross(self, move, parents=(None, None), angle=0.0, joint=(0.3, 0, 0.2)):
        rest = np.stack([CUBE * (0.05, 0.05, 0.2), CUBE * (0.05, 0.05, 0.2) + (0.3, 0, 0)])
        c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
        hull = np.stack([np.stack([rest[0], (rest[1] - (0.3, 0, 0)) @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + (x, 0, 0)]) for x in move])
        rig = {"name": "r", "bones": ["a", "b"], "parents": list(parents), "parts": ["a", "b"], "height": 1.75}
        return find_crossings(rig, 0, {"hull0": hull, "hullrest0": rest, "joint0": np.array([(0, 0, 0.2), joint])}, {"first": 1, "unit": 1.0})

    def test_depth_and_range(self):
        hit, = self.cross([0.3] * 5 + [0.04, 0.03, 0.03, 0.04] + [0.3] * 5)
        self.assertEqual((hit["value"], hit["start"], hit["end"], hit["other"]), (7.0, 6, 9, "b"))

    def test_touching_is_fine(self):
        self.assertEqual(self.cross([0.1] * 10), [])
        self.assertEqual(self.cross([0.06] * 10), [])

    def test_rotated_bars_that_only_look_close(self):
        self.assertEqual(self.cross([0.13] * 10, angle=45), [])            # bounding boxes overlap, the bars do not

    def test_connected_parts_are_skipped(self):
        self.assertEqual(self.cross([0.03] * 10, parents=(None, "a")), [])
        self.assertEqual(self.cross([0.03] * 10, joint=(0.06, 0, 0.2)), [])        # starts at the other part, whatever the hierarchy says

    def test_a_pose_held_all_along_is_marked(self):
        self.assertEqual([self.cross(m)[0]["always"] for m in ([0.03] * 20, [0.03] * 10 + [0.3] * 10)], [True, False])

    def test_old_samples_still_load(self):
        rig = {"name": "r", "bones": ["a"], "parents": [None], "height": 1.75}
        self.assertEqual(find_crossings(rig, 0, {}, {"first": 1, "unit": 1.0}) + find_wrung(rig, 0, {}, {"first": 1, "unit": 1.0}), [])

    def test_wrung(self):
        hit, = find_wrung({"name": "r", "limbs": ["a"]}, 0, {"wring0": np.array([0, 60, 80, -90, 60, 0.0])[:, None]}, {"first": 1})
        self.assertEqual((hit["start"], hit["end"], hit["frame"], hit["value"]), (3, 4, 4, 90.0))


class Landing(unittest.TestCase):
    def slides(self, x, height):
        """A one-point foot. The body passes fast, so only the ground contact decides."""
        n = len(x)
        rig = {"name": "r", "bones": ["a"], "parents": [None], "feet": ["a"], "height": 1.75}
        data = {"pos0": np.c_[np.arange(n) * 0.1, np.zeros(n), np.zeros(n)][:, None], "sole0_0": np.c_[x, np.zeros(n), height][:, None],
                "clear0_0": np.asarray(height, float)[:, None], "deep0_0": np.zeros((n, 1)), "solid0_0": np.full((n, 1), -1)}
        return [h for h in find_feet(rig, 0, data, {"first": 1, "unit": 1.0, "solids": []}) if h["kind"] == "slide"]

    def test_the_end_of_the_landing_is_not_a_slide(self):
        self.assertEqual(self.slides([-0.14, -0.07] + [0] * 10 + [0.07, 0.14], [0.028, 0.02] + [0] * 10 + [0.02, 0.028]), [])

    def test_a_planted_foot_that_moves_is(self):
        hit, = self.slides(np.linspace(0, 0.09, 12), [0.0] * 12)
        self.assertEqual(hit["value"], 9.0)


class Compare(unittest.TestCase):
    def item(self, start, bone="a", kind="pop", score=1.0):
        return {"kind": kind, "rig": "r", "bones": [bone], "start": start, "end": start, "score": score, "value": 10 * score}

    def test_new_same_and_gone(self):
        new, old = [self.item(10), self.item(50)], [self.item(12), self.item(90)]
        gone = compare(new, old)
        self.assertEqual([x["status"] for x in new], ["same", "new"])
        self.assertEqual(gone, [old[1]])

    def test_a_known_problem_that_grew_is_told(self):
        for score, status in ((1.1, "same"), (2.0, "worse")):
            new = [self.item(10, score=score)]
            compare(new, [self.item(12)])
            self.assertEqual(new[0]["status"], status)
        self.assertEqual(new[0]["before"], 10)

    def test_crossings_match_only_with_the_same_pair(self):
        new, old = self.item(10, kind="cross"), self.item(10, kind="cross")
        new["bones"], old["bones"] = ["hand", "head"], ["hand", "thigh"]
        compare([new], [old])
        self.assertEqual(new["status"], "new")


if __name__ == "__main__":
    unittest.main()
