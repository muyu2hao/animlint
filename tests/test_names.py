import unittest

from animlint.names import readable


class Names(unittest.TestCase):
    def test_common_rigs(self):
        for bone, zh, en in (("DEF-shin.L", "左小腿", "Left shin"), ("DEF-spine.006", "头", "Head"), ("DEF-forehead.L", "左额头", "Left forehead"), ("mixamorig:LeftUpLeg", "左大腿", "Left thigh"),
                             ("mixamorig:LeftLeg", "左小腿", "Left shin"), ("mixamorig:RightHandRing1", "右手指", "Right finger"),
                             ("calf_l", "左小腿", "Left shin"), ("upperarm_r", "右上臂", "Right upper arm")):
            self.assertEqual((readable(bone, "zh"), readable(bone, "en")), (zh, en))

    def test_unknown_names_stay(self):
        for bone in ("Bone.012", "tail_03", "Spring.L", "Armor"):
            self.assertEqual(readable(bone, "en"), bone)


if __name__ == "__main__":
    unittest.main()
