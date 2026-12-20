"""Readable names for common bone naming schemes (Rigify, Mixamo, Unreal, plain). Unknown names are kept as they are."""
import re

PARTS = [  # first match wins
    (r"forehead", "额头", "forehead"),
    (r"spine\.?00[6-9]|head", "头", "head"), (r"spine\.?00[45]|neck", "脖子", "neck"),
    (r"thumb|pinky|finger|hand_?(index|middle|ring)|^f_|^(index|middle|ring)_", "手指", "finger"), (r"fore_?arm|lower_?arm", "前臂", "forearm"),
    (r"shoulder|clavicle", "肩膀", "shoulder"), (r"upper_?arm|arm(?!or|at)", "上臂", "upper arm"), (r"hand|wrist", "手", "hand"),
    (r"thigh|up_?leg|upper_?leg", "大腿", "thigh"), (r"shin|calf|lower_?leg|leg", "小腿", "shin"),
    (r"toe", "脚趾", "toes"), (r"foot|ankle", "脚", "foot"), (r"(^|[^a-z])hips?|pelvis", "胯部", "hips"),
    (r"spine|chest|torso|body", "躯干", "torso"),
]
SIDES = [(r"left|(^|[._\- ])l($|[._\- ])", "左", "left "), (r"right|(^|[._\- ])r($|[._\- ])", "右", "right ")]


def readable(bone, lang):
    pick = 1 if lang == "zh" else 2
    plain = re.sub(r"^(DEF|ORG|MCH)-|^mixamorig\d*:", "", bone)
    part = next((p[pick] for p in PARTS if re.search(p[0], plain, re.I)), None)
    if not part:
        return bone
    side = next((s[pick] for s in SIDES if re.search(s[0], plain, re.I)), "")
    name = side + part
    return name[0].upper() + name[1:]
