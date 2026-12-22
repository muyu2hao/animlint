"""Builds a small walking figure with defects of known size. Runs inside Blender.

blender -b --factory-startup --python make_walk.py -- OUT.blend clean|broken
The figure walks on a floor, then steps onto a 0.3 m platform, so a flat-floor assumption would fail.
"""
import math
import sys

import bpy
from mathutils import Matrix, Vector

out, mode = sys.argv[sys.argv.index("--") + 1:][:2]
broken = mode == "broken"
FRAMES, PERIOD, STANCE, STRIDE = 100, 20, 12, 0.6
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start, scene.frame_end, scene.render.fps = 1, FRAMES, 30
scene.render.resolution_x, scene.render.resolution_y = 640, 360


def box(name, lo, hi):
    v = [(x, y, z) for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return name, v, f


def add_mesh(name, parts):
    verts, faces, groups = [], [], {}
    for n, v, f in parts:
        groups[n] = range(len(verts), len(verts) + 8)
        faces += [tuple(i + len(verts) for i in q) for q in f]
        verts += v
    me = bpy.data.meshes.new(name)
    me.from_pydata(verts, [], faces)
    me.update()
    ob = bpy.data.objects.new(name, me)
    scene.collection.objects.link(ob)
    return ob, groups


add_mesh("Floor", [box("f", (-3, -3, -0.2), (6, 3, 0))])
platform, _ = add_mesh("Platform", [box("p", (1.35, -2, 0), (6, 2, 0.3))])
platform.data.flip_normals()            # inside-out ground is common in real scenes and must still count as ground
add_mesh("Shelf", [box("s", (-0.2, -0.3, 0.06), (0.1, 0.3, 0.1))])      # hovers just above both feet; not a floor
if broken:
    add_mesh("Crate", [box("c", (0.85, -0.4, 0), (1.2, -0.05, 0.1))])     # the right foot lands inside it

bones = {"Body": ((0, 0, 0.9), (0, 0, 1.75), box("Body", (-0.1, -0.16, 0.9), (0.1, 0.16, 1.75))),
         "Arm_L": ((0, 0.2, 1.45), (0, 0.2, 0.85), box("Arm_L", (-0.04, 0.17, 0.85), (0.04, 0.25, 1.45))),
         "Arm_R": ((0, -0.2, 1.45), (0, -0.2, 0.85), box("Arm_R", (-0.04, -0.25, 0.85), (0.04, -0.17, 1.45))),
         "Foot_L": ((0, 0.1, 0), (0, 0.1, 0.2), box("Foot_L", (-0.1, 0.05, 0), (0.1, 0.15, 0.2))),
         "Foot_R": ((0, -0.1, 0), (0, -0.1, 0.2), box("Foot_R", (-0.1, -0.15, 0), (0.1, -0.05, 0.2)))}
arm = bpy.data.armatures.new("Walker")
rig = bpy.data.objects.new("Walker", arm)
scene.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
bpy.ops.object.mode_set(mode="EDIT")
for n, (head, tail, _) in bones.items():
    b = arm.edit_bones.new(n)
    b.head, b.tail = head, tail
for n in ("Arm_L", "Arm_R"):
    arm.edit_bones[n].parent = arm.edit_bones["Body"]
arm.edit_bones["Arm_L"].bbone_segments = 8     # a bendy bone can be wrung
bpy.ops.object.mode_set(mode="OBJECT")
skin, groups = add_mesh("Walker mesh", [b[2] for b in bones.values()])
for n, ids in groups.items():
    skin.vertex_groups.new(name=n).add(list(ids), 1, "REPLACE")
skin.modifiers.new("Armature", "ARMATURE").object = rig


def ground(x):
    return 0.3 if x > 1.35 else 0.0


def foot(frame, shift):
    t = frame - 1 + shift * PERIOD
    n, u = divmod(t, PERIOD)
    x0 = (n - shift) * STRIDE + (0 if not shift else STRIDE / 2) + (STRIDE / 2 if shift else 0)
    if u <= STANCE:
        return x0, ground(x0)
    k = (u - STANCE) / (PERIOD - STANCE)
    a, b = ground(x0), ground(x0 + STRIDE)
    s = k * k * (3 - 2 * k)
    rise = min(1, 2 * k) if b > a else k
    return x0 + STRIDE * s, a + (b - a) * rise + 0.15 * math.sin(math.pi * k)


for f in range(1, FRAMES + 1):
    for n, shift in (("Foot_L", 0), ("Foot_R", 0.5)):
        x, z = foot(f, shift)
        if broken and n == "Foot_L" and 62 <= f <= 72:
            x += 0.15 * (f - 62) / 10                                       # 15 cm slide while planted
        pb = rig.pose.bones[n]
        pb.matrix = Matrix.Translation((x, 0, z)) @ arm.bones[n].matrix_local
        pb.keyframe_insert("location", frame=f)
    pb = rig.pose.bones["Body"]
    x = (f - 1) * STRIDE / PERIOD
    pb.matrix = Matrix.Translation((x, 0, 0.3 * min(1, max(0, (x - 1) / 0.6)))) @ arm.bones["Body"].matrix_local
    pb.keyframe_insert("location", frame=f)
    for n, sign in (("Arm_L", 1), ("Arm_R", -1)):
        pb = rig.pose.bones[n]
        pb.rotation_mode = "XYZ"
        swing = sign * 20 * math.sin(2 * math.pi * (f - 1) / PERIOD)
        twist = 0
        if broken and n == "Arm_R" and f == 40:
            swing += 35                                                     # a single bad key
        if broken and n == "Arm_L" and f >= 85:
            twist = 45                                                      # rolls about its own axis, barely visible
        across = math.sin(math.pi * (f - 50) / 30) ** 2 if broken and 50 <= f <= 80 else 0
        swing *= 1 - across                                                 # both arms hang still while the right one reaches over
        axis = 2 if abs(arm.bones[n].matrix_local.col[2].y) > 0.5 else 0    # the bone axis that swings the arm forward
        e = [0, math.radians(twist), 0]
        e[axis] = math.radians(swing)
        if n == "Arm_R":
            out_of_plane = arm.bones[n].matrix_local.to_3x3() @ Vector([float(k == 2 - axis) for k in range(3)])
            e[2 - axis] = math.radians(60 * across) * (1 if out_of_plane.x > 0 else -1)     # through the left arm
        pb.rotation_euler = e
        pb.keyframe_insert("rotation_euler", frame=f)
        if n == "Arm_L":
            pb.bbone_rollout = math.radians(100) * math.sin(math.pi * (f - 5) / 25) ** 2 if broken and 5 <= f <= 30 else 0
            pb.keyframe_insert("bbone_rollout", frame=f)

for n, colour in (("Floor", (0.55, 0.6, 0.62, 1)), ("Platform", (0.72, 0.7, 0.62, 1)), ("Crate", (0.85, 0.6, 0.25, 1)), ("Walker mesh", (0.25, 0.5, 0.8, 1))):
    if n in bpy.data.objects:
        mat = bpy.data.materials.new(n)
        mat.diffuse_color = colour
        bpy.data.objects[n].data.materials.append(mat)
scene.world = bpy.data.worlds.new("World")
scene.world.color = (0.8, 0.85, 0.88)

skin.hide_viewport = True                 # still renders, so it must still be checked
sets = bpy.data.collections.new("Set")    # the ground reaches the scene only through a collection instance
for n in ("Floor", "Platform", "Crate", "Shelf"):
    if n in bpy.data.objects:
        scene.collection.objects.unlink(bpy.data.objects[n])
        sets.objects.link(bpy.data.objects[n])
holder = bpy.data.objects.new("Set instance", None)
holder.instance_type, holder.instance_collection = "COLLECTION", sets
scene.collection.objects.link(holder)

cam = bpy.data.objects.new("Camera", bpy.data.cameras.new("Camera"))
scene.collection.objects.link(cam)
cam.location = (1.5, -7, 1.6)
cam.rotation_euler = (Vector((1.5, 0, 0.9)) - cam.location).to_track_quat("-Z", "Y").to_euler()
scene.camera = cam
far = bpy.data.objects.new("Far camera", bpy.data.cameras.new("Far camera"))
scene.collection.objects.link(far)
far.location, far.rotation_euler, far.data.lens = (1.5, -14, 1.6), cam.rotation_euler, 85
for f, c in ((1, cam), (80, far)):
    scene.timeline_markers.new(f"cam {f}", frame=f).camera = c
bpy.ops.wm.save_as_mainfile(filepath=out)
