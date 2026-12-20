"""Runs inside Blender. Samples every skinned bone on every frame into an .npz. Never saves the .blend.

blender -b --factory-startup --disable-autoexec FILE.blend --python-exit-code 1 --python blender_extract.py -- OUT.npz '{"frames": [1, 250], "feet": []}'
"""
import json
import re
import sys
import time

import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

FOOT = re.compile(r"foot|toe|ankle", re.I)
DOWN = Vector((0, 0, -1))
UP = Vector((0, 0, 1))
OUT = [Vector(d) for d in ((0, 0, 1), (1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0))]


def is_animated(ob):
    while ob:
        ad = ob.animation_data
        if ob.constraints or (ad and (ad.action or len(ad.nla_tracks) or len(ad.drivers))):
            return True
        ob = ob.parent
    return False


def collect_rigs(scene, rendered):
    """[(rig, {bone: [(object, vertex index, rest height)]})], plus all character meshes."""
    rigs, character = [], set()
    for rig in [o for o in scene.objects if o.type == "ARMATURE"]:
        up = rig.matrix_world.to_3x3()
        bones = {}
        for ob in scene.objects:
            if ob.type != "MESH":
                continue
            skinned = any(m.type == "ARMATURE" and m.object == rig and m.show_render for m in ob.modifiers)
            rigid = ob.parent == rig and ob.parent_type == "BONE" and ob.parent_bone in rig.data.bones
            if not (skinned or rigid):
                continue
            character.add(ob)
            if ob not in rendered:
                continue
            for m in ob.modifiers:      # in memory only: keeps vertex indices stable
                m.show_viewport = m.type == "ARMATURE" and m.show_render
            if rigid and not skinned:
                bone = rig.data.bones[ob.parent_bone]
                rest = bone.matrix_local @ rig.pose.bones[bone.name].matrix.inverted() @ rig.matrix_world.inverted() @ ob.matrix_world
                bones.setdefault(bone.name, []).extend((ob, v.index, (up @ (rest @ v.co)).z) for v in ob.data.vertices)
                continue
            rel = rig.matrix_world.inverted() @ ob.matrix_world
            names = {g.index: g.name for g in ob.vertex_groups}
            for v in ob.data.vertices:
                groups = [g for g in v.groups if g.weight > 0 and names.get(g.group) in rig.data.bones]
                if groups:
                    bone = names[max(groups, key=lambda g: g.weight).group]
                    bones.setdefault(bone, []).append((ob, v.index, (up @ (rel @ v.co)).z))
        if bones:
            rigs.append((rig, bones))
    return rigs, character


def rendered_objects(view_layer):
    """The objects that end up in the render, at least on some frames. Viewport-only hiding is undone in memory, or they would not be evaluated."""
    found = set()

    def blinks(ob):
        ad = ob.animation_data
        curves = [c for l in ad.action.layers for s in l.strips for b in s.channelbags for c in b.fcurves] if ad and ad.action else []
        return any(c.data_path == "hide_render" for c in curves + (list(ad.drivers) if ad else []))

    def walk(layer):
        if layer.exclude or layer.collection.hide_render:
            return
        layer.hide_viewport = layer.collection.hide_viewport = False
        found.update(o for o in layer.collection.objects if not o.hide_render or blinks(o))
        for child in layer.children:
            walk(child)
    walk(view_layer.layer_collection)
    for ob in view_layer.objects:
        if ob in found:
            ob.hide_viewport = False
            ob.hide_set(False)
    return found


def build_static(scene, character, rendered):
    """BVH of everything that stands still, collection instances included: the real ground, benches, walls, cars."""
    dg = bpy.context.evaluated_depsgraph_get()
    verts, polys, owner, names, cache = [], [], [], [], {}
    for inst in dg.object_instances:
        ob = inst.object.original
        root = inst.parent.original if inst.is_instance and inst.parent else ob
        if ob.type != "MESH" or ob in character or ob.hide_render or root not in rendered:
            continue
        if inst.particle_system or is_animated(ob) or is_animated(root):
            continue
        if ob not in cache:
            me = inst.object.to_mesh()
            cache[ob] = [v.co.copy() for v in me.vertices], [tuple(p.vertices) for p in me.polygons]
            inst.object.to_mesh_clear()
        mw, base = inst.matrix_world.copy(), len(verts)
        step = -1 if mw.determinant() < 0 else 1
        verts += [mw @ v for v in cache[ob][0]]
        polys += [[base + i for i in f][::step] for f in cache[ob][1]]
        owner += [len(names)] * len(cache[ob][1])
        names.append(ob.name)
    return (BVHTree.FromPolygons(verts, polys) if polys else None), owner, names


def enclosed(bvh, owner, point, far):
    """The solid around a point, or -1. One object must show its back both below and above, so stray normals do not count."""
    _, down, f1, _ = bvh.ray_cast(point, DOWN, far)
    if f1 is None or down.z >= -1e-4:
        return -1
    _, up, f2, _ = bvh.ray_cast(point, UP, far)
    return owner[f1] if f2 is not None and up.z > 1e-4 and owner[f1] == owner[f2] else -1


def probe(bvh, owner, point, reach):
    """Height above the surface below, and how deep the point sits inside a solid (with that solid's index)."""
    far, start, clear, below = 1000 * reach, point + UP * reach, np.nan, -1
    # Test slightly above the sole: objects usually stand on the very floor the foot stands on.
    lift = reach * 0.07
    inner = point + UP * lift
    for _ in range(8):
        hit, normal, face, _ = bvh.ray_cast(start, DOWN, far)
        if hit is None:
            break
        overhead = False
        if hit.z > inner.z:             # above the sole: ground it sank through, or something hovering over it?
            first = bvh.ray_cast(inner, UP, far)[0]
            overhead = first is None or abs(first.z - hit.z) > reach * 1e-3
        if not overhead and (normal.z > 0 or enclosed(bvh, owner, start, far) < 0):     # undersides count only from outside
            clear, below = point.z - hit.z, owner[face]
            break
        start = hit + DOWN * (reach * 1e-3)
    solid = enclosed(bvh, owner, inner, far)
    if solid >= 0:
        ways_out = []                   # up or sideways; leaving through the floor does not count
        for d in OUT:
            _, _, face, dist = bvh.ray_cast(inner, d, far)
            if face is not None and owner[face] == solid:
                ways_out.append(dist + (lift if d.z else 0))
        return clear, min(ways_out), solid
    if clear < -lift:                   # under an open ground plane
        return clear, -clear, below
    return clear, 0.0, -1


def main():
    out, opts = sys.argv[sys.argv.index("--") + 1:][:2]
    opts = json.loads(opts)
    began = time.time()
    scene = bpy.context.scene
    first, last = opts.get("frames") or (scene.frame_start, scene.frame_end)
    count = last - first + 1
    scene.frame_set(first)

    rendered = rendered_objects(bpy.context.view_layer)
    bpy.context.view_layer.update()
    rigs, character = collect_rigs(scene, rendered)
    if not rigs:
        sys.exit("ANIMLINT no armature with a renderable mesh was found")
    bpy.context.view_layer.update()
    bvh, owner, solids = build_static(scene, character, rendered)
    for ob in scene.objects:
        if ob.type == "MESH" and ob not in character:
            ob.hide_viewport = True

    meta = {"start": scene.frame_start, "unit": scene.unit_settings.scale_length, "first": first, "last": last, "fps": scene.render.fps / scene.render.fps_base,
            "res": [scene.render.resolution_x, scene.render.resolution_y], "solids": solids, "rigs": [], "cameras": []}

    def lens(cd):
        return {"type": cd.type, "lens": cd.lens, "sensor": cd.sensor_width, "sensor_height": cd.sensor_height,
                          "fit": cd.sensor_fit, "shift": [cd.shift_x, cd.shift_y], "ortho": cd.ortho_scale,
                "panorama": getattr(cd, "panorama_type", None),
                "poly": [getattr(cd, "fisheye_polynomial_k%d" % i, 0.0) for i in range(5)]}
    wanted = set(opts.get("feet", []))
    missing = wanted - {b for _, bones in rigs for b in bones}
    if missing:
        sys.exit(f"ANIMLINT --feet: no mesh follows {', '.join(sorted(missing))}. Bones that move a mesh: "
                 + ", ".join(sorted({b for _, bones in rigs for b in bones})))
    used = {v[0] for _, bones in rigs for vs in bones.values() for v in vs}
    data, plans = {"camera": np.zeros((count, 4, 4)), "lens": np.full(count, -1)}, []
    for r, (rig, bones) in enumerate(rigs):
        names = sorted(bones)
        low = min(v[2] for b in names for v in bones[b])
        height = max(v[2] for b in names for v in bones[b]) - low
        feet = [b for b in names if b in wanted] if wanted else \
            [b for b in names if FOOT.search(b)] or [b for b in names if min(v[2] for v in bones[b]) < low + 0.03 * height]
        soles = {}
        for b in feet:
            floor = min(v[2] for v in bones[b])
            pts = [v for v in bones[b] if v[2] < floor + 0.06 * height]
            soles[b] = pts[::max(1, -(-len(pts) // 40))]
        parents = []
        for b in names:
            p = rig.data.bones[b].parent
            while p and p.name not in bones:
                p = p.parent
            parents.append(p.name if p else None)
        meta["rigs"].append({"name": rig.name, "bones": names, "parents": parents, "feet": feet, "height": height})
        data[f"rot{r}"] = np.zeros((count, len(names), 4))
        data[f"pos{r}"] = np.zeros((count, len(names), 3))
        data[f"seen{r}"] = np.ones((count, len(names)), bool)
        data[f"on{r}"] = np.ones((count, len(names)), bool)
        for i, b in enumerate(feet):
            n = len(soles[b])
            data[f"sole{r}_{i}"] = np.zeros((count, n, 3))
            data[f"clear{r}_{i}"] = np.full((count, n), np.nan)
            data[f"deep{r}_{i}"] = np.zeros((count, n))
            data[f"solid{r}_{i}"] = np.full((count, n), -1, int)
        groups = {}
        for b in names:
            for ob, vi, _ in bones[b]:
                groups.setdefault(b, {}).setdefault(ob, []).append(vi)
        looks = {}
        for b in names:                 # the extreme vertices along each rest axis
            co = [(v[0], v[1], v[0].data.vertices[v[1]].co) for v in bones[b]]
            looks[b] = list(dict.fromkeys((f(co, key=lambda q: q[2][axis])[:2]) for axis in range(3) for f in (min, max)))
        plans.append((rig, names, feet, soles, groups, looks, height * 0.085))

    for i, frame in enumerate(range(first, last + 1)):
        scene.frame_set(frame)
        dg = bpy.context.evaluated_depsgraph_get()
        world = {}
        for ob in used:                 # really deformed vertices: bendy bones are off by centimetres otherwise
            ev = ob.evaluated_get(dg)
            co = np.empty(len(ev.data.vertices) * 3, np.float32)
            ev.data.vertices.foreach_get("co", co)
            m = np.array(ev.matrix_world)
            world[ob] = co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
        cam = scene.camera              # markers can switch cameras, and lens settings can be animated
        if cam:
            cam = cam.evaluated_get(dg)
            data["camera"][i] = np.array(cam.matrix_world)
            params = lens(cam.data)
            if params not in meta["cameras"]:
                meta["cameras"].append(params)
            data["lens"][i] = meta["cameras"].index(params)
            eye = cam.matrix_world.translation
        for r, (rig, names, feet, soles, groups, looks, reach) in enumerate(plans):
            for j, b in enumerate(names):
                data[f"rot{r}"][i, j] = (rig.matrix_world @ rig.pose.bones[b].matrix).to_quaternion()
                data[f"on{r}"][i, j] = any(not o.hide_render for o in groups[b])
                c = np.concatenate([world[o][v] for o, v in groups[b].items()]).mean(0)
                data[f"pos{r}"][i, j] = c
                if cam and bvh:
                    # visible when any of a few spread-out points is; a foot sunk into the floor still shows its top
                    spots = [c] + [world[o][v] for o, v in looks[b]]
                    data[f"seen{r}"][i, j] = any(
                        bvh.ray_cast(eye, (ray := Vector(p.tolist()) - eye).normalized(), ray.length * 0.999)[0] is None for p in spots)
            for k, b in enumerate(feet):
                for n, (ob, vi, _) in enumerate(soles[b]):
                    p = Vector(world[ob][vi].tolist())
                    data[f"sole{r}_{k}"][i, n] = p
                    if bvh:
                        clear, deep, solid = probe(bvh, owner, p, reach)
                        data[f"clear{r}_{k}"][i, n] = clear
                        data[f"deep{r}_{k}"][i, n] = deep
                        data[f"solid{r}_{k}"][i, n] = solid
    np.savez_compressed(out, meta=json.dumps(meta), **data)
    print("ANIMLINT ok", count, "frames", len(rigs), "rigs", "%.1f s" % (time.time() - began))


main()
