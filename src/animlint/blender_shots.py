"""Runs inside Blender. Quick Workbench stills of the flagged frames, used when no rendered video is given."""
import json
import sys

import bpy

folder, opts = sys.argv[sys.argv.index("--") + 1:][:2]
opts = json.loads(opts)
scene = bpy.context.scene
if scene.camera is None or scene.camera.data.type == "PANO":
    sys.exit("ANIMLINT preview needs a perspective or orthographic camera; pass --render VIDEO instead")
render = scene.render
render.engine = "BLENDER_WORKBENCH"
scene.display.shading.background_type = "WORLD"
render.use_sequencer = render.use_compositing = False
render.image_settings.file_format = "JPEG"
render.image_settings.quality = 88
render.resolution_percentage = min(100, round(100 * 960 / render.resolution_x))
for frame in opts["frames"]:
    scene.frame_set(frame)
    render.filepath = f"{folder}/{frame}.jpg"
    bpy.ops.render.render(write_still=True)
print("ANIMLINT ok")
