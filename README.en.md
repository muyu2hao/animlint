# animlint

[中文](README.md)

Checks character animation in Blender for joint pops, sliding feet, feet inside objects, body parts that pass through each other and wrung limbs. Flagged frames are shown as picture strips in one HTML report, with the same frames of your reference footage above them when you provide it.

![The test figure's arm jumps out at frame 40 and back at frame 41](docs/pop.jpg)

*The test figure, without reference footage: the arm jumps out at frame 40 and back at frame 41.*

## What it finds

| Finding | Meaning |
|---|---|
| Joint pop | A bone turns sharply in one frame while the frames around it do not |
| Foot slide | A foot is on the ground but moves sideways |
| Foot inside an object | The sole sinks into the ground, a crate, a parked car or another static object |
| Body parts pass through each other | A forearm goes through the torso, or one leg through the other, by more than about 5 cm |
| Limb wrung | The two ends of an upper arm, shin and so on are turned against each other, so the middle narrows like a wrung towel |
| Twist along the bone, foot skims the ground | Low confidence, collapsed by default |

Problems that stay hidden from the camera are collapsed as well.

- Reads the `.blend` directly and measures the deformed mesh. Your file is never modified.
- Contact is tested against the real floors, steps and benches in the scene, not an assumed flat floor.
- Can compare with an earlier version: new and worsened findings are marked, resolved ones are listed.

## What it does not find

- **Whether a pose matches the reference.** It shows the same frames together; you judge.
- A foot that should be planted but hovers, an elbow in the wrong place, a silhouette that is too wide.
- Body parts other than feet inside objects.
- Body parts are compared as simple shapes around the mesh: depth is overestimated on rounded bodies, and long skirts or capes will be off. Parts that hang together (upper arm and forearm), small parts such as fingers, and parts that already overlap in the bind pose are skipped. An overlap held for the whole range, such as folded arms, is collapsed.
- Characters need a standing bind pose, or the sole may be guessed wrong. Characters placed through a collection instance are not found.
- Contact with anything that moves, such as lifts, skateboards and driving cars.
- Python scripts and add-ons in the file are disabled while it is read. Rigs that depend on them may behave differently than in your Blender.

No findings does not mean the animation is right.

## Install

Needs Python 3.10+, Blender and Git. Tested only on Windows 11 with Blender 5.3 so far.

```
pip install git+https://github.com/muyu2hao/animlint
```

If `animlint` is not found afterwards, use `python -m animlint` instead.

Comparing with video also needs [ffmpeg](https://ffmpeg.org/download.html), with `ffmpeg` and `ffprobe` on your PATH.

## Use

The simplest form, no video needed:

```
animlint scene.blend --lang en
```

Next to the reference footage:

```
animlint scene.blend --ref reference.mp4 --render animation.mp4 --lang en
```

Open `animlint-report/report.html`. Every finding in the main list has a slow-motion clip that you can pause and drag frame by frame.

Mark each finding "Real, fix it", "Real, leave it" or "False alarm", then copy your answers. They are kept in your browser: when you fix the animation and create the report again, unchanged findings keep their answers, and those marked "leave it" or "false alarm" are put away. In another browser, use "Paste earlier answers".

| Option | Purpose |
|---|---|
| `--ref reference.mp4` | Reference video; its first frame matches the start frame of the scene, with `--frames` too |
| `--ref-offset 12` | Skip 12 extra frames at the start of the reference |
| `--render animation.mp4` | Rendered video, starting at the same scene frame. Without it, flagged frames are drawn with Workbench (no panoramic cameras) |
| `--baseline old.blend` | Compare with an earlier version |
| `--frames 1-250` | Check only this range |
| `--feet Foot_L,Foot_R` | Name the feet when the guess is wrong; use bones that move the mesh, not controllers |
| `--out FOLDER` | Where the report goes; `animlint-report` by default, overwritten on each run |
| `--no-clips` | No slow-motion clips: a smaller report, created faster |
| `--max-items 30` | How many findings get pictures; the rest are only in `findings.json` |
| `--lang en` | Report language; Chinese (`zh`) by default |
| `--blender "D:\Blender\blender.exe"` | The Blender program itself, not its folder, when it is not found |
| `--strict` | Exit with 2 when something is found, for automation |

## How accurate is it

Version 0.1.0 was tried on one 30-second, 900-frame parkour animation. It found a known shin pop and ranked it first among the pops. The main list had 11 findings and the maker reviewed each one. In the latest round, 8 needed fixing, 1 was real but not worth fixing and 2 were false alarms. Over several rounds the same person changed their mind on 5 of the 11, so treat these numbers as a rough guide. The 16 in the collapsed section were not all reviewed again and may include real problems.

The checks added in 0.3.0 were compared on two versions of the same animation: the main list had 72 crossings and 32 wrung limbs before the fixes, and none of either after them. That does not mean none are left: a finer frame-by-frame check still found 55 frames with overlaps of 2 to 4 cm, below the 5 cm threshold. Two other character animations gave 3 crossings; checked against the real mesh, all 3 were real, but one depth was reported as 18 cm instead of 9 cm.

The rules were tuned with that animation in view, and it is the only real sample reviewed item by item, so expect different accuracy elsewhere. Reports of false alarms and misses are welcome.

## Similar tools

[AnimationSight](https://pypi.org/project/animationsight/) checks BVH motion files and also covers balance, flight and loops. If your motion is BVH, try it first. animlint is for complete Blender scenes checked against footage.

## Tests

```
pip install -e .
python -m unittest discover -s tests
```

The tests build a small figure whose defects have known places and sizes.

## License

MIT
