import argparse
import json
import os
import shutil
import string
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import __version__, media, pose, report
from .detect import compare, detect, load

HERE = Path(__file__).parent


def find_blender(given):
    for c in (given, os.environ.get("BLENDER"), shutil.which("blender"), "/Applications/Blender.app/Contents/MacOS/Blender"):
        if c and Path(c).is_file():
            return str(c)
    roots = [f"{d}:/Program Files/Blender Foundation" for d in string.ascii_uppercase[2:]] if os.name == "nt" else []
    installed = sorted((p for r in roots for p in Path(r).glob("Blender */blender.exe")), key=lambda p: [int(n) for n in p.parent.name.split()[-1].split(".") if n.isdigit()])
    if installed:
        return str(installed[-1])
    raise SystemExit("Blender was not found. Pass --blender PATH or set the BLENDER environment variable.")


def run_blender(exe, blend, script, target, options):
    done = subprocess.run([exe, "-b", "--factory-startup", "--disable-autoexec", str(blend), "--python-exit-code", "1",
                           "--python", str(HERE / script), "--", str(target), json.dumps(options)],
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    if "ANIMLINT ok" not in done.stdout:
        lines = [x for x in (done.stdout + "\n" + done.stderr).splitlines() if x.strip()]
        notes = [x for x in lines if x.startswith("ANIMLINT")] or lines[-12:]
        raise RuntimeError(f"Blender could not process {blend}:\n" + "\n".join(notes))


def sample(exe, source, target, options):
    if Path(source).suffix == ".npz":
        try:
            return load(source)
        except (KeyError, ValueError, OSError) as e:
            raise RuntimeError(f"{source} is not an animlint samples file") from e
    run_blender(exe, Path(source).resolve(), "blender_extract.py", target, options)
    return load(target)


def check_video(path, label, meta, offset=0):
    info, want = media.probe(path), meta["last"] - meta["start"] + 1
    if abs(info["fps"] - meta["fps"]) > 0.01:
        print(f"warning: {label} runs at {info['fps']:.3f} fps but the scene at {meta['fps']:.3f}; pictures may not line up")
    if info["frames"] and info["frames"] < want + offset:
        print(f"warning: {label} has {info['frames']} frames, the checked range needs {want + offset}")


def reference_pose(a, meta, data):
    """Joints of the person in the reference video: from the given file, the last report, or freshly read."""
    if not (a.pose or a.pose_model):
        return None
    lead = pose.leading_rig(meta, data, a.pose_rig)
    if lead is None:
        raise RuntimeError("no character with recognisable elbows or knees is in the picture, so the pose cannot be compared")
    wanted, kept = pose.key_of(a.ref, meta, a.ref_offset), a.out / "pose.npz"
    if a.pose or kept.is_file():
        old = pose.load_pose(a.pose or kept)
        if old["source"] == wanted:
            if a.pose and a.pose.resolve() != kept.resolve():
                shutil.copyfile(a.pose, kept)
            return old
        if a.pose:
            raise RuntimeError(f"{a.pose} was made for another video or frame range: {old['source']}")
    print(f"reading the person in {a.ref.name}; this takes a few minutes, once per video", flush=True)
    got = pose.read_video(a.pose_model, a.ref, meta, data, lead, a.ref_offset, lambda i, n: i % 100 or print(f"  {i}/{n}", flush=True))
    pose.save_pose(kept, got, wanted)
    return pose.load_pose(kept)


def parse(argv):
    p = argparse.ArgumentParser(prog="animlint", description="Find joint pops, sliding feet, clipping and wrung limbs in a Blender character animation.")
    p.add_argument("blend", type=Path, help=".blend file (never modified)")
    p.add_argument("--ref", type=Path, help="reference video; its first frame matches the start frame of the scene")
    p.add_argument("--ref-offset", type=int, default=0, help="reference frames to skip before the scene start")
    p.add_argument("--pose-model", type=Path, help="RTMPose model (.onnx): also compare the joints with the person in --ref; the result is kept in the report folder and reused")
    p.add_argument("--pose", type=Path, help="pose.npz of an earlier report on the same reference, instead of --pose-model")
    p.add_argument("--pose-rig", help="character to compare with the reference; default is the largest one in the picture")
    p.add_argument("--render", type=Path, help="rendered video of the scene; without it flagged frames are drawn with Workbench")
    p.add_argument("--baseline", type=Path, help="earlier .blend (or samples.npz) to compare with")
    p.add_argument("--out", type=Path, default=Path("animlint-report"))
    p.add_argument("--frames", help="range such as 1-250; default is the scene range")
    p.add_argument("--feet", default="", help="comma-separated bone names, when the automatic guess is wrong")
    p.add_argument("--max-items", type=int, default=30, help="findings that get pictures")
    p.add_argument("--no-clips", action="store_true", help="skip the slow-motion clips: faster, smaller report")
    p.add_argument("--lang", choices=("zh", "en"), default="zh")
    p.add_argument("--blender", help="the Blender executable itself, not its folder")
    p.add_argument("--strict", action="store_true", help="exit with 2 when anything beyond low confidence is found")
    p.add_argument("--version", action="version", version=__version__)
    a = p.parse_args(argv)
    for f in (a.blend, a.ref, a.render, a.baseline, a.pose_model, a.pose):
        if f and not f.is_file():
            p.error(f"file not found: {f}")
    try:
        a.range = [int(x) for x in a.frames.split("-")] if a.frames else None
        if a.range and (len(a.range) != 2 or a.range[0] >= a.range[1]):
            raise ValueError
    except ValueError:
        p.error("--frames must look like 1-250")
    if (a.pose_model or a.pose) and not a.ref:
        p.error("--pose-model and --pose need --ref")
    if a.blend.suffix.lower() != ".blend":
        p.error("the first argument must be a .blend file")
    return a


def run(a):
    if (a.ref or a.render) and not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
        raise RuntimeError("--ref and --render need ffmpeg and ffprobe on PATH")
    exe = find_blender(a.blender)
    a.out.mkdir(parents=True, exist_ok=True)
    options = {"frames": a.range, "feet": [x.strip() for x in a.feet.split(",") if x.strip()]}
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(2) as pool:
        tmp = Path(tmp)
        jobs = [pool.submit(sample, exe, a.blend, tmp / "samples.npz", options)]
        if a.baseline:
            jobs.append(pool.submit(sample, exe, a.baseline, tmp / "baseline.npz", options))
        meta, data = jobs[0].result()
        body = reference_pose(a, meta, data)
        items, gone = detect(meta, data, body, a.pose_rig), []
        if a.baseline:
            older = jobs[1].result()
            gone = compare(items, detect(*older, body if older[0]["first"] == meta["first"] else None, a.pose_rig))
        shutil.copyfile(tmp / "samples.npz", a.out / "samples.npz")     # only now: it may be the baseline we just read

        shown = items[:a.max_items]
        for x in shown:
            x["frames"] = media.frames_for(x, meta["first"], meta["last"])
            if not x["low"] and not a.no_clips:
                x["clip"] = media.clip_frames(x, meta["first"], meta["last"])
        frames, first, rows = sorted({f for x in shown for f in x["frames"] + x.get("clip", [])}), meta["start"], []
        if frames:
            if a.ref:
                check_video(a.ref, "reference", meta, a.ref_offset)
                got = media.grab(a.ref, [f - first + a.ref_offset for f in frames], tmp / "ref")
                rows.append({n + first - a.ref_offset: p for n, p in got.items()})
            if a.render:
                check_video(a.render, "render", meta)
                rows.append({n + first: p for n, p in media.grab(a.render, [f - first for f in frames], tmp / "render").items()})
            else:
                (tmp / "shots").mkdir()
                try:
                    run_blender(exe, a.blend.resolve(), "blender_shots.py", (tmp / "shots").as_posix(), {"frames": frames})
                    rows.append({f: tmp / "shots" / f"{f}.jpg" for f in frames})
                except RuntimeError as e:
                    print(f"warning: no pictures of the animation. {e}")
                    rows.append({})
            media.make_strips(shown, meta, data, rows, a.out / "images")
    for x in items + gone:
        x.pop("spot", None)
    page = a.out / "report.html"
    report.write(page, a.blend.name, items, gone, meta, a.lang, bool(a.ref), bool(a.ref or a.render), bool(body))
    (a.out / "findings.json").write_text(json.dumps({"version": __version__, "file": a.blend.name, "findings": items, "gone": gone},
                                                    ensure_ascii=False, indent=1), encoding="utf-8")
    sure = [x for x in items if not x["low"]]
    print(f"{len(sure)} findings, {len(items) - len(sure)} low confidence" + (f", {len(gone)} gone since the baseline" if a.baseline else ""))
    print(page)
    return 2 if a.strict and sure else 0


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    try:
        return run(parse(argv))
    except (RuntimeError, subprocess.CalledProcessError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
