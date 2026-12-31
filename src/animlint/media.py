"""Still frames, camera projection and the side-by-side strips."""
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

TILE = 250
CLIP, CLIP_MAX, CLIP_COLUMNS = 260, 45, 6      # clip tile size, longest clip, cells per row


def probe(video):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames", "-of", "json", str(video)],
                         capture_output=True, text=True, check=True).stdout
    s = json.loads(out)["streams"][0]
    a, b = map(int, s["r_frame_rate"].split("/"))
    return {"size": (s["width"], s["height"]), "fps": a / b if b else 0, "frames": int(s.get("nb_frames") or 0)}


def grab(video, numbers, folder, batch=40):
    """Decode the given 0-based frames. Returns {number: path}. ffmpeg rejects very long select expressions, hence ranges and batches."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    numbers = sorted({n for n in numbers if n >= 0})
    ranges, errors = [], []
    for n in numbers:
        if ranges and n == ranges[-1][1] + 1:
            ranges[-1][1] = n
        else:
            ranges.append([n, n])

    def one(chunk):
        part = [n for a, b in chunk for n in range(a, b + 1)]
        pick = "+".join(f"between(n\\,{a}\\,{b})" for a, b in chunk)
        done = subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", f"select='{pick}',scale=out_range=full", "-fps_mode", "passthrough",
                               "-frames:v", str(len(part)), "-q:v", "3", str(folder / f"{part[0]}_%03d.jpg")],
                              capture_output=True, text=True, encoding="utf-8", errors="replace")
        errors.append(done.stderr)
        return {n: p for i, n in enumerate(part) if (p := folder / f"{part[0]}_{i + 1:03d}.jpg").exists()}
    found = {}
    with ThreadPoolExecutor(3) as pool:
        for part in pool.map(one, [ranges[i:i + batch] for i in range(0, len(ranges), batch)]):
            found.update(part)
    if numbers and not found:           # frames past the end are fine, an unreadable video is not
        raise RuntimeError(f"ffmpeg could not read any frame of {video}: {errors[0].strip()[:500]}")
    return found


def project(cam, res, matrix, points):
    """World points to normalised image coordinates (0..1, y down)."""
    w, h = res
    local = np.c_[points, np.ones(len(points))] @ np.linalg.inv(matrix).T
    x, y, z = local[:, 0], local[:, 1], -local[:, 2]
    sensor = cam["sensor"]
    if cam["type"] == "PANO":
        if cam["panorama"] != "FISHEYE_LENS_POLYNOMIAL":
            return None
        radius = np.linspace(0, sensor, 4000)
        angle = np.abs(sum(k * radius ** i for i, k in enumerate(cam["poly"])))
        turn = np.flatnonzero(np.diff(angle) <= 0)
        end = turn[0] + 1 if len(turn) else len(angle)
        r, phi = np.interp(np.arctan2(np.hypot(x, y), z), angle[:end], radius[:end]), np.arctan2(y, x)
        u, v, size, side = r * np.cos(phi), r * np.sin(phi), sensor, w
    else:
        vertical = cam["fit"] == "VERTICAL" or (cam["fit"] == "AUTO" and h > w)
        side = h if vertical else w
        if cam["type"] == "ORTHO":
            u, v, size = x, y, cam["ortho"]
        else:
            size = cam["sensor_height"] if cam["fit"] == "VERTICAL" else sensor
            z = np.where(z > 1e-6, z, np.nan)
            u, v = cam["lens"] * x / z, cam["lens"] * y / z
    px = (u / size - cam["shift"][0]) * side + w / 2
    # Blender scales the vertical shift of panoramic cameras by the image height, of other cameras by the fitted side
    py = h / 2 - v / size * side + cam["shift"][1] * (h if cam["type"] == "PANO" else side)
    return np.c_[px / w, py / h]


def window(uv, aspect):
    """Square crop around the character, in image-height units."""
    good = uv[np.isfinite(uv).all(1)] if uv is not None else np.empty((0, 2))
    if not len(good):
        return None
    p = good * [aspect, 1]
    lo, hi = p.min(0), p.max(0)
    size = min(max((hi - lo).max() * 1.45, 0.16), 1, aspect)
    cx, cy = (lo + hi) / 2
    return np.clip(cx, size / 2, aspect - size / 2) - size / 2, np.clip(cy, size / 2, 1 - size / 2) - size / 2, size


FONT = ImageFont.load_default(17)
HEAD = 26


def cut(path, crop, size):
    """One square tile: the crop, or the whole frame when there is none."""
    with Image.open(path) as im:
        im = im.convert("RGB")
        if crop:
            x, y, s = (v * im.height for v in crop)
            return im.crop((int(x), int(y), int(x + s), int(y + s))).resize((size, size))
        im.thumbnail((size, size))
        tile = Image.new("RGB", (size, size), "#e3e8ec")
        tile.paste(im, ((size - im.width) // 2, (size - im.height) // 2))
        return tile


def strip(rows, frames, crops, marks, focus, wants=None):
    """rows: [{frame: path}], top to bottom. The last row carries the marker; `wants` marks where the reference has the joint, on every row."""
    sheet = Image.new("RGB", (len(frames) * (TILE + 4) - 4, HEAD + len(rows) * (TILE + 4) - 4), "white")
    draw = ImageDraw.Draw(sheet)
    for c, f in enumerate(frames):
        x0 = c * (TILE + 4)
        if f == focus:
            draw.rectangle((x0, 0, x0 + TILE - 1, HEAD - 3), fill="#12577a")
        draw.text((x0 + 6, 2), str(f), fill="white" if f == focus else "#1d2329", font=FONT)
        for r, images in enumerate(rows):
            at = (c * (TILE + 4), HEAD + r * (TILE + 4))
            if f not in images:
                draw.rectangle((*at, at[0] + TILE, at[1] + TILE), fill="#e3e8ec")
                continue
            tile = cut(images[f], crops[f], TILE)
            if r == len(rows) - 1 and crops[f] and marks[f] is not None and np.isfinite(marks[f]).all():
                x, y, s = crops[f]
                u, v = (marks[f] - [x, y]) * TILE / s
                ImageDraw.Draw(tile).ellipse((u - 22, v - 22, u + 22, v + 22), outline="#00e5ff", width=3)
            if crops[f] and wants and wants.get(f) is not None:
                x, y, s = crops[f]
                u, v = (wants[f] - [x, y]) * TILE / s
                ImageDraw.Draw(tile).ellipse((u - 13, v - 13, u + 13, v + 13), outline="#ff8a00", width=3)
            sheet.paste(tile, at)
    return sheet


def frames_for(item, first, last):
    if item["kind"] in ("pop", "twist"):
        picks = [item["frame"] + k for k in (-4, -1, 0, 1, 4)]
    else:
        picks = [round(v) for v in np.linspace(item["start"], item["end"], 5)]
        inner = range(1, 4) if item["start"] < item["frame"] < item["end"] else range(5)
        picks[min(inner, key=lambda i: abs(picks[i] - item["frame"]))] = item["frame"]      # always show the worst frame
    return sorted({min(max(int(f), first), last) for f in picks})


def clip_frames(item, first, last):
    """Every frame around the problem, for the slow-motion clip."""
    if item["kind"] in ("pop", "twist"):
        a, b = item["start"] - 10, item["end"] + 10
    else:
        a, b = item["start"] - 4, item["end"] + 4
    if b - a >= CLIP_MAX:
        a = max(a, min(item["frame"] - CLIP_MAX // 2, b - CLIP_MAX + 1))
        b = a + CLIP_MAX - 1
    return list(range(max(a, first), min(b, last) + 1))


def clip_sheet(rows, frames, crop):
    """All clip frames in one image, left to right and top to bottom. Each cell holds reference | animation."""
    wide = len(rows) * CLIP
    sheet = Image.new("RGB", (wide * CLIP_COLUMNS, CLIP * -(-len(frames) // CLIP_COLUMNS)), "#e3e8ec")
    for n, f in enumerate(frames):
        for r, images in enumerate(rows):
            if f in images:
                sheet.paste(cut(images[f], crop, CLIP), (n % CLIP_COLUMNS * wide + r * CLIP, n // CLIP_COLUMNS * CLIP))
    return sheet


def make_strips(items, meta, data, rows, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    aspect = meta["res"][0] / meta["res"][1]

    def place(item, f):
        r = next(i for i, g in enumerate(meta["rigs"]) if g["name"] == item["rig"])
        i = f - meta["first"]
        k = data["lens"][i]
        uv = project(meta["cameras"][k], meta["res"], data["camera"][i], data[f"pos{r}"][i]) if k >= 0 else None
        return uv, meta["rigs"][r]["bones"].index(item["bone"])

    def make(item):
        crops, marks, wants, spot = {}, {}, {}, item.get("spot")
        for f in item["frames"]:
            uv, j = place(item, f)
            crops[f] = window(uv, aspect)
            marks[f] = uv[j] * [aspect, 1] if uv is not None else None
            if spot is not None:        # a joint: mark it where it is, and where the reference has it
                here = spot.get(str(f))
                marks[f], wants[f] = (np.multiply(p, [aspect, 1]) for p in here) if here else (None, None)
        item["image"] = f"{folder.name}/{item['id']:03d}.jpg"
        strip(rows, item["frames"], crops, marks, item["frame"], wants).save(folder / f"{item['id']:03d}.jpg", quality=85)
        if item.get("clip"):            # one fixed crop, so that only the character and the camera move
            boxes = [uv for uv, _ in (place(item, f) for f in item["clip"]) if uv is not None]
            crop = None
            if boxes:
                spots = np.concatenate(boxes) * [aspect, 1]
                if np.nanmax(np.nanmax(spots, 0) - np.nanmin(spots, 0)) <= min(1, aspect):      # else a cut or a long way: whole frame
                    crop = window(np.concatenate(boxes), aspect)
            item["sheet"] = f"{folder.name}/{item['id']:03d}-clip.jpg"
            clip_sheet(rows, item["clip"], crop).save(folder / f"{item['id']:03d}-clip.jpg", quality=78)
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(make, items))
