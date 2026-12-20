"""One self-contained HTML file."""
import base64
import hashlib
import json
from html import escape
from pathlib import Path

TEXT = {
    "zh": {"title": "动画质检报告", "pop": "动作突变", "twist": "绕自身扭转", "slide": "踩地打滑", "drag": "贴地拖动", "clip": "脚插进物体",
           "frame": "第 {} 帧", "pop_v": "一帧转了 {:.0f}°", "twist_v": "一帧转了 {:.0f}°", "slide_v": "整段移动 {:.0f} 厘米", "drag_v": "整段移动 {:.0f} 厘米", "clip_v": "最深陷入 {:.0f} 厘米", "worst": "最严重在第 {} 帧", "time": "动画约 {:.1f} 秒处", "hidden": "镜头里被挡住", "new": "这一版新出现",
           "intro": "共 {} 处值得看，另有 {} 处把握较低，折叠在最下面。图上的数字是帧号，深色底的那一帧最严重；蓝圈标出可疑部位，被挡住时也会画出来。", "rows2": "上排：原片　下排：动画", "solid": "物体：{}",
           "low": "把握较低的 {} 处（多半不用改，点开查看）", "none": "没有发现可疑的地方。这不代表动作和原片一致。", "more": "另有 {} 处没有配图，见 findings.json。",
           "gone": "和上一版相比，已消失 {} 处", "real": "真问题，要改", "skip": "有问题但不用改", "wrong": "误报", "copy": "复制我的判断", "copied": "已复制",
           "done": "已判断", "todo": "未判断", "limit": "只检查动作本身是否连贯、脚是否打滑或插进物体。姿势像不像原片，需要你对照图来看。",
           "limit1": "只检查动作本身是否连贯、脚是否打滑或插进物体，不判断姿势对不对。"},
    "en": {"title": "Animation check", "pop": "Joint pop", "twist": "Twist along the bone", "slide": "Foot slide", "drag": "Foot skims the ground",
           "clip": "Foot inside an object", "frame": "Frame {}", "pop_v": "{:.0f}° in one frame", "twist_v": "{:.0f}° in one frame", "slide_v": "moves {:.0f} cm in total", "drag_v": "moves {:.0f} cm in total", "clip_v": "up to {:.0f} cm deep", "worst": "worst at frame {}", "time": "about {:.1f} s into the animation",
           "hidden": "Hidden from the camera", "new": "New in this version", "intro": "{} findings worth a look, and {} with low confidence, collapsed at the bottom. Numbers are frames; the dark one is the worst. The blue ring marks the body part, even when something covers it.",
           "rows2": "Top: reference. Bottom: animation.", "solid": "Object: {}", "low": "{} low-confidence findings (usually fine; open to see them)",
           "none": "Nothing suspicious found. That does not mean the motion matches the reference.", "more": "{} more without pictures are in findings.json.",
           "gone": "{} findings from the previous version are gone", "real": "Real, fix it", "skip": "Real, leave it", "wrong": "False alarm",
           "copy": "Copy my answers", "copied": "Copied", "done": "Answered", "todo": "Not answered",
           "limit": "This checks smoothness, planted feet and clipping only. Whether a pose matches the reference is for you to judge from the pictures.",
           "limit1": "This checks smoothness, planted feet and clipping only, not whether the poses are right."},
}
CSS = """body{font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif;margin:0 auto;max-width:1120px;padding:24px 20px 96px;background:#f5f6f7;color:#1d2329}
h1{font-size:26px;margin:0 0 6px}h2{font-size:18px;margin:0}section{background:#fff;border:1px solid #dde1e5;border-radius:8px;padding:16px;margin:16px 0}
header{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center}.tag{font-size:14px;padding:2px 10px;border-radius:4px;background:#e3e8ec;color:#3c4852}.tag.new{background:#fde4e1;color:#8f1d12}
p{margin:8px 0 12px}img{width:100%;height:auto;display:block}.rows{font-size:14px;color:#3c4852;margin:0 0 4px}.b{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
button{font:inherit;padding:8px 16px;border:1px solid #aab3bb;border-radius:6px;background:#fff;color:inherit;cursor:pointer}button:hover{background:#eef2f5}
button.on{background:#12577a;border-color:#12577a;color:#fff}button:focus-visible,summary:focus-visible{outline:3px solid #58a9d0;outline-offset:2px}summary{cursor:pointer;padding:12px 0;font-weight:600}
footer{position:fixed;left:0;right:0;bottom:0;background:#fff;border-top:1px solid #dde1e5;padding:10px 20px;display:flex;gap:14px;justify-content:center;align-items:center}"""
JS = """const K="animlint:"+document.body.dataset.key,S=[...document.querySelectorAll("section[data-t]")],M=S.filter(x=>!x.closest("details")),D=document.body.dataset;let s={};
try{s=JSON.parse(localStorage.getItem(K)||"{}")}catch(e){}
function draw(){S.forEach(x=>x.querySelectorAll("button").forEach(b=>{const o=s[x.dataset.t]===b.textContent;b.classList.toggle("on",o);b.setAttribute("aria-pressed",o)}));
document.getElementById("n").textContent=D.done+" "+M.filter(x=>s[x.dataset.t]).length+" / "+M.length}
S.forEach(x=>x.querySelectorAll("button").forEach(b=>b.onclick=()=>{const t=x.dataset.t;if(s[t]===b.textContent)delete s[t];else s[t]=b.textContent;try{localStorage.setItem(K,JSON.stringify(s))}catch(e){}draw()}));
document.getElementById("c").onclick=async e=>{const t=S.filter(x=>M.includes(x)||s[x.dataset.t]).map(x=>x.dataset.t+": "+(s[x.dataset.t]||D.todo)).join("\\n");try{await navigator.clipboard.writeText(t)}catch(_){const a=document.createElement("textarea");a.value=t;document.body.append(a);a.select();document.execCommand("copy");a.remove()}const b=e.target,o=D.copy;b.textContent=D.copied;setTimeout(()=>b.textContent=o,1500)};draw()"""


def span(item, t):
    a, b = (item["frame"],) * 2 if item["kind"] in ("pop", "twist") else (item["start"], item["end"])
    return t["frame"].format(a if a == b else f"{a}–{b}")


def card(item, meta, folder, t, many, has_ref, has_video):
    who = f'{item["rig"]} · {item["bone"]}' if many else item["bone"]
    title = f'{span(item, t)} · {who} · {t[item["kind"]]}'
    tags = "".join(f'<span class="tag {c}">{t[c]}</span>' for c, on in (("new", item.get("status") == "new"), ("hidden", item["hidden"])) if on)
    facts = [t[item["kind"] + "_v"].format(item["value"])]
    if item["kind"] not in ("pop", "twist"):
        facts.append(t["worst"].format(item["frame"]))
    if has_video:
        facts.append(t["time"].format((item["frame"] - meta["start"]) / meta["fps"]))
    if item.get("solid"):
        facts.append(t["solid"].format(item["solid"]))
    picture = ""
    if item.get("image"):
        raw = base64.b64encode((folder / item["image"]).read_bytes()).decode()
        rows = f'<p class="rows">{t["rows2"]}</p>' if has_ref else ""
        picture = f'{rows}<div class="im"><img alt="{escape(title)}" src="data:image/jpeg;base64,{raw}"></div>'
    return (f'<section data-t="{escape(title)}"><header><h2>{escape(title)}</h2>{tags}</header><p>{escape(" · ".join(facts))}</p>{picture}'
            f'<div class="b"><button>{t["real"]}</button><button>{t["skip"]}</button><button>{t["wrong"]}</button></div></section>')


def write(path, name, items, gone, meta, lang, low_kinds, has_ref, has_video):
    t, path = TEXT[lang], Path(path)
    shown = [x for x in items if x.get("image") or x.get("frames")]
    many = len({x["rig"] for x in items}) > 1
    key = hashlib.sha1(json.dumps([name, items], sort_keys=True).encode()).hexdigest()[:12]     # answers belong to one result
    low_count = sum(x["kind"] in low_kinds for x in items)
    main = [card(x, meta, path.parent, t, many, has_ref, has_video) for x in shown if x["kind"] not in low_kinds]
    low = [card(x, meta, path.parent, t, many, has_ref, has_video) for x in shown if x["kind"] in low_kinds]
    body = f'<h1>{t["title"]} · {escape(name)}</h1>'
    body += f'<p>{t["intro"].format(len(items) - low_count, low_count)}</p>' if items else f'<p>{t["none"]}</p>'
    body += f'<p>{t["limit" if has_ref else "limit1"]}</p>' + "".join(main)
    if low:
        body += f'<details><summary>{t["low"].format(len(low))}</summary>{"".join(low)}</details>'
    if len(shown) < len(items):
        body += f'<p>{t["more"].format(len(items) - len(shown))}</p>'
    if gone:
        rows = "".join(f'<li>{escape(span(x, t))} · {escape(x["bone"])} · {t[x["kind"]]}</li>' for x in gone)
        body += f'<details><summary>{t["gone"].format(len(gone))}</summary><ul>{rows}</ul></details>'
    path.write_text(f'<!DOCTYPE html><html lang="{"zh-CN" if lang == "zh" else "en"}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                    f'<title>{t["title"]} · {escape(name)}</title><style>{CSS}</style></head><body data-key="{key}" data-copy="{t["copy"]}" data-done="{t["done"]}" data-todo="{t["todo"]}" data-copied="{t["copied"]}">'
                    f'{body}<footer><span id="n" aria-live="polite"></span><button id="c">{t["copy"]}</button></footer><script>{JS}</script></body></html>', encoding="utf-8")
