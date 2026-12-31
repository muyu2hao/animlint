"""One self-contained HTML file."""
import base64
import hashlib
import json
import re
from html import escape
from pathlib import Path

from .media import CLIP, CLIP_COLUMNS
from .names import readable

TEXT = {
    "zh": {"title": "动画质检报告", "pop": "动作突变", "twist": "绕自身扭转", "slide": "踩地打滑", "drag": "贴地拖动", "clip": "脚插进物体", "cross": "身体互相穿插", "wring": "肢体拧转", "off": "偏离原片", "swap": "左右可能做反",
           "frame": "第 {} 帧", "pop_v": "一帧转了 {:.0f}°", "twist_v": "一帧转了 {:.0f}°", "slide_v": "整段移动 {:.0f} 厘米", "drag_v": "整段移动 {:.0f} 厘米", "clip_v": "最深陷入 {:.0f} 厘米", "cross_v": "最深互穿 {:.0f} 厘米", "wring_v": "两端相差 {:.0f}°", "off_v": "画面上最多偏 {:.0f} 厘米", "swap_v": "画面上最多偏 {:.0f} 厘米，左右对调后就对上了", "elbow": "{}肘", "wrist": "{}手腕", "knee": "{}膝", "ankle": "{}脚踝", "arm": "双臂", "leg": "双腿", "sides2": ("左", "右"),
           "ring": "橙圈：原片里的位置　蓝圈：动画里的位置", "worst": "最严重在第 {} 帧", "time": "动画约 {:.1f} 秒处", "hidden": "镜头里被挡住", "new": "这一版新出现", "worse": "比上一版严重", "was_cm": "上一版 {:.0f} 厘米", "was_deg": "上一版 {:.0f}°",
           "intro": "共 {} 处值得看，另有 {} 处把握较低或镜头里看不到，折叠在最下面。图上的数字是帧号，深色底的那一帧最严重；蓝圈标出可疑部位，被挡住时也会画出来。", "rows2": "上排：原片　下排：动画", "solid": "物体：{}",
           "low": "把握较低或镜头里看不到的 {} 处（点开查看）", "bone": "骨骼：{}", "play": "播放", "pause": "暂停", "slow": "三分之一速度", "sides": "左：原片　右：动画",
           "kept": "沿用之前的判断", "past": "之前判过“不用改”或“误报”的", "paste": "粘贴之前的判断", "pasted": "已填入 {} 条", "none": "没有发现可疑的地方。这不代表动作和原片一致。", "more": "另有 {} 处没有配图，见 findings.json。",
           "gone": "和上一版相比，已消失 {} 处", "real": "真问题，要改", "skip": "有问题但不用改", "wrong": "误报", "copy": "复制我的判断", "copied": "已复制",
           "done": "已判断", "todo": "未判断", "limit": "只检查动作是否连贯、脚是否打滑或插进物体、身体是否互相穿插或拧转。姿势像不像原片，需要你对照图来看。",
           "limit1": "只检查动作是否连贯、脚是否打滑或插进物体、身体是否互相穿插或拧转，不判断姿势对不对。",
           "limit2": "和原片只比了肘、腕、膝、踝在画面上的位置。原片里的人是自动识别的，也会认错；朝镜头前后的偏差、躯干和手脚的朝向比不出来。"},
    "en": {"title": "Animation check", "pop": "Joint pop", "twist": "Twist along the bone", "slide": "Foot slide", "drag": "Foot skims the ground",
           "clip": "Foot inside an object", "cross": "Body parts pass through each other", "wring": "Limb wrung", "off": "Away from the reference", "swap": "Left and right may be exchanged", "frame": "Frame {}", "pop_v": "{:.0f}° in one frame", "twist_v": "{:.0f}° in one frame", "slide_v": "moves {:.0f} cm in total", "drag_v": "moves {:.0f} cm in total", "clip_v": "up to {:.0f} cm deep", "cross_v": "up to {:.0f} cm deep", "wring_v": "{:.0f}° between its two ends", "off_v": "up to {:.0f} cm away in the picture", "swap_v": "up to {:.0f} cm away in the picture, and a match once left and right are exchanged", "elbow": "{} elbow", "wrist": "{} wrist", "knee": "{} knee", "ankle": "{} ankle", "arm": "Both arms", "leg": "Both legs", "sides2": ("Left", "Right"),
           "ring": "Orange ring: where it is in the reference. Blue ring: where the animation has it.", "worst": "worst at frame {}", "time": "about {:.1f} s into the animation",
           "hidden": "Hidden from the camera", "new": "New in this version", "worse": "Worse than before", "was_cm": "{:.0f} cm in the previous version", "was_deg": "{:.0f}° in the previous version", "intro": "{} findings worth a look, and {} that are uncertain or out of sight, collapsed at the bottom. Numbers are frames; the dark one is the worst. The blue ring marks the body part, even when something covers it.",
           "rows2": "Top: reference. Bottom: animation.", "solid": "Object: {}", "low": "{} uncertain or out of sight (open to see them)", "bone": "Bone: {}", "play": "Play", "pause": "Pause", "slow": "one third speed", "sides": "Left: reference. Right: animation.",
           "kept": "Your earlier answer", "past": "Already answered \u201cleave it\u201d or \u201cfalse alarm\u201d", "paste": "Paste earlier answers", "pasted": "{} filled in",
           "none": "Nothing suspicious found. That does not mean the motion matches the reference.", "more": "{} more without pictures are in findings.json.",
           "gone": "{} findings from the previous version are gone", "real": "Real, fix it", "skip": "Real, leave it", "wrong": "False alarm",
           "copy": "Copy my answers", "copied": "Copied", "done": "Answered", "todo": "Not answered",
           "limit": "This checks smoothness, planted feet, clipping and wrung limbs only. Whether a pose matches the reference is for you to judge from the pictures.",
           "limit1": "This checks smoothness, planted feet, clipping and wrung limbs only, not whether the poses are right.",
           "limit2": "Only the elbows, wrists, knees and ankles were compared with the reference, and only as seen in the picture. The person in the reference is recognised automatically, which can go wrong too; errors towards or away from the camera, and the direction of the torso, hands and feet, do not show."},
}
CSS = """body{font:16px/1.65 "Microsoft YaHei",system-ui,sans-serif;margin:0 auto;max-width:1120px;padding:24px 20px 96px;background:#f5f6f7;color:#1d2329}
h1{font-size:26px;margin:0 0 6px}h2{font-size:18px;margin:0}section{background:#fff;border:1px solid #dde1e5;border-radius:8px;padding:16px;margin:16px 0}
header{display:flex;flex-wrap:wrap;gap:6px 12px;align-items:center}.tag{font-size:14px;padding:2px 10px;border-radius:4px;background:#e3e8ec;color:#3c4852}.tag.new,.tag.worse{background:#fde4e1;color:#8f1d12}
p{margin:8px 0 12px}img{width:100%;height:auto;display:block}.rows{font-size:14px;color:#3c4852;margin:0 0 4px}.b{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
button{font:inherit;padding:8px 16px;border:1px solid #aab3bb;border-radius:6px;background:#fff;color:inherit;cursor:pointer}button:hover{background:#eef2f5}
button.on{background:#12577a;border-color:#12577a;color:#fff}button:focus-visible,summary:focus-visible{outline:3px solid #58a9d0;outline-offset:2px}summary{cursor:pointer;padding:12px 0;font-weight:600}
.clip{max-width:620px;margin:14px 0 0}.clip canvas{width:100%;display:block;background:#e3e8ec}.bar{display:flex;gap:10px;align-items:center;flex-wrap:wrap;margin-top:6px}.bar input{flex:1;min-width:140px}.bar output{font-variant-numeric:tabular-nums;min-width:5em}.hot{color:#8f1d12;font-weight:600}
.kept{background:#dcebf3;color:#12577a}dialog{border:1px solid #aab3bb;border-radius:8px;padding:18px;width:min(640px,90vw)}textarea{width:100%;box-sizing:border-box;height:220px;font:14px/1.5 monospace;margin-bottom:10px}
footer{flex-wrap:wrap;position:fixed;left:0;right:0;bottom:0;background:#fff;border-top:1px solid #dde1e5;padding:10px 20px;display:flex;gap:14px;justify-content:center;align-items:center}"""
JS = """const D=document.body.dataset,K="animlint:"+D.key,$=q=>document.querySelector(q),S=[...document.querySelectorAll("section[data-t]")],M=S.filter(x=>!x.closest("#low"));
let s={};try{s=JSON.parse(localStorage.getItem(K)||"{}")}catch(e){}
const L=[...(S[0]?S[0].querySelectorAll(".b button"):[])].map(b=>b.textContent),get=x=>s[x.dataset.k]?.a,save=()=>{try{localStorage.setItem(K,JSON.stringify(s))}catch(e){}};
function draw(){S.forEach(x=>{x.querySelectorAll(".b button").forEach(b=>{const o=get(x)===b.textContent;b.classList.toggle("on",o);b.setAttribute("aria-pressed",o)});
let k=x.querySelector(".kept");const old=get(x)&&s[x.dataset.k].run!==D.run;if(old&&!k){k=document.createElement("span");k.className="tag kept";k.textContent=D.kept;x.querySelector("header").append(k)}else if(!old&&k)k.remove()});
$("#n").textContent=D.done+" "+M.filter(get).length+" / "+M.length}
function fold(){const p=$("#past"),m=$("#main");M.forEach((x,i)=>{const a=get(x),away=x.closest("#past");
if(!away&&a&&a!==L[0]&&s[x.dataset.k].run!==D.run)p.append(x);else if(away&&(!a||a===L[0]))m.insertBefore(x,M.slice(i+1).find(y=>y.parentNode===m)||null)});const n=p.querySelectorAll("section").length;p.hidden=!n;p.querySelector("summary span").textContent="("+n+")"}
S.forEach(x=>x.querySelectorAll(".b button").forEach(b=>b.onclick=()=>{const k=x.dataset.k;if(get(x)===b.textContent)delete s[k];else s[k]={a:b.textContent,run:D.run};save();draw();fold()}));
const flash=(b,t)=>{const o=b.dataset.o||(b.dataset.o=b.textContent);b.textContent=t;setTimeout(()=>b.textContent=o,1500)};
$("#c").onclick=async e=>{const b=e.target,t=S.filter(x=>M.includes(x)||get(x)).map(x=>x.dataset.t+": "+(get(x)||D.todo)).join("\\n");try{await navigator.clipboard.writeText(t)}catch(_){const a=document.createElement("textarea");a.value=t;document.body.append(a);a.select();document.execCommand("copy");a.remove()}flash(b,D.copied)};
$("#p").onclick=()=>{$("#d textarea").value="";$("#d").returnValue="";$("#d").showModal()};
$("#d").onclose=()=>{if($("#d").returnValue!=="ok")return;let n=0;for(const l of $("#d textarea").value.split(/\\r?\\n/)){const i=l.lastIndexOf(": "),k=l.slice(0,i).trim().split("#").pop(),a=l.slice(i+2).trim();if(i>0&&L.includes(a)&&S.some(x=>x.dataset.k===k)){s[k]={a,run:"pasted"};n++}}save();draw();fold();flash($("#p"),D.pasted.replace("{}",n))};
const still=matchMedia("(prefers-reduced-motion: reduce)").matches;
document.querySelectorAll(".clip").forEach(c=>{const v=c.dataset,[cv,bt,sl,out]=["canvas",".play","input","output"].map(q=>c.querySelector(q)),g=cv.getContext("2d"),im=new Image,N=+v.count,[h0,h1]=v.hot.split(",").map(Number);let timer=0,held=still;
const show=()=>{const n=+sl.value,f=+v.first+n,w=cv.width,h=cv.height;if(im.complete&&im.naturalWidth)g.drawImage(im,n%v.columns*w,Math.floor(n/v.columns)*h,w,h,0,0,w,h);out.textContent=D.frame.replace("{}",f);out.classList.toggle("hot",f>=h0&&f<=h1)};
const stop=()=>{clearInterval(timer);timer=0;bt.textContent=D.play},go=()=>{if(timer)return;timer=setInterval(()=>{sl.value=(+sl.value+1)%N;show()},3000/v.fps);bt.textContent=D.pause};
im.onload=show;bt.onclick=()=>{held=!!timer;timer?stop():go()};sl.oninput=()=>{held=true;stop();show()};show();
new IntersectionObserver(e=>{if(e.at(-1).isIntersecting){if(!im.src)im.src=v.src;if(!held)go()}else stop()},{threshold:.25}).observe(c)});
fold();draw()"""


def span(item, t):
    a, b = (item["frame"],) * 2 if item["kind"] in ("pop", "twist") else (item["start"], item["end"])
    return t["frame"].format(a if a == b else f"{a}–{b}")


def who_is(item, lang):
    """The body part, or both of them when two pass through each other."""
    if item["kind"] == "swap":
        return TEXT[lang][item["limb"]]
    if item["kind"] == "off":
        return TEXT[lang][item["joint"]].format(TEXT[lang]["sides2"][item["side"]])
    return " × ".join(readable(item[k], lang) for k in ("bone", "other") if item.get(k))


def card(item, meta, folder, t, lang, many, has_ref, has_video):
    bone = who_is(item, lang)
    who = f'{re.sub("^RIG[_-]", "", item["rig"])} · {bone}' if many else bone
    title = f'{span(item, t)} · {who} · {t[item["kind"]]}'
    tags = "".join(f'<span class="tag {c}">{t[c]}</span>' for c, on in (("new", item.get("status") == "new"), ("worse", item.get("status") == "worse"), ("hidden", item["hidden"])) if on)
    facts = [t[item["kind"] + "_v"].format(item["value"])]
    if item.get("before"):
        facts.append(t["was_" + item["unit"]].format(item["before"]))
    if item["kind"] not in ("pop", "twist"):
        facts.append(t["worst"].format(item["frame"]))
    if has_video:
        facts.append(t["time"].format((item["frame"] - meta["start"]) / meta["fps"]))
    if item.get("solid"):
        facts.append(t["solid"].format(item["solid"]))
    facts.append(t["bone"].format(" × ".join(item[k] for k in ("bone", "other") if item.get(k))))
    # An answer belongs to exactly this finding: other frames, another size or a new view count as a new one.
    exact = [item.get(k) for k in ("rig", "bone", "kind", "start", "end", "frame", "value", "solid", "hidden")] + ([item["other"]] if item.get("other") else [])
    key = hashlib.sha1(json.dumps(exact).encode()).hexdigest()[:10]
    text = f'{title} · {facts[0]} · {item["bone"]} #{key}'
    picture = ""
    if item.get("image"):
        raw = base64.b64encode((folder / item["image"]).read_bytes()).decode()
        note = t["rows2"] + ("　" + t["ring"] if item["kind"] in ("off", "swap") else "")
        rows = f'<p class="rows">{note}</p>' if has_ref else ""
        picture = f'{rows}<div class="im"><img alt="{escape(title)}" src="data:image/jpeg;base64,{raw}"></div>'
    if item.get("sheet"):
        raw = base64.b64encode((folder / item["sheet"]).read_bytes()).decode()
        c = item["clip"]
        hot = (item["start"], item["end"])
        picture += (f'<div class="clip" data-first="{c[0]}" data-count="{len(c)}" data-hot="{hot[0]},{hot[1]}" data-fps="{meta["fps"]}" data-columns="{CLIP_COLUMNS}" data-src="data:image/jpeg;base64,{raw}">'
                    + (f'<p class="rows">{t["sides"]}</p>' if has_ref else "") +
                    f'<canvas width="{CLIP * (2 if has_ref else 1)}" height="{CLIP}" role="img" aria-label="{escape(title)}"></canvas>'
                    f'<div class="bar"><button class="play">{t["play"]}</button><input type="range" min="0" max="{len(c) - 1}" value="0" aria-label="{escape(span(item, t))}"><output></output><span>{t["slow"]}</span></div></div>')
    return (f'<section data-k="{key}" data-t="{escape(text)}"><header><h2>{escape(title)}</h2>{tags}</header><p>{escape(" · ".join(facts))}</p>{picture}'
            f'<div class="b"><button>{t["real"]}</button><button>{t["skip"]}</button><button>{t["wrong"]}</button></div></section>')


def write(path, name, items, gone, meta, lang, has_ref, has_video, has_pose=False):
    t, path = TEXT[lang], Path(path)
    shown = [x for x in items if x.get("image") or x.get("frames")]
    many = len({x["rig"] for x in items}) > 1
    run = hashlib.sha1(json.dumps(items, sort_keys=True).encode()).hexdigest()[:12]
    low_count = sum(x["low"] for x in items)
    main, low = ([card(x, meta, path.parent, t, lang, many, has_ref, has_video) for x in shown if x["low"] == weak] for weak in (False, True))
    body = f'<h1>{t["title"]} · {escape(name)}</h1>'
    body += f'<p>{t["intro"].format(len(items) - low_count, low_count)}</p>' if items else f'<p>{t["none"]}</p>'
    body += f'<p>{t["limit" if has_ref else "limit1"]}</p>'
    if has_pose:
        body += f'<p>{t["limit2"]}</p>'
    body += f'<div id="main">{"".join(main)}</div><details id="past" hidden><summary>{t["past"]} <span></span></summary></details>'
    if low:
        body += f'<details id="low"><summary>{t["low"].format(len(low))}</summary>{"".join(low)}</details>'
    if len(shown) < len(items):
        body += f'<p>{t["more"].format(len(items) - len(shown))}</p>'
    if gone:
        rows = "".join(f'<li>{escape(span(x, t))} · {escape(who_is(x, lang))} · {t[x["kind"]]}</li>' for x in gone)
        body += f'<details><summary>{t["gone"].format(len(gone))}</summary><ul>{rows}</ul></details>'
    path.write_text(f'<!DOCTYPE html><html lang="{"zh-CN" if lang == "zh" else "en"}"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                    f'<title>{t["title"]} · {escape(name)}</title><style>{CSS}</style></head><body data-key="{escape(name)}" data-run="{run}" data-kept="{t["kept"]}" data-play="{t["play"]}" data-pause="{t["pause"]}" data-frame="{t["frame"]}" data-pasted="{t["pasted"]}" data-copy="{t["copy"]}" data-done="{t["done"]}" data-todo="{t["todo"]}" data-copied="{t["copied"]}">'
                    f'{body}<footer><span id="n" aria-live="polite"></span><button id="c">{t["copy"]}</button><button id="p">{t["paste"]}</button></footer>'
                    f'<dialog id="d"><form method="dialog"><textarea aria-label="{t["paste"]}"></textarea><button value="ok">{t["paste"]}</button></form></dialog>'
                    f'<script>{JS}</script></body></html>', encoding="utf-8")
