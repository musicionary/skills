#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["weasyprint>=62", "pillow>=10.1", "numpy>=1.26"]
# ///
"""yt-to-pdf: turn a YouTube video into a tablet-friendly PDF.

Subcommands (the heavy lifting happens here, on disk, so the model only ever
sees compact artifacts):

  fetch  URL            metadata + captions + candidate frames + contact sheets
  chunks WORKDIR        transcript chunks with kept-frame markers inline
  build  WORKDIR        doc parts -> PDF -> iCloud Drive, plus quality report

Pure logic (parsing, dedupe, verdict, ...) is kept in small functions at the top
so tests can import them without yt-dlp, ffmpeg or pango.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HOME = Path.home()
STATE_DIR = HOME / ".yt-to-pdf"
STATE_FILE = STATE_DIR / "processed.json"
DEFAULT_OUTDIR = HOME / "Library/Mobile Documents/com~apple~CloudDocs/Reading/Videos"

# ---------------------------------------------------------------- pure logic

VISUAL_RE = re.compile(
    r"\b(as you can see|you can see (here|that|on|in)|on (the )?(screen|slide)|"
    r"(this|that|the next|next) (slide|diagram|chart|graph|figure|picture|image|code|table)|"
    r"look(ing)? at (this|the|here)|shown (here|above|below)|let me show|here on the)\b",
    re.IGNORECASE,
)


def fmt_time(sec: float) -> str:
    sec = int(max(0, sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _parse_ts(ts: str) -> float:
    parts = ts.strip().replace(",", ".").split(":")
    parts = [float(p) for p in parts]
    while len(parts) < 3:
        parts.insert(0, 0.0)
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def parse_vtt(text: str, rollup: bool = False) -> list[dict]:
    """Parse WebVTT into [{'t': start_seconds, 'text': str}].

    With rollup=True (YouTube auto-captions) lines repeated from the previous
    cue are dropped, since those captions scroll the previous line upward.
    """
    cues: list[dict] = []
    prev_lines: list[str] = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n")):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        idx = next((i for i, ln in enumerate(lines) if "-->" in ln), None)
        if idx is None:
            continue
        start = _parse_ts(lines[idx].split("-->")[0])
        clean: list[str] = []
        for raw in lines[idx + 1 :]:
            ln = html.unescape(re.sub(r"<[^>]+>", "", raw))
            ln = re.sub(r"\s+", " ", ln).strip()
            if ln:
                clean.append(ln)
        new = [ln for ln in clean if not (rollup and ln in prev_lines)]
        prev_lines = clean or prev_lines
        if new:
            cues.append({"t": start, "text": " ".join(new)})
    return cues


def group_segments(cues: list[dict], span: float = 20.0) -> list[dict]:
    """Merge cues into ~span-second segments so the model reads paragraphs, not fragments."""
    segs: list[dict] = []
    for c in cues:
        if segs and c["t"] - segs[-1]["t"] < span:
            segs[-1]["text"] += " " + c["text"]
        else:
            segs.append({"t": c["t"], "text": c["text"]})
    return segs


def word_count(s: str) -> int:
    return len(re.findall(r"\w+", s))


def chunk_segments(segs: list[dict], chapters: list[dict], max_words: int = 5000) -> list[list[dict]]:
    """Split segments into chunks; prefer cutting at chapter starts once a chunk is 60% full."""
    chapter_starts = sorted(c["start_time"] for c in chapters)
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    words = 0
    for seg in segs:
        w = word_count(seg["text"])
        at_chapter = cur and any(cur[-1]["t"] < cs <= seg["t"] for cs in chapter_starts)
        if cur and (words + w > max_words or (at_chapter and words >= 0.6 * max_words)):
            chunks.append(cur)
            cur, words = [], 0
        cur.append(seg)
        words += w
    if cur:
        chunks.append(cur)
    return chunks


def plan_candidate_times(scene_times: list[float], duration: float, interval: float = 60.0,
                         offset: float = 1.0) -> list[float]:
    """Scene-change frames (shifted slightly past the transition) plus an interval backstop
    wherever no scene frame lies within half an interval."""
    times = sorted({round(min(max(t + offset, 0.5), max(duration - 0.5, 0.5)), 2) for t in scene_times})
    k = interval / 2
    t = interval / 2
    while t < duration - 1:
        if not any(abs(t - x) < k for x in times):
            times.append(round(t, 2))
        t += interval
    return sorted(times)


def select_frame_samples(frames, step: float, duration: float, *, pixel_delta: int = 30,
                         motion_freq: float = 0.15, cut: float = 0.01,
                         major_cut: float = 0.05) -> tuple[list[int], int]:
    """Pick one sample per distinct on-screen state.

    `frames` is an (n, height, width) uint8 array of grayscale samples taken every `step` seconds.
    Slides are mostly white, so a new slide changes only a few percent of pixels: compare pixels,
    ignoring those that change constantly (a speaker or webcam). Returns (sample indices, cut count).
    """
    import numpy as np

    n = len(frames)
    if n < 2:
        return list(range(n)), 0
    a = frames.astype(np.int16)
    changed = np.abs(np.diff(a, axis=0)) > pixel_delta
    mask = changed.mean(axis=0) <= motion_freq
    area = max(int(mask.sum()), 1)

    def fraction(diff) -> float:
        return int((diff & mask).sum()) / area

    amounts = [fraction(d) for d in changed]

    def runs(threshold: float):
        edges = [0, *(i + 1 for i, x in enumerate(amounts) if x > threshold), n]
        # The second-to-last sample of a run: builds are complete, and it is clear of the transition.
        return [(start, end, end - 2) for start, end in zip(edges, edges[1:]) if end - start >= 2]

    cuts = sum(x > cut for x in amounts)
    stable = [pick for _, _, pick in runs(cut)]
    # An animated or shimmering slide never settles, but a new screen should still get one frame.
    stable += [pick for start, end, pick in runs(major_cut) if not any(start <= i < end for i in stable)]
    # Backstop for long stretches that never settle.
    times = plan_candidate_times([i * step for i in stable], duration, offset=0.0)
    picks: list[int] = []
    for i in sorted({min(max(round(t / step), 0), n - 1) for t in times}):
        if any(fraction(np.abs(a[i] - a[j]) > pixel_delta) <= cut for j in picks[-3:]):
            continue
        picks.append(i)
    return picks, cuts


def thin_evenly(items: list, cap: int) -> list:
    if len(items) <= cap:
        return list(items)
    if cap <= 0:
        return []
    step = (len(items) - 1) / (cap - 1) if cap > 1 else 0
    return [items[round(i * step)] for i in range(cap)]


def find_visual_mentions(segs: list[dict]) -> list[float]:
    return [s["t"] for s in segs if VISUAL_RE.search(s["text"])]


def compute_verdict(*, candidates: int, kept: int, cap_hit: bool, height: int,
                    duration: float, mention_times: list[float], kept_times: list[float],
                    window: float = 25.0) -> dict:
    """Return {'verdict': good|partial|poor, 'reasons': [...], 'stats': {...}}."""
    reasons: list[str] = []
    minutes = max(duration / 60.0, 1.0)
    per_min = candidates / minutes
    talking_head = per_min < 0.3
    missed = [t for t in mention_times if not any(-window <= k - t <= window for k in kept_times)]
    missed_ratio = (len(missed) / len(mention_times)) if mention_times else 0.0
    level = 0  # 0 good, 1 partial, 2 poor

    if talking_head:
        reasons.append(f"Mostly static video ({candidates} distinct frames over {fmt_time(duration)}): "
                       "few images is expected, not a failure.")
    if cap_hit:
        reasons.append("Candidate cap was hit, so some relevant frames were probably dropped. "
                       "Re-run with a higher --max-frames.")
        level = max(level, 1)
    if height and height < 480:
        reasons.append(f"Source video is only {height}p; text inside frames may be hard to read.")
        level = max(level, 2 if height < 360 else 1)
    if len(mention_times) >= 3 and missed_ratio > 0.5:
        level = 2
    elif len(mention_times) >= 3 and missed_ratio > 0.25:
        level = max(level, 1)
    if mention_times and missed:
        stamps = ", ".join(fmt_time(t) for t in missed[:6])
        reasons.append(f"{len(missed)} of {len(mention_times)} spots where the speaker refers to something "
                       f"on screen have no image nearby (e.g. {stamps}).")
    if not talking_head and kept == 0:
        reasons.append("Video looks visual but no frames were kept.")
        level = max(level, 2)
    if not reasons:
        reasons.append("Frames were found, curated, and line up with on-screen references.")
    return {
        "verdict": ["good", "partial", "poor"][level],
        "reasons": reasons,
        "stats": {"candidates": candidates, "kept": kept, "candidates_per_min": round(per_min, 2),
                  "talking_head": talking_head, "visual_mentions": len(mention_times),
                  "mentions_without_image": len(missed), "height": height, "cap_hit": cap_hit},
    }


def safe_filename(s: str, limit: int = 150) -> str:
    s = re.sub(r"[\\/:*?\"<>|\x00-\x1f]", "", s)
    s = re.sub(r"\s+", " ", s).strip(" .")
    return s[:limit].rstrip(" .") or "video"


def md_inline(text: str) -> str:
    """Escape HTML, then allow `code` and **bold** only."""
    t = html.escape(text, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", t)


def render_html(meta: dict, sections: list[dict], frames: dict[str, Path], captions: dict[str, str]) -> str:
    vid = meta["id"]
    link = lambda t: f"https://youtu.be/{vid}?t={int(t)}"  # noqa: E731
    toc = "".join(
        f'<li><a href="#s{i}">{html.escape(s["title"])}</a></li>' for i, s in enumerate(sections, 1)
    )
    body: list[str] = []
    for i, s in enumerate(sections, 1):
        body.append(f'<section><h2 id="s{i}">{html.escape(s["title"])}</h2>'
                    f'<p class="ts"><a href="{link(s["start"])}">&#9654; {fmt_time(s["start"])}</a></p>')
        for b in s["blocks"]:
            kind = b["type"]
            if kind == "p":
                body.append(f'<p>{md_inline(b["text"])}</p>')
            elif kind == "h3":
                body.append(f'<h3>{html.escape(b["text"])}</h3>')
            elif kind == "ul":
                body.append("<ul>" + "".join(f"<li>{md_inline(x)}</li>" for x in b["items"]) + "</ul>")
            elif kind == "img":
                cap = b.get("caption") or captions.get(b["id"], "")
                fc = f"<figcaption>{md_inline(cap)}</figcaption>" if cap else ""
                body.append(f'<figure><img src="{frames[b["id"]].as_uri()}">{fc}</figure>')
        body.append("</section>")
    dur = fmt_time(meta.get("duration", 0))
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{html.escape(meta['title'])}</title>
<style>{CSS}</style></head><body>
<header><h1>{html.escape(meta['title'])}</h1>
<p class="meta">{html.escape(meta.get('channel', ''))} &middot; {dur}</p>
<p class="meta"><a href="{html.escape(meta['url'])}">{html.escape(meta['url'])}</a></p></header>
<nav><h2 class="toc-title">Contents</h2><ol>{toc}</ol></nav>
{''.join(body)}</body></html>"""


CSS = """
@page { size: 6in 8in; margin: 0.5in 0.45in 0.55in; @bottom-center { content: counter(page); font: 9pt sans-serif; color: #888; } }
html { font-family: 'Charter','Iowan Old Style',Georgia,serif; font-size: 11.5pt; line-height: 1.5; color: #111; }
body { margin: 0; }
h1 { font-size: 21pt; line-height: 1.2; margin: 0 0 .3em; }
.meta { font: 9.5pt sans-serif; color: #555; margin: .1em 0; word-break: break-all; }
nav { page-break-after: always; margin-top: 1.2em; }
.toc-title { font: 600 13pt sans-serif; }
nav ol { padding-left: 1.3em; } nav li { margin: .35em 0; }
nav a { color: #111; text-decoration: none; }
nav a::after { content: leader('.') target-counter(attr(href), page); font-family: sans-serif; color: #555; }
section { margin-bottom: 1.4em; }
h2 { font-size: 15pt; margin: 1.3em 0 .1em; bookmark-level: 1; bookmark-label: content(); break-after: avoid; }
.toc-title { bookmark-level: none; }
h3 { font-size: 12pt; margin: 1em 0 .2em; break-after: avoid; }
.ts { margin: 0 0 .6em; font: 9pt sans-serif; } .ts a { color: #b00; text-decoration: none; }
p { margin: 0 0 .7em; orphans: 3; widows: 3; }
code { font: 9.5pt Menlo, monospace; background: #f1f1f1; padding: 0 .2em; }
figure { margin: .9em 0; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; border: 1px solid #ddd; }
figcaption { font: italic 9.5pt sans-serif; color: #555; margin-top: .3em; }
"""

# ---------------------------------------------------------------- helpers


def die(msg: str, code: int = 1):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(code)


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def dyld_fallback_path(current: str | None, brew_lib: str) -> str:
    """DYLD_FALLBACK_LIBRARY_PATH with brew_lib added. Setting it replaces dyld's defaults, so keep those."""
    parts = current.split(":") if current else [brew_lib, "/usr/local/lib", "/usr/lib"]
    return ":".join(parts if brew_lib in parts else [*parts, brew_lib])


def expose_homebrew_libs():
    """uv's Python does not search /opt/homebrew/lib, so WeasyPrint cannot find pango without this."""
    brew_lib = "/opt/homebrew/lib"
    if sys.platform == "darwin" and Path(brew_lib).is_dir():
        os.environ["DYLD_FALLBACK_LIBRARY_PATH"] = dyld_fallback_path(
            os.environ.get("DYLD_FALLBACK_LIBRARY_PATH"), brew_lib)


def check_deps(need_pdf: bool = True):
    for tool in ("yt-dlp", "ffmpeg", "ffprobe"):
        if not shutil.which(tool):
            die(f"{tool} not found on PATH (brew install {'yt-dlp' if tool == 'yt-dlp' else 'ffmpeg'}).")
    if need_pdf:
        expose_homebrew_libs()
        try:
            import weasyprint  # noqa: F401
        except OSError as e:
            die("WeasyPrint could not load pango. If `brew list pango` fails, run `brew install pango`.\n"
                f"{str(e).splitlines()[0][:300]}", 4)


def load_state() -> dict:
    return json.loads(STATE_FILE.read_text()) if STATE_FILE.exists() else {}


def save_state(state: dict):
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(state, indent=2))


def video_id_from_url(url: str) -> str | None:
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/|live/)([\w-]{11})", url)
    return m.group(1) if m else None


def pick_caption_lang(info: dict) -> tuple[str, bool] | None:
    """Return (lang, is_auto). Manual English captions win over auto-captions."""
    manual = [k for k in (info.get("subtitles") or {}) if k == "en" or k.startswith("en-")]
    if manual:
        return sorted(manual, key=lambda k: (k != "en", k))[0], False
    auto = info.get("automatic_captions") or {}
    for k in ("en-orig", "en", "en-US", "en-GB"):
        if k in auto:
            return k, True
    return None


# ---------------------------------------------------------------- fetch


def probe_height(video: Path) -> int:
    r = run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=height",
             "-of", "csv=p=0", str(video)])
    try:
        return int(r.stdout.strip().splitlines()[0])
    except (ValueError, IndexError):
        return 0


def sample_gray(video: Path, step: float, width: int = 320, height: int = 180):
    """Decode the video into small grayscale samples, one every `step` seconds."""
    import numpy as np

    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video), "-an", "-vf",
                        f"fps=1/{step},scale={width}:{height},format=gray", "-f", "rawvideo", "-"],
                       capture_output=True)
    n = len(r.stdout) // (width * height)
    return np.frombuffer(r.stdout[: n * width * height], np.uint8).reshape(n, height, width)


def extract_frame(video: Path, t: float, out: Path) -> bool:
    r = run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", str(t), "-i", str(video),
             "-frames:v", "1", "-vf", "scale='min(1600,iw)':-2", "-q:v", "3", str(out)])
    return r.returncode == 0 and out.exists() and out.stat().st_size > 0


def make_contact_sheets(frames: list[dict], frames_dir: Path, sheets_dir: Path,
                        per_sheet: int = 12, cols: int = 3) -> list[dict]:
    from PIL import Image, ImageDraw, ImageFont

    sheets_dir.mkdir(parents=True, exist_ok=True)
    font = ImageFont.load_default(size=20)
    tw, th, bar = 560, 315, 30
    out = []
    for n in range(0, len(frames), per_sheet):
        batch = frames[n : n + per_sheet]
        rows = (len(batch) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * tw, rows * (th + bar)), "white")
        d = ImageDraw.Draw(sheet)
        for i, f in enumerate(batch):
            im = Image.open(frames_dir / f"{f['id']}.jpg").convert("RGB")
            im.thumbnail((tw, th))
            x, y = (i % cols) * tw, (i // cols) * (th + bar)
            sheet.paste(im, (x, y + bar))
            d.rectangle([x, y, x + tw - 1, y + bar - 1], fill=(30, 30, 30))
            d.text((x + 8, y + 3), f"{f['id']}  @ {fmt_time(f['t'])}", fill="white", font=font)
        path = sheets_dir / f"sheet_{n // per_sheet + 1:02d}.jpg"
        sheet.save(path, quality=80)
        out.append({"file": str(path), "frames": [f["id"] for f in batch]})
    return out


def cmd_fetch(args):
    check_deps(need_pdf=True)
    vid = video_id_from_url(args.url)
    state = load_state()
    if vid and vid in state and not args.force:
        print(f"ALREADY PROCESSED: {state[vid]['path']}\nUse --force to rebuild.")
        sys.exit(3)

    r = run(["yt-dlp", "-J", "--no-playlist", args.url])
    if r.returncode != 0:
        die("yt-dlp could not read this video (private, age-gated, members-only, or bad URL?):\n"
            + r.stderr.strip()[-600:], 2)
    info = json.loads(r.stdout)
    vid = info["id"]
    if vid in state and not args.force:
        print(f"ALREADY PROCESSED: {state[vid]['path']}\nUse --force to rebuild.")
        sys.exit(3)
    cap = pick_caption_lang(info)
    if not cap:
        die("No English captions (manual or auto) are available for this video. "
            "v1 does not transcribe audio.", 2)
    lang, is_auto = cap

    work = Path(args.workdir) if args.workdir else STATE_DIR / "work" / vid
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)

    r = run(["yt-dlp", "--no-playlist", "--skip-download", "--write-auto-subs" if is_auto else "--write-subs",
             "--sub-langs", lang, "--sub-format", "vtt", "-o", str(work / "cap"), args.url])
    vtts = list(work.glob("cap*.vtt"))
    if not vtts:
        die("Caption download failed:\n" + r.stderr.strip()[-600:], 2)
    cues = parse_vtt(vtts[0].read_text(encoding="utf-8", errors="replace"), rollup=is_auto)
    segs = group_segments(cues)
    if not segs:
        die("Captions were empty after parsing.", 2)

    duration = float(info.get("duration") or segs[-1]["t"] + 20)
    print(f"Downloading video (<=720p) for frame extraction ({fmt_time(duration)})...", flush=True)
    r = run(["yt-dlp", "--no-playlist", "-f", "bv*[height<=720]/b[height<=720]/bv*/b",
             "-o", str(work / "video.%(ext)s"), args.url])
    videos = [p for p in work.glob("video.*") if p.suffix not in (".part", ".vtt")]
    frames: list[dict] = []
    height = 0
    scene_count = 0
    cap_hit = False
    candidates_total = 0
    sheets: list[dict] = []
    if videos:
        video = videos[0]
        height = probe_height(video)
        print("Detecting slide changes...", flush=True)
        step = 2.0
        picks, scene_count = select_frame_samples(sample_gray(video, step), step, duration)
        frames_dir = work / "frames"
        frames_dir.mkdir()
        deduped: list[dict] = []
        from PIL import Image, ImageStat

        for t in (max(i * step, 0.5) for i in picks):
            tmp = frames_dir / f"tmp_{len(deduped):04d}.jpg"
            if not extract_frame(video, t, tmp):
                continue
            if ImageStat.Stat(Image.open(tmp).convert("L")).stddev[0] < 6:  # black / blank frame
                tmp.unlink()
                continue
            deduped.append({"t": t, "tmp": tmp})
        candidates_total = len(deduped)
        chosen = thin_evenly(deduped, args.max_frames)
        cap_hit = len(deduped) > args.max_frames
        for n, f in enumerate(chosen, 1):
            fid = f"f{n:03d}"
            f["tmp"].rename(frames_dir / f"{fid}.jpg")
            frames.append({"id": fid, "t": f["t"]})
        for p in frames_dir.glob("tmp_*.jpg"):
            p.unlink()
        sheets = make_contact_sheets(frames, frames_dir, work / "sheets")
        video.unlink()  # free disk; frames are all we need
    else:
        print("WARNING: video download failed; continuing with text only.", file=sys.stderr)

    meta = {
        "id": vid, "title": info.get("title", vid), "channel": info.get("channel") or info.get("uploader", ""),
        "url": f"https://www.youtube.com/watch?v={vid}", "duration": duration,
        "upload_date": info.get("upload_date"), "chapters": info.get("chapters") or [],
        "caption_lang": lang, "caption_source": "auto" if is_auto else "manual",
        "height": height, "scene_changes": scene_count, "candidates": candidates_total,
        "cap_hit": cap_hit, "max_frames": args.max_frames, "frames": frames, "sheets": sheets,
    }
    (work / "meta.json").write_text(json.dumps(meta, indent=2))
    (work / "transcript.json").write_text(json.dumps(segs))
    print(f"\nWORKDIR: {work}")
    print(f"Title: {meta['title']}  |  {meta['channel']}  |  {fmt_time(duration)}")
    print(f"Captions: {meta['caption_source']} ({lang}), {sum(word_count(s['text']) for s in segs)} words, "
          f"{len(meta['chapters'])} chapters")
    print(f"Frames: {candidates_total} distinct candidates -> {len(frames)} on {len(sheets)} contact sheets"
          f"{' (CAP HIT)' if cap_hit else ''}, source {height}p")
    for s in sheets:
        print(f"  {s['file']}: {', '.join(s['frames'])}")


# ---------------------------------------------------------------- chunks


def load_keep(work: Path) -> dict[str, str]:
    p = work / "keep.json"
    if not p.exists():
        return {}
    data = json.loads(p.read_text())
    out: dict[str, str] = {}
    for k in data.get("keep", []):
        if isinstance(k, str):
            out[k] = ""
        else:
            out[k["id"]] = k.get("caption", "")
    return out


def cmd_chunks(args):
    work = Path(args.workdir)
    meta = json.loads((work / "meta.json").read_text())
    segs = json.loads((work / "transcript.json").read_text())
    keep = load_keep(work)
    times = {f["id"]: f["t"] for f in meta["frames"]}
    unknown = [k for k in keep if k not in times]
    if unknown:
        die(f"keep.json references unknown frames: {unknown}")
    chunks = chunk_segments(segs, meta["chapters"], args.max_words)
    out_dir = work / "chunks"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir()
    pending = sorted(keep, key=lambda k: times[k])
    for n, chunk in enumerate(chunks, 1):
        end = chunks[n][0]["t"] if n < len(chunks) else float("inf")
        lines = []
        start = chunk[0]["t"]
        chs = [c for c in meta["chapters"] if start <= c["start_time"] < end]
        if chs:
            lines.append("# YouTube chapters in this chunk: "
                         + "; ".join(f"{fmt_time(c['start_time'])} {c['title']}" for c in chs))
        items = [(s["t"], f"[{fmt_time(s['t'])}] {s['text']}") for s in chunk]
        while pending and times[pending[0]] < end:
            fid = pending.pop(0)
            hint = f" ({keep[fid]})" if keep[fid] else ""
            items.append((times[fid] + 0.01, f"[FRAME {fid} @ {fmt_time(times[fid])}]{hint}"))
        lines += [t for _, t in sorted(items, key=lambda x: x[0])]
        (out_dir / f"{n:02d}.txt").write_text("\n\n".join(lines) + "\n")
    (work / "parts").mkdir(exist_ok=True)
    print(f"{len(chunks)} chunk(s) in {out_dir}; write one parts/NN.json per chunk "
          f"({len(keep)} kept frames marked inline).")


# ---------------------------------------------------------------- build


def validate_parts(work: Path, meta: dict, keep: dict[str, str]) -> list[dict]:
    files = sorted((work / "parts").glob("*.json"))
    if not files:
        die("No parts/*.json found; write the document sections first.")
    sections: list[dict] = []
    frame_ids = {f["id"] for f in meta["frames"]}
    for f in files:
        data = json.loads(f.read_text())
        for s in data["sections"]:
            if not s.get("title") or "start" not in s or not s.get("blocks"):
                die(f"{f.name}: every section needs title, start (seconds), blocks.")
            for b in s["blocks"]:
                if b["type"] not in ("p", "h3", "ul", "img"):
                    die(f"{f.name}: unknown block type {b['type']!r}")
                if b["type"] == "img" and b["id"] not in frame_ids:
                    die(f"{f.name}: unknown frame id {b['id']}")
            sections.append(s)
    return sections


def doc_words(sections: list[dict]) -> int:
    n = 0
    for s in sections:
        for b in s["blocks"]:
            if b["type"] in ("p", "h3"):
                n += word_count(b["text"])
            elif b["type"] == "ul":
                n += sum(word_count(x) for x in b["items"])
    return n


def cmd_build(args):
    check_deps(need_pdf=True)
    work = Path(args.workdir)
    meta = json.loads((work / "meta.json").read_text())
    segs = json.loads((work / "transcript.json").read_text())
    keep = load_keep(work)
    sections = validate_parts(work, meta, keep)

    placed = [b["id"] for s in sections for b in s["blocks"] if b["type"] == "img"]
    unplaced = [k for k in keep if k not in placed]
    frames = {f["id"]: work / "frames" / f"{f['id']}.jpg" for f in meta["frames"]}
    ftimes = {f["id"]: f["t"] for f in meta["frames"]}

    from weasyprint import HTML

    html_str = render_html(meta, sections, frames, keep)
    (work / "doc.html").write_text(html_str)
    pdf_path = work / "out.pdf"
    document = HTML(string=html_str, base_url=str(work)).render()
    document.write_pdf(str(pdf_path))
    pages = len(document.pages)

    verdict = compute_verdict(
        candidates=meta["candidates"], kept=len(placed), cap_hit=meta["cap_hit"], height=meta["height"],
        duration=meta["duration"], mention_times=find_visual_mentions(segs),
        kept_times=[ftimes[i] for i in placed],
    )
    src_words = sum(word_count(s["text"]) for s in segs)
    cov = doc_words(sections) / max(src_words, 1)
    warnings = []
    if cov < 0.6:
        warnings.append(f"Document text is only {cov:.0%} of the transcript length; "
                        "content may have been summarized or dropped.")
    if unplaced:
        warnings.append(f"Kept frames never placed in the document: {', '.join(unplaced)}")

    fname = f"{safe_filename(meta.get('channel', ''))} - {safe_filename(meta['title'])}.pdf" \
        if meta.get("channel") else f"{safe_filename(meta['title'])}.pdf"
    delivered = None
    if not args.dry_run:
        outdir = Path(args.outdir) if args.outdir else DEFAULT_OUTDIR
        outdir.mkdir(parents=True, exist_ok=True)
        delivered = outdir / fname
        shutil.copy2(pdf_path, delivered)
        state = load_state()
        state[meta["id"]] = {"path": str(delivered), "title": meta["title"]}
        save_state(state)

    size_mb = pdf_path.stat().st_size / 1e6
    report = {"pdf": str(delivered or pdf_path), "dry_run": args.dry_run, "pages": pages,
              "size_mb": round(size_mb, 1), "sections": len(sections), "text_coverage": round(cov, 2),
              "warnings": warnings, **verdict}
    (work / "report.json").write_text(json.dumps(report, indent=2))
    print(f"{'DRY RUN (not delivered): ' if args.dry_run else 'Delivered: '}{report['pdf']}")
    print(f"{pages} pages, {size_mb:.1f} MB, {len(sections)} sections, {len(placed)} images, "
          f"text coverage {cov:.0%}")
    print(f"IMAGE QUALITY: {verdict['verdict'].upper()}")
    for reason in verdict["reasons"] + warnings:
        print(f"  - {reason}")


# ---------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("url")
    f.add_argument("--workdir")
    f.add_argument("--max-frames", type=int, default=80)
    f.add_argument("--force", action="store_true")
    f.set_defaults(fn=cmd_fetch)
    c = sub.add_parser("chunks")
    c.add_argument("workdir")
    c.add_argument("--max-words", type=int, default=5000)
    c.set_defaults(fn=cmd_chunks)
    b = sub.add_parser("build")
    b.add_argument("workdir")
    b.add_argument("--dry-run", action="store_true")
    b.add_argument("--outdir")
    b.set_defaults(fn=cmd_build)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
