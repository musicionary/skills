---
name: yt-to-pdf
description: Turn a YouTube video (explainers, courses, tutorials) into a tablet-friendly PDF with sections, a table of contents and the important slides/diagrams embedded, delivered to iCloud Drive. Use when the user gives a YouTube URL and wants to read it instead of watch it, or runs /yt-to-pdf.
---

# yt-to-pdf

Usage: `/yt-to-pdf <url> [--dry-run] [--force] [--max-frames N]`

The script `scripts/yt_to_pdf.py` (run with `uv run`, deps are inline) does all heavy work on disk. You only
exercise judgment at two points: choosing frames, and structuring text. Never paste the full transcript or
all frames into context at once; use the chunk files and contact sheets.

`SCRIPT=<this skill dir>/scripts/yt_to_pdf.py`

## Steps

1. **Fetch.** `uv run $SCRIPT fetch "<url>" [--max-frames N] [--force]`
   - Exit 3 = already processed (tell the user the existing path; rerun with `--force` only if they ask).
   - Exit 2 = no English captions / video unreadable. Report the message; do not improvise a workaround.
   - Exit 4 = pango could not be loaded: relay the error. Suggest `brew install pango` only if `brew list pango` fails.
   - Note the printed `WORKDIR` and the contact sheet list.

2. **Pick frames.** View each `sheets/sheet_NN.jpg` with the Read tool (each tile is labelled `fNNN @ time`).
   Keep frames that carry information the transcript cannot: slides with content, diagrams, charts, code,
   terminal output, UI screenshots. Drop talking heads, title cards, transitions, near-duplicates, and
   half-animated builds (prefer the completed version). If a kept frame's meaning is not obvious from
   the narration, give it a short caption. Write `WORKDIR/keep.json`:
   `{"keep": [{"id": "f003", "caption": "optional"}, "f007"]}`
   Keeping zero frames is correct for a talking-head video. If you need full-resolution detail for a
   doubtful frame, Read `WORKDIR/frames/fNNN.jpg`.

3. **Chunk.** `uv run $SCRIPT chunks WORKDIR`. This writes `chunks/NN.txt`: timestamped transcript with
   `[FRAME fNNN @ time]` markers where your kept frames belong.

4. **Write the document**, one chunk at a time, saving `WORKDIR/parts/NN.json` for each (process chunks
   sequentially; keep heading style consistent with earlier parts):
   ```json
   {"sections": [{"title": "...", "start": 123, "blocks": [
       {"type": "p", "text": "..."},
       {"type": "h3", "text": "..."},
       {"type": "ul", "items": ["...", "..."]},
       {"type": "img", "id": "f003", "caption": "optional"}]}]}
   ```
   Rules:
   - **Faithful, not a summary.** Keep the speaker's content and order. Remove filler ("um", "you know"),
     repeated false starts and caption artifacts; fix punctuation, casing, obvious mis-transcriptions
     (technical terms!); split into readable paragraphs. Roughly 70-90% of the original word count is normal.
   - Sections: use the video's chapters when `# YouTube chapters` lines are present; otherwise infer
     headings from topic shifts (typically one every 2-6 minutes). `start` is in seconds.
   - Place each `[FRAME]` as an `img` block at that spot (right after the sentence it illustrates).
     Do not invent frames. Code in frames stays an image; do not retype it.
   - Inline formatting allowed: `` `code` `` and `**bold**`. No HTML.

5. **Build.** `uv run $SCRIPT build WORKDIR [--dry-run]`. Delivers to
   `~/Library/Mobile Documents/com~apple~CloudDocs/Reading/Videos/<channel> - <title>.pdf` (iCloud syncs to
   the user's other devices). With `--dry-run` it only writes `WORKDIR/out.pdf`.
   If validation fails, fix the named part file and rebuild.

6. **Report** to the user: output path, pages, section count, and the **IMAGE QUALITY** verdict
   (good/partial/poor) with the printed reasons and warnings verbatim in spirit. If partial/poor because the
   cap was hit or references lack images, say what re-run would help (e.g. `--max-frames 150 --force`).
   If text coverage warned, re-check your parts for over-summarizing.

## Limits (v1)

Single English video; no playlists, no audio transcription, no members-only/age-gated videos.
