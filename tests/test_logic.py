import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "skills/yt-to-pdf/scripts"))
import yt_to_pdf as y  # noqa: E402

ROLLUP = """WEBVTT
Kind: captions

00:00:01.000 --> 00:00:03.000
hello and welcome<00:00:01.500><c> to the</c><00:00:02.000><c> course</c>

00:00:03.000 --> 00:00:03.010
hello and welcome to the course

00:00:03.010 --> 00:00:05.000
hello and welcome to the course
today we cover &amp; basics

00:00:05.000 --> 00:00:05.010
today we cover &amp; basics

00:00:05.010 --> 00:00:07.000
today we cover &amp; basics
starting with variables
"""


def test_parse_vtt_rollup_dedupes_scrolling_lines():
    cues = y.parse_vtt(ROLLUP, rollup=True)
    assert [c["text"] for c in cues] == [
        "hello and welcome to the course", "today we cover & basics", "starting with variables"]
    assert cues[1]["t"] == 3.01


def test_parse_vtt_manual_keeps_repeats():
    vtt = "WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nNo.\n\n00:00:02.000 --> 00:00:03.000\nNo.\n"
    assert len(y.parse_vtt(vtt, rollup=False)) == 2


def test_parse_vtt_short_timestamps():
    vtt = "WEBVTT\n\n01:05.500 --> 01:07.000\nhi\n"
    assert y.parse_vtt(vtt)[0]["t"] == 65.5


def test_group_segments_merges_within_span():
    cues = [{"t": 0, "text": "a"}, {"t": 5, "text": "b"}, {"t": 25, "text": "c"}]
    segs = y.group_segments(cues, span=20)
    assert segs == [{"t": 0, "text": "a b"}, {"t": 25, "text": "c"}]


def test_fmt_time():
    assert y.fmt_time(65) == "1:05"
    assert y.fmt_time(3725) == "1:02:05"


def test_chunk_segments_by_words_and_chapters():
    segs = [{"t": i * 10, "text": "w " * 100} for i in range(10)]  # 100 words each
    assert len(y.chunk_segments(segs, [], max_words=300)) == 4
    # chapter at t=50 with 60% of 500 words reached after 3 segs -> cut at chapter once >=300 words
    chunks = y.chunk_segments(segs, [{"start_time": 50}], max_words=500)
    assert [len(c) for c in chunks] == [5, 5]


def test_plan_candidate_times_adds_backstop_only_where_needed():
    times = y.plan_candidate_times([10, 12], duration=200, interval=60)
    assert 11.0 in times and 13.0 in times
    assert any(100 <= t <= 160 for t in times)  # backstop fills the long gap
    assert not any(abs(t - 30) < 1 for t in times)  # no backstop near existing scene frames


def test_thin_evenly():
    assert y.thin_evenly(list(range(10)), 20) == list(range(10))
    out = y.thin_evenly(list(range(100)), 5)
    assert out[0] == 0 and out[-1] == 99 and len(out) == 5


def test_visual_mentions():
    segs = [{"t": 1, "text": "As you can see here the graph rises"}, {"t": 9, "text": "so we moved on"}]
    assert y.find_visual_mentions(segs) == [1]


def _v(**kw):
    base = dict(candidates=30, kept=20, cap_hit=False, height=720, duration=1800,
                mention_times=[], kept_times=[], )
    base.update(kw)
    return y.compute_verdict(**base)


def test_verdict_good():
    assert _v()["verdict"] == "good"


def test_verdict_talking_head_is_good_not_poor():
    r = _v(candidates=3, kept=0)
    assert r["verdict"] == "good" and r["stats"]["talking_head"]


def test_verdict_cap_hit_is_partial():
    assert _v(cap_hit=True)["verdict"] == "partial"


def test_verdict_low_res():
    assert _v(height=360)["verdict"] == "partial"
    assert _v(height=240)["verdict"] == "poor"


def test_verdict_missed_visual_references():
    m = [100, 400, 700, 1000]
    assert _v(mention_times=m, kept_times=[])["verdict"] == "poor"
    assert _v(mention_times=m, kept_times=[105, 410, 705])["verdict"] == "good"
    assert _v(mention_times=m, kept_times=[105, 410])["verdict"] == "partial"


def test_visual_video_with_no_kept_frames_is_poor():
    assert _v(kept=0)["verdict"] == "poor"


def test_safe_filename():
    assert y.safe_filename('A/B: "C"?') == "AB C"


def test_md_inline_escapes_html():
    assert y.md_inline("a <b> `x<y` **z**") == "a &lt;b&gt; <code>x&lt;y</code> <strong>z</strong>"


def test_pick_caption_lang():
    assert y.pick_caption_lang({"subtitles": {"en-GB": []}, "automatic_captions": {"en": []}}) == ("en-GB", False)
    assert y.pick_caption_lang({"automatic_captions": {"en": [], "en-orig": []}}) == ("en-orig", True)
    assert y.pick_caption_lang({"automatic_captions": {"fr": []}}) is None


def test_dyld_fallback_path_adds_homebrew_and_keeps_system_defaults():
    assert y.dyld_fallback_path(None, "/opt/homebrew/lib") == "/opt/homebrew/lib:/usr/local/lib:/usr/lib"


def test_dyld_fallback_path_preserves_existing_value():
    assert y.dyld_fallback_path("/custom", "/opt/homebrew/lib") == "/custom:/opt/homebrew/lib"
    assert y.dyld_fallback_path("/opt/homebrew/lib", "/opt/homebrew/lib") == "/opt/homebrew/lib"


def _talk(slides, hold=10):
    """Grayscale samples of white slides with thin dark content and a constantly moving speaker inset."""
    import numpy as np
    rng = np.random.default_rng(0)
    frames = []
    for s in slides:
        for _ in range(hold):
            f = np.full((90, 160), 250, np.uint8)
            f[10 + 12 * s: 14 + 12 * s, 40:120] = 20  # ~2% of the frame differs between slides
            f[60:90, 0:30] = rng.integers(0, 255, (30, 30), dtype=np.uint8)
            frames.append(f)
    return np.stack(frames)


def test_select_frame_samples_finds_every_low_contrast_slide_despite_motion():
    idx, cuts = y.select_frame_samples(_talk([0, 1, 2, 3]), step=2.0, duration=80)
    assert [i // 10 for i in idx] == [0, 1, 2, 3]
    assert cuts == 3


def test_select_frame_samples_collapses_a_static_video():
    idx, _ = y.select_frame_samples(_talk([0], hold=300), step=2.0, duration=600)
    assert len(idx) == 1


def test_select_frame_samples_keeps_a_distinct_slide_that_never_settles():
    import numpy as np
    shimmer = np.full((4, 90, 160), 250, np.uint8)
    shimmer[:, 20:60, 20:100] = 40  # a very different slide...
    for i in range(4):
        shimmer[i, 70:76, 100:140] = 40 if i % 2 else 250  # ...that changes ~1.7% on every sample
    frames = np.concatenate([_talk([0], hold=20), shimmer, _talk([3], hold=20)])
    idx, _ = y.select_frame_samples(frames, step=2.0, duration=88)
    assert any(20 <= i < 24 for i in idx)
    assert len(idx) == 3
