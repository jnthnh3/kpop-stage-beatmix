#!/usr/bin/env python3
"""Build and audit a constant-cadence EDL. Only Python's standard library is needed."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
import sys


def need(ok, what):
    if not ok:
        raise ValueError(what)


def count(n, label, minimum=0):
    need(type(n) is int and n >= minimum, f"{label} must be an integer >= {minimum}")
    return n


def rate(v):
    f = Fraction(str(v))
    need(0 < f <= 1000, "invalid frame rate")
    return f


def boundary(frame, fps, sr=48000):
    """Round absolute positions once, never accumulate rounded durations."""
    return round(Fraction(frame * sr, 1) / fps)


def cuts(plan):
    return [c["at"] for c in plan["clips"][1:]]


def handles(c):
    """Effect duration in master ticks. Only live plates consume outgoing source handles."""
    d = c.get("transition", {})
    need(isinstance(d, dict), "transition must be an object")
    need(set(d) <= {"pre", "post", "backing"}, "unknown transition setting")
    pre = count(d.get("pre", 0), "transition.pre")
    post = count(d.get("post", 0), "transition.post")
    backing = d.get("backing", "live")
    need(backing in ("live", "hold", "clean"), "expected live, hold or clean backdrop")
    return pre, post, backing


def affected(plan, index):
    """Minimal [begin, end) for a changed shot, including both sides' visual dependencies."""
    clips = plan["clips"]
    need(0 <= index < len(clips), "shot numbers start at 0")
    left = clips[index]
    begin = left["at"] - handles(left)[0]
    end = plan["frames"]
    if index+1 < len(clips):
        right = clips[index+1]
        end = right["at"] + handles(right)[1]
    return [begin, end]


def music_end(plan):
    return plan.get("ending", {}).get("music_end", plan["frames"])


def inspect(plan):
    fps = rate(plan["fps"])
    mobile = rate(plan.get("share_fps", plan["fps"]))
    n = count(plan["frames"], "frames", 1)
    sr = count(plan.get("sample_rate", 48000), "sample_rate", 1)
    step = fps / mobile
    need(step.denominator == 1 and n % int(step) == 0,
         "share version must have an integer stride and the same duration")
    clips = plan["clips"]
    need(clips and clips[0]["at"] == 0, "missing start at frame 0")
    issues = []
    spans = []
    previous_end = 0
    for i, c in enumerate(clips):
        a = count(c["at"], "clip.at")
        b = count(clips[i+1]["at"], "clip.at") if i+1 < len(clips) else n
        need(a < b <= n, f"shot {i}: cuts must increase and stay in range")
        need(isinstance(c["source"], str) and c["source"].strip(), "missing source")
        first = count(c["first"], "clip.first")
        stride = fps / rate(c["fps"])
        need(stride.denominator == 1,
             f"shot {i}: incompatible rate, use source PTS or a compatible master grid")
        need((b-a) % int(stride) == 0, f"shot {i}: partial native exposure at cut")
        need(a % int(step) == 0, f"shot {i}: cut falls between share frames")
        need(Fraction(str(c.get("speed", 1))) == 1, f"shot {i}: retimed picture")
        if i and not c.get("gesture"):
            issues.append(f"shot {i}: label the incoming motion")
        if (b-a) / fps < Fraction(2,3) and not c.get("match") and 0 < i < len(clips)-1:
            issues.append(f"shot {i}: rapid cut, inspect both poses or hold the shot")
        skipped = c.get("duplicates", [])
        need(isinstance(skipped, list) and all(type(k) is int for k in skipped)
             and sorted(set(skipped)) == skipped, f"shot {i}: bad duplicate list")
        end = first + (b-a)//int(stride) + len(skipped)
        need(all(first < k < end-1 for k in skipped), f"shot {i}: duplicate outside used span")
        if skipped:
            need(c.get("duplicate_evidence"), f"shot {i}: record verified duplicate evidence")
        pre, post, backing = handles(c)
        need(i or not (pre or post), "the first shot has no incoming transition")
        need(a-pre >= previous_end and a+post <= b, f"shot {i}: overlapping transitions or missing coverage")
        previous_end = a+post
        outgoing = 0
        if i+1 < len(clips):
            _, tail, kind = handles(clips[i+1])
            outgoing = tail if kind == "live" else 0
        hold = int(stride)
        # Full-frame light accents use only the visible camera, even in the lead-in.
        borrow = plan.get("mode") not in ("cut","light")
        lo = first-(pre+hold-1)//hold if borrow else first
        hi = end+(outgoing+hold-1)//hold if borrow else end
        need(lo >= 0, f"shot {i}: not enough native frames before cut")
        if "source_frames" in c:
            need(hi <= count(c["source_frames"], "source_frames", 1),
                 f"shot {i}: source overrun including transition handles")
        if borrow and (pre or outgoing):
            if "source_frames" not in c:
                issues.append(f"shot {i}: check source end before using borrowed frames")
        spans.append([lo, hi])
    cues = plan.get("cues", [])
    marks = [count(row[0], "cue") for row in cues]
    need(marks == sorted(set(marks)) and all(f < n for f in marks), "invalid cue sequence")
    if cues:
        need(all(len(z)==2 and isinstance(z[1],str) and z[1].strip() for z in cues),
             "cues must be [frame, gesture or effect]")
        for f in sorted(set(cuts(plan))-set(marks)):
            issues.append(f"cut {f}: off the cue grid, review intent")
        for f in marks:
            if f % int(step):
                issues.append(f"cue {f}: falls between share frames")
    if "ending" in plan:
        spec = plan["ending"]
        need(isinstance(spec, dict) and "last_hit" in spec, "ending needs a last_hit frame")
        hit = count(spec["last_hit"], "ending.last_hit")
        need(hit < n and hit % int(step) == 0, "invalid or unshareable final hit")
        need(hit in marks or hit in cuts(plan), "include last_hit in cues or cuts")
        need(hit < count(music_end(plan), "ending.music_end") <= n,
             "music_end must follow the last hit and fit inside the timeline")
        if "fade_start" in spec:
            fade = count(spec["fade_start"], "ending.fade_start")
            need(hit <= fade < n, "fade must begin at or after the last hit")
        if max(cuts(plan), default=0)>hit:
            issues.append("review cuts after the last accent for visual continuity")
    bounds = plan.get("speed_limits", [0.95, 1.05])
    low, high = [Fraction(str(v)) for v in bounds]
    need(0 < low <= high, "invalid audio speed range")
    anchors = plan.get("music", [])
    speeds = []
    if anchors:
        need(list(anchors[0]) == [0, 0] and anchors[-1][1] == music_end(plan),
             "music anchors must cover the trimmed track, including the exclusive end")
        for p, f in anchors:
            count(p, "music sample")
            count(f, "music frame")
        for (p, f), (q, g) in zip(anchors, anchors[1:]):
            dt = boundary(g, fps, sr) - boundary(f, fps, sr)
            need(g > f and q > p and dt > 0, "nonincreasing music anchors")
            v = Fraction(q-p, dt)
            need(low <= v <= high, f"audio {f}..{g} would need {float(v):.6f}x")
            speeds.append(float(v))
    return dict(fps=str(fps), frames=n, duration=float(n/fps), exposures=sum(
        (e-c["at"]) // int(fps / rate(c["fps"])) for c, e in zip(clips,cuts(plan)+[n])),
        audio_samples=boundary(n, fps, sr), cuts=cuts(plan), cues=len(cues),
        music_speed=[min(speeds),max(speeds)] if speeds else None, review=issues,
        music_samples=boundary(music_end(plan),fps,sr), native_ranges=spans)


FIELDS = ("frame","source","native")


def rows(plan):
    fps = rate(plan["fps"])
    for c, end in zip(plan["clips"], cuts(plan)+[plan["frames"]]):
        hold = int(fps / rate(c["fps"]))
        native = c["first"]
        omit = set(c.get("duplicates", []))
        for f in range(c["at"], end, hold):
            while native in omit:
                native += 1
            for t in range(f, f+hold):
                yield (t, c["source"], native)
            native += 1


def audit(plan, file):
    """Compare an independently logged render trace against the planned source indices."""
    with Path(file).open(encoding="utf-8-sig", newline="") as fd:
        trace = csv.DictReader(fd)
        need(set(FIELDS)<=set(trace.fieldnames or []), "trace needs frame,source,native columns")
        previous = None
        last_camera = None
        boundaries = set(cuts(plan))
        for expected in rows(plan):
            row = next(trace, None)
            need(row is not None, f"trace ended before {expected[0]}")
            got = (int(row["frame"]), row["source"], int(row["native"]))
            need(got == expected, f"cadence conflict: expected {expected}, got {got}")
            if "camera" in row:
                key = row["camera"]
                need(key and key.strip(), "empty camera trace")
                if got[1:] == previous and got[0] not in boundaries:
                    need(key == last_camera,
                         f"camera changed on repeated native exposure at master frame {got[0]}")
                last_camera=key
                previous=got[1:]
        need(next(trace,None) is None, "surplus frames in trace")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan",type=Path)
    ap.add_argument("--out", type=Path, help="create an expected mapping CSV")
    ap.add_argument("--actual", type=Path, help="compare a render log CSV (frame,source,native)")
    ap.add_argument("--changed", type=int, action="append", help="zero-based changed shot, repeat for several")
    args = ap.parse_args()
    plan = json.loads(args.plan.read_text(encoding="utf-8-sig"))
    result = inspect(plan)
    if args.changed:
        ranges = []
        for a,b in sorted(affected(plan, k) for k in args.changed):
            if ranges and ranges[-1][1] >= a:
                ranges[-1][1] = max(ranges[-1][1], b)
            else:
                ranges.append([a,b])
        result["rerender"] = ranges
    if args.actual:
        audit(plan, args.actual)
        result["trace_matches"] = True
    if args.out:
        with args.out.open("x", newline="", encoding="utf-8") as fd:
            writer = csv.writer(fd)
            writer.writerow(FIELDS)
            writer.writerows(rows(plan))
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError,KeyError,ValueError,TypeError,IndexError,ZeroDivisionError) as e:
        sys.exit(f"mixclock: {e}")
