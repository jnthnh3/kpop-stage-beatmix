#!/usr/bin/env python3
"""Anchor PCM music to an EDL with stereo waveform-similarity overlap-add."""
import argparse
import json
import math
from pathlib import Path
import sys
import wave
import numpy as np
from mixclock import inspect, boundary, rate, need


def fit(x, length, sr):
    """x is samples × channels float32. Preserve attacks at the endpoints."""
    if length == len(x):
        return x
    scale = lambda ms: round(sr * ms / 1000)
    half = scale(10)
    lead, trail = scale(60), scale(35)
    need(min(length, len(x)) >= lead + trail + scale(35),
         "adjusted audio span too short for protected attacks. Choose wider anchors")
    n = max(1, round((length-lead-trail)/scale(31)))
    out = np.linspace(lead, length-trail, n+1).round().astype(int)
    target = np.linspace(lead, len(x)-trail, n+1).round().astype(int)
    # Score a small offset grid using both stereo channels. Pin the first and last grain.
    stride = max(1, sr//12000)
    step = max(1, sr//8000)
    radius = scale(10)//step
    offsets = np.arange(-radius,radius+1)*step
    ids = offsets[:,None]+np.arange(-half,half,stride)[None,:]
    weight = np.sqrt(.25+.75*np.hanning(ids.shape[1])).astype("f")
    def features(at):
        ix = at + ids
        need(ix.min() >= 0 and ix.max() < len(x), "anchor guard exceeded")
        g = (x[ix]*weight[None,:,None]).reshape(len(offsets),-1)
        return g/np.sqrt((g*g).sum(axis=1,keepdims=True)+1e-8)
    penalty = (.16*((offsets[:,None]-offsets[None,:])/half)**2
               +.035*(offsets[None,:]/half)**2)
    cost = np.full(len(offsets), np.inf)
    cost[radius] = 0
    back = []
    for j in range(1,n+1):
        left = features(target[j-1]+out[j]-out[j-1])
        right = features(target[j])
        z = cost[:,None]+1-left@right.T+penalty
        link = z.argmin(axis=0)
        cost = z[link,np.arange(len(offsets))]
        back.append(link)
    path = [radius]
    for link in reversed(back):
        path.append(int(link[path[-1]]))
    centers = target+offsets[path[::-1]]
    fade = (.5-.5*np.cos(np.pi*(np.arange(half*2)+.5)/(2*half))).astype("f")[:,None]
    y = np.zeros((length,x.shape[1]),dtype="f")
    for j in range(n+1):
        lo = out[j]-half if j else 0
        hi = out[j+1]+half if j<n else length
        left = centers[j]+lo-out[j]
        need(left>=0 and left+hi-lo<=len(x),"invalid grain position")
        g = x[left:left+hi-lo].copy()
        if j:
            g[:2*half] *= fade
        if j<n:
            g[-2*half:] *= 1-fade
        y[lo:hi] += g
    need(np.array_equal(y[:lead-half],x[:lead-half]) and
         np.array_equal(y[-(trail-half):],x[-(trail-half):]),"protected edge changed")
    return y


def write_wav(file, signal, sr):
    data = np.clip(np.rint(signal*32768),-32768,32767).astype("<i2")
    with file.open("xb") as buf, wave.open(buf, "wb") as sink:
        sink.setparams((data.shape[1],2,sr,0,"NONE","not compressed"))
        sink.writeframes(data.tobytes())


def render(plan, source, output, ticks=None):
    summary = inspect(plan)
    anchors = plan.get("music")
    need(anchors,"a full music anchor map is required")
    fps = rate(plan["fps"])
    sr = plan.get("sample_rate",48000)
    need(16000<=sr<=192000,"use a normal PCM sample rate, preferably 48 kHz")
    need(output != ticks and not output.exists() and not (ticks and ticks.exists()),
         "choose new distinct audio output paths")
    with wave.open(str(source),"rb") as fd:
        ch = fd.getnchannels()
        need(ch in (1,2) and fd.getsampwidth()==2 and fd.getframerate()==sr,
             "need mono or stereo 16-bit PCM at plan sample rate")
        need(fd.getnframes()==anchors[-1][0],"trimmed WAV length differs from final music anchor")
        x = np.frombuffer(fd.readframes(fd.getnframes()),"<i2").reshape(-1,ch).astype("f")/32768
    need(len(x)==anchors[-1][0],"truncated WAV")
    # An optional shorter bed is resolved later with an authored tail by punch.py.
    y = np.empty((summary["music_samples"],ch),"f")
    for (p,f),(q,g) in zip(anchors, anchors[1:]):
        a,b = boundary(f,fps,sr),boundary(g,fps,sr)
        y[a:b] = fit(x[p:q], b-a, sr)
    write_wav(output,y,sr)
    if ticks:
        y = np.pad(y*.64, ((0,summary["audio_samples"]-len(y)),(0,0)))
        hits = {z[0] for z in plan.get("cues",[])}
        changes = set(summary["cuts"])
        for f in sorted(hits|changes):
            a = boundary(f,fps,sr)
            t = np.arange(min(len(y)-a,round(.033*sr)))/sr
            tone = np.sin(2*math.pi*(2020 if f in changes else 1280)*t)*np.exp(-t/.008)
            y[a:a+len(t)] += (.32*tone)[:,None]
        write_wav(ticks,y,sr)
    print("bed samples",summary["music_samples"],"timeline samples",summary["audio_samples"],
          "segment speeds",summary["music_speed"],"review",summary["review"])


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan",type=Path)
    ap.add_argument("source",type=Path)
    ap.add_argument("output",type=Path)
    ap.add_argument("--click",type=Path,help="extra QA copy with beeps, never the final mix")
    args=ap.parse_args()
    try:
        render(json.loads(args.plan.read_text(encoding="utf-8-sig")),args.source,args.output,args.click)
    except (KeyError,OSError,ValueError,TypeError,IndexError,wave.Error,ZeroDivisionError) as e:
        sys.exit(f"musicfit: {e}")
