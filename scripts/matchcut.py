#!/usr/bin/env python3
"""Rank native in-points using eye, shoulder and hand motion on a common output plane."""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

from mixclock import count, need, rate


def read(path):
    """One row per reliable observation. Blank optional values represent unknowns."""
    out = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        r = csv.DictReader(src)
        need(set(("frame","x","y","h")) <= set(r.fieldnames or []), "need frame,x,y,h columns")
        for line in r:
            n = count(int(line["frame"]), "frame")
            need(n not in out, "duplicate native frame in observations")
            obs = {k:float(line[k]) for k in
                   ("x","y","h","hand_x","hand_y","roll","focus","clipped","mad")
                   if line.get(k) and line[k].strip()}
            need(all(math.isfinite(x) for x in obs.values()), "mark missing data with blank cells")
            need(all(0 <= obs[k] <= 1 for k in ("x","y")) and 0 < obs["h"] <= 1,
                 "eye coordinates and face height must be normalized")
            need(("hand_x" in obs)==("hand_y" in obs), "supply both hand coordinates or neither")
            out[n] = obs
    need(out, "no observations")
    return out


def measure(frame, eye, height, previous=None):
    """Optional comparable focus/exposure features, BGR uint8, coordinates in output pixels."""
    import cv2 as cv
    import numpy as np
    x,y = map(round, eye)
    radius = round(height*.4)
    h,w = frame.shape[:2]
    need(radius >= 6 and radius <= x <= w-radius and radius <= y <= h-radius,
         "check the measured face region")
    roi = frame[y-radius:y+radius,x-radius:x+radius]
    patch = cv.cvtColor(cv.resize(roi,(80,80),interpolation=cv.INTER_AREA),cv.COLOR_BGR2GRAY)
    out = dict(x=x/w, y=y/h, h=height/h,
               focus=float(cv.Laplacian(patch,cv.CV_32F).var()/(1.+patch.std()**1.4)),
               clipped=float((patch >= 249).mean()))
    if previous is not None:
        need(frame.shape==previous.shape,"compare the same crop geometry")
        out["mad"] = float(cv.absdiff(frame,previous).mean())
    return out


def describe(data):
    def pct(a, p):
        v=sorted(a)
        x=p*(len(v)-1)
        return round(v[int(x)] + (x%1)*(v[math.ceil(x)]-v[int(x)]),5)
    summary={"observations":len(data)}
    for key in ("h","focus","clipped","mad"):
        series=[d[key] for d in data.values() if key in d]
        if series:
            summary[key+"_p05_p50_p95"]=[pct(series,x) for x in (.05,.50,.95)]
    for field,low in (("focus",True),("clipped",False),("mad",True)):
        pairs=sorted(((s[field],n) for n,s in data.items() if field in s),reverse=not low)
        if pairs:
            summary["inspect_"+field]=[n for _,n in pairs[:5]]
    return summary


def point(row, hand, aspect):
    if hand:
        return ((row["hand_x"]-row["x"])*aspect, row["hand_y"]-row["y"])
    return (row["x"]*aspect,row["y"])


def motion(data,n,fps,side,hand,aspect):
    # The wrist is measured relative to the eyes, so camera drift alone does not win a match.
    span=max(2,round(.092*fps))
    samples=[]
    for i in range(span+1):
        ix=n+side*i
        if ix not in data or (hand and "hand_x" not in data[ix]):
            break
        samples.append((side*i/fps,*point(data[ix],hand,aspect)))
    if len(samples)<3:
        return None
    t,x,y=zip(*samples)
    mean=statistics.mean(t)
    dt=[s-mean for s in t]
    denom=sum(d*d for d in dt)
    return tuple(sum(d*v for d,v in zip(dt,col))/denom for col in (x,y))


def step(data,start,hand,aspect):
    a,b=data.get(start),data.get(start+1)
    if not a or not b or (hand and ("hand_x" not in a or "hand_x" not in b)):
        return None
    return tuple(v-u for u,v in zip(point(a,hand,aspect),point(b,hand,aspect)))


def along(delta,reference):
    """Signed fraction of a full expected step. Never infer a direction at a true hold."""
    if delta is None or reference is None:
        return None
    norm=sum(x*x for x in reference)
    if norm < .0025**2:
        return None
    return sum(x*y for x,y in zip(delta,reference))/norm


def rank(old,new,last,first,radius=5,fps_a=30,fps_b=30,aspect=9/16):
    """Use native indices. Smaller scores are preferable. Keep occlusion checks manual."""
    need(last in old and aspect>0 and math.isfinite(aspect),"check old last frame or aspect")
    count(radius,"radius")
    fps_a,fps_b = map(lambda v:float(rate(v)), (fps_a,fps_b))
    a=old[last]
    use_hand="hand_x" in a
    va=motion(old,last,fps_a,-1,use_hand,aspect)
    tail=step(old,last-1,use_hand,aspect)
    results=[]
    for n in sorted(k for k in new if abs(k-first)<=radius):
        b=new[n]
        missing=use_hand and "hand_x" not in b
        dist=math.dist(point(a,False,aspect),point(b,False,aspect))
        scale=math.log(b["h"]/a["h"])
        loss=dist+.22*abs(scale)
        flags=[]
        if "roll" in a and "roll" in b:
            loss+=.10*abs(math.radians((b["roll"]-a["roll"]+180)%360-180))
        if missing:
            flags.append("hand missing")
            loss+=.8
        elif use_hand:
            loss+=.22*math.dist(point(a,True,aspect),point(b,True,aspect))
        else:
            flags.append("eye motion only")
        vb=motion(new,n,fps_b,1,use_hand,aspect)
        cosine=None
        if va is None or vb is None:
            loss+=.30
            flags.append("short observation window")
        else:
            speed_a,speed_b=map(lambda v:math.hypot(*v),(va,vb))
            if min(speed_a,speed_b)>.06:
                cosine=max(-1.,min(1.,sum(x*y for x,y in zip(va,vb))/(speed_a*speed_b)))
                loss+=.17*(1-cosine)
                if cosine<0:
                    flags.append("opposed motion")
            else:
                flags.append("inspect pause or reversal")
            loss+=min(.18,.04*abs(speed_a-speed_b))
        cross=leading=None
        if not missing and va is not None:
            # The old exposure starts 1/fps_a before the cut. The following gap uses fps_b.
            # Prevent an identical pose from duplicating the same phase in a moving sequence.
            ref=tuple(v/fps_a for v in va)
            dx=tuple(y-x for x,y in zip(point(a,use_hand,aspect),point(b,use_hand,aspect)))
            inc=step(new,n,use_hand,aspect)
            first_ref=tuple(v/fps_b for v in va)
            cross,leading=along(dx,ref),along(inc,first_ref)
            reliable=along(tail,ref)
            if reliable is not None and .25<=reliable<=3. and math.hypot(*va)>.06:
                loss+=.93*math.dist(dx,ref)
                for label,frac in (("across cut",cross),("new first step",leading)):
                    if frac is None:
                        flags.append("unresolved "+label)
                    elif frac<.25:
                        flags.append(("reversal " if frac<-.25 else "possible hold ")+label)
                        loss+=.19 if frac<-.25 else .08
                    elif frac>2.6:
                        flags.append("large jump "+label)
                        loss+=.08
                if inc is not None:
                    loss+=.31*math.dist(inc,first_ref)
            else:
                if use_hand:
                    loss+=.61*math.hypot(*dx)
                if reliable is not None and not .25<=reliable<=3.:
                    flags.append("inspect outgoing reversal or stop")
        results.append(dict(first=n,offset_native=n-first,offset_ms=round((n-first)*1000/fps_b,2),
                            score=round(loss,6),dx=round(b["x"]-a["x"],5),dy=round(b["y"]-a["y"],5),
                            height_ratio=round(b["h"]/a["h"],4),
                            bridge_ratio=None if cross is None else round(cross,3),
                            entry_ratio=None if leading is None else round(leading,3),
                            direction_cos=None if cosine is None else round(cosine,3),review=flags))
    need(results, "no candidates near new first frame")
    return sorted(results,key=lambda d:(d["score"],abs(d["offset_native"])))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("old",type=Path)
    p.add_argument("new",nargs="?",type=Path)
    p.add_argument("--last",type=int)
    p.add_argument("--first",type=int)
    p.add_argument("--radius",type=int,default=5)
    p.add_argument("--fps-a",default="30")
    p.add_argument("--fps-b",default="30")
    p.add_argument("--aspect",type=float,default=9/16)
    opt=p.parse_args()
    a=read(opt.old)
    result={"old":describe(a)}
    if opt.new:
        b=read(opt.new)
        result["new"]=describe(b)
        if opt.last is not None or opt.first is not None:
            need(opt.last is not None and opt.first is not None,"specify both --last and --first")
            result["candidates"]=rank(a,b,opt.last,opt.first,opt.radius,opt.fps_a,opt.fps_b,opt.aspect)
    else:
        need(opt.first is None and opt.last is None,"matching needs a second CSV")
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=="__main__":
    try:
        main()
    except (ValueError,KeyError,TypeError,OSError,ZeroDivisionError) as exc:
        sys.exit(f"matchcut: {exc}")
