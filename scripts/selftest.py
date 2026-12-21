#!/usr/bin/env python3
"""Synthetic regression checks. --media additionally encodes two tiny local MP4s in a scratch directory."""
import argparse
import copy
import csv
import json
from pathlib import Path
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import cv2 as cv

import mixclock as clock
from accents import card, accent, trace_point, trail
from matchcut import rank
from stagefx import camera, crop_matrix, isolate, lock_edge, project, reveal, relight, veil_curve
from verify_mix import terminal_fade
from musicfit import fit, write_wav


def plan():
    return dict(fps=60,share_fps=30,frames=240,sample_rate=48000,clips=[
        dict(at=0,source="a",first=10,fps=30,source_frames=55),
        dict(at=60,source="b",first=20,fps=60,source_frames=86,gesture="reach",
             transition=dict(pre=8,post=20,backing="live")),
        dict(at=120,source="c",first=10,fps=30,source_frames=76,gesture="turn",
             transition=dict(pre=10,post=18,backing="clean"))],
        cues=[[n,"hit"] for n in (30,60,90,120,150)],
        punches=[[30,.45],[60,.9],[90,.52],[120,1.],[150,.85]],
        ending=dict(last_hit=150,music_end=180,fade_start=199),
        music=[[0,0],[48480,60],[95520,120],[144000,180]])


def rejected(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("an invalid input passed")


def unit():
    p=plan()
    s=clock.inspect(p)
    assert s["exposures"]==150 and s["native_ranges"]==[[10,50],[12,80],[5,70]]
    assert clock.affected(p,1)==[52,138] and s["audio_samples"]==192000 and s["music_samples"]==144000
    rows=list(clock.rows(p))
    assert rows[58:62]==[(58,"a",39),(59,"a",39),(60,"b",20),(61,"b",21)]
    for k,v in (("first",5),("speed",.99),("at",61),("transition",dict(pre=12,post=55))):
        bad=copy.deepcopy(p)
        bad["clips"][1][k]=v
        rejected(lambda:clock.inspect(bad))
    bad=copy.deepcopy(p)
    bad["music"][1][0]=51000
    rejected(lambda:clock.inspect(bad))
    assert terminal_fade("black_start:3.88 black_end:3.983",p,4.,60)
    assert not terminal_fade("black_start:2.00 black_end:2.3",p,4.,60)
    assert not terminal_fade("black_start:3.88 black_end:3.983",{},4.,60)
    tone=np.linspace(0,.18,48000,dtype="f")[:,None]
    music=fit(tone,47760,48000)
    assert len(music)==47760 and np.array_equal(tone[:2200],music[:2200])
    assert np.array_equal(tone[-1100:],music[-1100:])
    a={j:dict(x=.5,y=.22,h=.2,hand_x=.42,hand_y=.6-j*.02) for j in range(4)}
    b={j:dict(x=.5,y=.22,h=.2,hand_x=.42,hand_y=.54+(j%6)*(.02 if j<6 else -.02))
       for j in range(10)}
    order=rank(a,b,3,1,radius=6)
    # Six would repeat the outgoing position. Seven advances one actual step upwards.
    assert order[0]["first"]==7 and order[0]["bridge_ratio"]==1
    assert "possible hold across cut" in next(x["review"] for x in order if x["first"]==6)
    assert "opposed motion" in next(x["review"] for x in order if x["first"]==0)
    eye=np.tile([110.,128.],(12,1))
    box=camera(eye,30,(0,0,240,420),(180,320))
    adjusted,res=lock_edge(box,eye,np.full(12,59.),(.5,.26,.19),(0,0,240,420),6)
    assert np.max(abs(res))<1e-6 and np.allclose(adjusted[-1],box[-1])
    eye[:6]=np.nan
    rejected(lambda:camera(eye,30,(0,0,240,420),(180,320)))
    T=crop_matrix((10,5,160,300),(80,150))
    assert np.allclose(project(T,(10.5,5.5)),(0,0))
    key=[(0,10,10),(1,20,30)]
    m=lambda t:np.array([[1,0,4*t],[0,1,0]],float)
    assert np.allclose(trace_point(key,.5,m),(17,20)) and trace_point(key,1.5) is None
    old=np.full((160,90,3),40,"uint8")
    new=np.full_like(old,(80,110,190))
    alpha=np.zeros(old.shape[:2],"f")
    alpha[23:118,23:66]=1
    alpha[:4,:4]=1
    clean=isolate(alpha,(41,62))
    assert clean[2,2]==0 and clean[62,41]==1
    dark=veil_curve([[80,36,32],[185,35,31],[80,37,32]],[20,24,25],30)
    assert np.allclose(dark[:,0],34.8,atol=.01)
    corrected=relight(new,clean,dark[1],lift=2)
    assert np.array_equal(corrected[0,0],new[0,0]) and corrected[63,45,0]<new[63,45,0]
    for shape in ("round","heart","sweep"):
        def blend(t):
            return reveal(old,new,clean,clean,t,(44,73),(44,42,12),clean=old,shape=shape)
        assert np.array_equal(blend(-.2),old) and np.array_equal(blend(.4),new)
        near=blend(-.024)
        assert np.array_equal(near[42,44],old[42,44]) and near[73,44,2]>old[73,44,2]
        hit=blend(0)
        assert np.array_equal(hit[42,44],new[42,44]) and np.array_equal(hit[5,5],old[5,5])
    quad=[[8,10],[80,13],[82,142],[7,147]]
    image,mask,t=card(old,new,quad,alpha=clean)
    assert np.allclose(project(t,(89,159)),quad[2]) and mask[75,47]>.99 and mask[0,0]==0
    assert not np.array_equal(trail(image,key,.51),image)
    for kind in ("wings","heart","echo","glass"):
        test=accent(old,clean,0,(44,73),kind=kind)
        assert np.array_equal(test[43,42],old[43,42]) and not np.array_equal(test,old)
        later=accent(old,clean,.07,(44,73),kind=kind)
        assert np.array_equal(later,accent(old,clean,.07,(44,73),kind=kind))
        assert not np.array_equal(test,later)
    print("OK  timing, handles, tempo, direction, framing, masks, effects, terminal fade",flush=True)


def media(d):
    p=plan()
    here=Path(__file__).resolve().parent
    def cli(name,*args):
        result=sp.run([sys.executable,str(here/(name+".py")),*map(str,args)],cwd=d,
                      capture_output=True,text=True,encoding="utf-8",errors="replace")
        if result.returncode:
            raise RuntimeError(name+": "+result.stderr[-900:]+result.stdout[:2400])
        return result.stdout
    (d/"plan.json").write_text(json.dumps(p))
    frames=d/"plates"
    frames.mkdir()
    y,x=np.indices((256,144))
    with (d/"trace.csv").open("w",newline="") as fd:
        writer=csv.writer(fd)
        writer.writerow([*clock.FIELDS,"camera"])
        for i in range(240):
            # Independent three-shot fixture. Reuse exposure, but allow a changing effect.
            if i<60:
                cam,idx="a",10+i//2
            elif i<120:
                cam,idx="b",20+i-60
            else:
                cam,idx="c",10+(i-120)//2
            shot=np.uint8(np.stack([(x+idx*5)%201+20,(y+idx*4)%184+26,(x+y+idx*3)%201+20],axis=2))
            cv.circle(shot,(72,int(110+62*np.sin(idx*.19))),21,(245,241,249),-1)
            if i>199:
                shot=np.uint8(shot*max(.02,(239-i)/40))
            path=frames/f"{i:06}.bgr"
            shot.tofile(path)
            writer.writerow([i,cam,idx,"crop-"+str(idx)])
    assert json.loads(cli("mixclock","plan.json","--actual","trace.csv","--changed",1))["rerender"]==[[52,138]]
    bad=d/"wrong.csv"
    bad.write_text((d/"trace.csv").read_text().replace("60,b,20","60,b,18"))
    rejected(lambda:clock.audit(p,bad))
    bad.write_text((d/"trace.csv").read_text().replace("1,a,10,crop-10","1,a,10,panned"))
    rejected(lambda:clock.audit(p,bad))
    rng=np.random.default_rng(401)
    t=np.arange(144000,dtype="f")/48000
    music=.12*np.sin(2*np.pi*231*t)+.021*rng.normal(size=len(t))
    write_wav(d/"source.wav",np.stack([music,.92*music],axis=1),48000)
    cli("musicfit","plan.json","source.wav","aligned.wav","--click","click.wav")
    stats=json.loads(cli("punch","plan.json","aligned.wav","master.wav","--ring","--echo-ms",250,
                         "--phone","audition.wav","--tone",220))
    assert stats["edit"]["after_db"]>stats["edit"]["before_db"]+1
    for share in (False,True):
        path="share.mp4" if share else "hd.mp4"
        role=["--share"] if share else []
        cli("deliver","encode","plan.json","plates","master.wav",path,*role,
            "--size","144x256","--cache","cache","--cap-mb",4)
        result=json.loads(cli("verify_mix",path,"--plan","plan.json","--mix","master.wav",
                              "--delivery","--size","144x256",*role))
        assert not result["review"] and result["frames"]==(120 if share else 240)
        assert all(abs(w["lag_ms"])<=1 for w in result["sound_windows"])
        assert not result["listen_again"],result
    cli("deliver","pack","hd.mp4","share.mp4","set.zip","--cap-mb",4)
    with zipfile.ZipFile(d/"set.zip") as z:
        assert z.namelist()==["video.mp4"] and z.read("video.mp4")== (d/"share.mp4").read_bytes()
    print("OK  independent trace, audio master, dual MP4 decode, shared AAC and ZIP",flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--media",type=Path,metavar="EXISTING_DISK_DIR",help="use a temporary subdirectory")
    opt=ap.parse_args()
    if not __debug__:
        sys.exit("do not disable assertions")
    unit()
    if opt.media:
        with TemporaryDirectory(prefix="stage-test-",dir=opt.media) as root:
            media(Path(root))
