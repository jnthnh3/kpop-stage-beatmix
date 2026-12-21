"""Render user-supplied, constant-rate SDR footage from an editable beat grid."""
import csv
import json
import math
import os
import subprocess as sp
import tempfile
from argparse import Namespace
from fractions import Fraction
from pathlib import Path

import cv2 as cv
import numpy as np

import accents
import deliver
import matchcut
import mixclock as clock
import musicfit
import punch
import stagefx
import verify_mix
from mixclock import boundary, need, rate
from verify_mix import tool, probe

# A timebase with two evenly spaced display ticks per share frame.
FAMILIES = [(rate(60), rate(30)), (rate(50), rate(25)), (rate(48), rate(24)),
            (rate("60000/1001"),rate("30000/1001")), (rate("48000/1001"),rate("24000/1001"))]
MODES = ("light","body","cut")


def local(root, name):
    need(isinstance(name,str) and name.strip(), "missing local file name")
    p=(root/name).resolve()
    need(p.is_file(), f"local file not found: {p}")
    return p


def relative(name, root):
    try:
        return Path(os.path.relpath(name,root)).as_posix()
    except ValueError:
        return Path(name).resolve().as_posix()  # e.g. different drive letters


def video_info(path):
    # Check actual display times before trusting an average in a phone recording.
    obj=probe(path,"-select_streams","v:0","-show_entries",
              "stream=width,height,avg_frame_rate,r_frame_rate,time_base,color_transfer,sample_aspect_ratio:packet=pts")
    need(obj.get("streams"), f"no video track in {path.name}")
    v=obj["streams"][0]
    need(v.get("color_transfer") not in ("smpte2084","arib-std-b67"),
         f"{path.name}: tone-map HDR to SDR before editing")
    need(v.get("sample_aspect_ratio") in (None,"1:1","N/A"), f"{path.name}: convert to square pixels first")
    packets=obj.get("packets",[])
    need(len(packets)>1 and all("pts" in p for p in packets),f"{path.name}: missing display timestamps")
    pts=sorted(int(p["pts"]) for p in packets)
    scale=Fraction(v["time_base"])
    rates=[r for pair in FAMILIES for r in pair]
    # Prefer a matching declared rate. Timestamp checks reject variable-rate footage.
    guesses=[Fraction(v[key]) for key in ("avg_frame_rate","r_frame_rate")
             if v.get(key) not in (None,"0/0","N/A")]
    actual=Fraction(len(pts)-1,1)/(max(1,pts[-1]-pts[0])*scale)
    r=next((g for g in guesses if g in rates), min(rates,key=lambda f:abs(f-actual)))
    tolerance=max(1.1*float(scale),.00012)
    good=(len(set(pts))==len(pts) and
          all(abs((v-pts[0])*float(scale)-j/float(r))<=tolerance for j,v in enumerate(pts)))
    need(good,f"{path.name}: non-uniform or unsupported fps. See references/project.md for CFR conversion.")
    return r,len(pts)


def pair(values, name):
    need(isinstance(values,(list,tuple)) and len(values)==2 and
         all(type(x) in (int,float) and 0<=x<=1 for x in values),f"bad normalized {name}")
    return np.array(values,dtype=float)


def safe_box(clip):
    """Normalized clean source rectangle, measured before any crop."""
    box=clip.get("safe",[0,0,1,1])
    need(isinstance(box,list) and len(box)==4, "safe must be [left,top,right,bottom]")
    left=pair(box[:2],"safe top-left")
    right=pair(box[2:],"safe bottom-right")
    need(np.all(right>left), "empty safe area")
    return np.r_[left,right]


def initialise(args):
    need(not args.out.exists() and args.out.suffix.lower()==".json","use a new .json plan file")
    need(args.videos and args.beats>=2, "supply footage and at least two beats per shot")
    need(math.isfinite(args.bpm) and args.bpm>0,"use a measured positive BPM")
    need(0<=args.first_beat and 0<=args.music_start,"audio offsets must be nonnegative")
    if args.in_points is not None:
        need(len(args.in_points)==len(args.videos),"give one source in-point (seconds) for every video")
        need(all(math.isfinite(v) and v>=0 for v in args.in_points),"bad source in-point")
    root=args.out.resolve().parent
    deliver.sizepair(args.size)
    files=[local(Path.cwd(),str(v)) for v in args.videos]
    masks=getattr(args,"masks",None)
    if masks:
        need(len(masks)==len(files),"give one mask for each source, in the same order")
        masks=[local(Path.cwd(),str(v)) for v in masks]
    mode=args.mode or ("body" if masks else "light")
    music=local(Path.cwd(),str(args.music))
    info=[video_info(v) for v in files]
    family=next((p for p in FAMILIES if all(r in p for r,_ in info)),None)
    need(family,"use one matching fps family across the edit. See references/project.md.")
    base,mobile=family
    period=60/Fraction(str(args.bpm))
    offset=Fraction(str(args.first_beat))
    def tick(b):
        return 2*round((offset+period*b)*mobile)
    total=args.beats*len(files)
    n=tick(total)
    need(n>=8 and period*mobile>=1,"tempo is too fast for this grid")
    p={"fps":str(base),"share_fps":str(mobile),"frames":n,"sample_rate":48000,
       "size":args.size,"audio":relative(music,root),"music_start":args.music_start,
       "mode":mode,"clips":[]}
    for i,(f,(r,amount)) in enumerate(zip(files,info)):
        at=tick(i*args.beats) if i else 0
        first=round(args.in_points[i]*r) if args.in_points is not None else 0
        clip={"at":at,"file":relative(f,root),"source":f"cam{i+1}","first":first,
              "fps":str(r),"source_frames":amount,"focus":[.5,.5],"zoom":1.0}
        if masks:
            need(video_info(masks[i])==(r,amount),f"shot {i}: mask fps or length differs")
            clip["mask"]=relative(masks[i],root)
        if i:
            clip["gesture"]="review action at cut"
            if mode!="cut":
                length=tick((i+1)*args.beats)-at
                pre=min(round(base*.13),length//4)
                post=min(round(base*.34),length//2)
                if mode=="body":
                    if args.in_points is None:
                        clip["first"]=math.ceil(pre*r/base)
                    pre=min(pre,clip["first"]*int(base/r))
                clip["transition"]={"pre":pre,"post":post,"backing":"hold"}
        p["clips"].append(clip)
    last=total-min(2,args.beats-1)
    p["ending"]={"last_hit":tick(last),"fade_start":max(tick(last),n-round(.40*base))}
    changes=set(clock.cuts(p))
    p["cues"]=[[tick(i),"change" if tick(i) in changes else "beat"]
               for i in range(last+1) if tick(i)>0]
    if args.punch:
        p["punches"]=[[t,.82 if t in changes else .42] for t,label in p["cues"] if t in changes or t==tick(last)]
    clock.inspect(p)
    check_music(p,root)
    root.mkdir(parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as out:
        print(json.dumps(p,ensure_ascii=False,indent=2),file=out)
    print("Wrote",args.out,"— review first, focus and cue positions before rendering.")


def check_music(p,root):
    f=local(root,p["audio"])
    s=probe(f,"-select_streams","a:0","-show_entries","stream=duration")
    need(s.get("streams"), f"no audio in {f.name}")
    start=p.get("music_start",0.)
    need(type(start) in (int,float) and math.isfinite(start) and start>=0,"invalid music_start")
    duration=s["streams"][0].get("duration")
    if duration and duration!="N/A":
        needed=(p["music"][-1][0]/48000 if p.get("music") else
                clock.music_end(p)/float(rate(p["fps"])))
        need(float(duration)+.001>=start+needed,
             f"audio too short: need {needed:.3f}s from {start:.3f}s. Use fewer beats or a longer track.")


def load(path,rvm=None):
    path=path.resolve(strict=True)
    root=path.parent
    p=json.loads(path.read_text(encoding="utf-8-sig"))
    summary=clock.inspect(p)
    mode=p.get("mode","light")
    need(mode in MODES,"mode must be cut, light or body")
    need(p.get("sample_rate",48000)==48000,"the MP4 workflow expects a 48000 Hz audio timeline")
    deliver.sizepair(p["size"])
    check_music(p,root)
    punches=punch.strikes(p)
    if p.get("ring"):
        need("ending" in p,"ring requires an ending")
        need(not punches or punches[-1][0]<=p["ending"]["last_hit"],"punch after ring-out")
    else:
        need(summary["music_samples"]==summary["audio_samples"],"short music bed requires ring=true")
    if rvm:
        need(rvm.is_file(),"provide a local FP32 RVM model")
        import onnxruntime
    info={}
    for i,c in enumerate(p["clips"]):
        need(not c.get("duplicates"), "remove proven duplicate exposures before this workflow")
        f=local(root,c["file"])
        if f not in info:
            info[f]=video_info(f)
        r,n=info[f]
        need(rate(c["fps"])==r,f"shot {i}: expected {c['fps']} fps, found {r}")
        need(c.get("source_frames",n)==n, f"shot {i}: source length changed, review first and source_frames")
        need(n>=summary["native_ranges"][i][1],f"shot {i}: not enough source frames")
        pair(c.get("focus",[.5,.5]),"focus")
        pair(c.get("center",[.5,.50]),"center")
        pair(c.get("target",[.50,.238]),"target")
        safe_box(c)
        head=c.get("head",[.5,.238,.105])
        need(len(head)==3 and 0<head[2]<=1,"head is x,y,radius")
        pair(head[:2],"head")
        need(1<=c.get("zoom",1)<=10,"zoom is a crop factor >= 1")
        if c.get("track"):
            rows=matchcut.read(local(root,c["track"]))
            lo,hi=summary["native_ranges"][i]
            need(lo in rows and hi-1 in rows,f"shot {i}: cover both ends including handles in track CSV")
        if c.get("mask"):
            mf=local(root,c["mask"])
            if mf not in info:
                info[mf]=video_info(mf)
            need(info[mf]==(r,n),f"shot {i}: mask must match source fps and number of frames")
        if mode=="body" or c.get("effect") or c.get("lift") or c.get("detail") or c.get("isolate"):
            need(c.get("mask") or rvm,f"shot {i}: pass --masks to init, set clips[{i}].mask in JSON, "
                 "or supply --rvm to check/render. Use light mode without masked effects for unmasked video.")
        if c.get("effect"):
            need(c["effect"] in ("echo","glass","heart","wings"),f"shot {i}: unsupported effect")
        if mode=="body" and i:
            pre,post,bg=clock.handles(c)
            need(post>0,f"shot {i}: body transitions need post frames")
            need(c.get("shape","round") in ("heart","sweep","round"),"unsupported reveal shape")
            if bg=="clean":
                local(root,c["clean"])
    return p,summary


def audio(p,info,root,work):
    location=local(root,p["audio"])
    sr=48000
    needed=p["music"][-1][0] if p.get("music") else info["music_samples"]
    cmd=[tool("ffmpeg"),"-nostdin","-v","error","-xerror","-ss",str(p.get("music_start",0)),
         "-i",str(location),"-map","0:a:0","-vn","-ar",str(sr),"-ac","2",
         "-t",f"{needed/sr+.02:.8f}","-f","f32le","-"]
    raw=sp.check_output(cmd)
    y=np.frombuffer(raw,"<f4").reshape(-1,2)
    need(len(y)>=needed,f"music too short after decoding ({len(y)} < {needed} samples)")
    y=y[:needed].copy()
    if p.get("music"):
        musicfit.write_wav(work/"in.wav",y,sr)
        musicfit.render(p,work/"in.wav",work/"aligned.wav")
        y=punch.read(work/"aligned.wav",sr)
    fps=rate(p["fps"])
    bed=len(y)
    if bed<info["audio_samples"]:
        y=np.pad(y,((0,info["audio_samples"]-bed),(0,0)))
    for f,weight in punch.strikes(p):
        punch.reinforce(y,sr,boundary(f,fps,sr),weight,55)
    if p.get("ring"):
        last=p["ending"]["last_hit"]
        punch.ring_out(y,sr,boundary(last,fps,sr),bed,p.get("echo_ms",250)/1000,p.get("tone_hz"))
    else:
        seconds=p.get("audio_fade",min(.35,len(y)/sr*.45))
        need(0<=seconds<=len(y)/sr,"invalid audio_fade")
        count=round(seconds*sr)
        if count:
            y[-count:]*=punch.smooth(np.linspace(1.,0.,count))[:,None]
    punch.limit(y,sr)
    y*=.89
    dest=work/"mix.wav"
    musicfit.write_wav(dest,y,sr)
    return dest


class Source:
    """Sequential display-frame reader. Never hold early or late frames to hide an overrun."""
    def __init__(self, path):
        self.src=cv.VideoCapture(str(path),cv.CAP_FFMPEG)
        self.path=path
        self.index=-1
        need(self.src.isOpened(),f"cannot open {path.name} with OpenCV. Convert it to H.264 MP4 first.")

    def get(self,index):
        need(index>self.index,f"non-monotonic read from {self.path.name}")
        while self.index+1<index:
            need(self.src.grab(),f"early EOF in {self.path.name}")
            self.index+=1
        ok,img=self.src.read()
        need(ok and img is not None,f"decode failed at {index} in {self.path.name}")
        self.index+=1
        return img

    def close(self):
        self.src.release()


class Take:
    def __init__(self,clip,root,size,span,base,model):
        self.clip=clip
        self.size=size
        self.lo,self.hi=span
        self.stride=int(base/rate(clip["fps"]))
        self.video=Source(local(root,clip["file"]))
        self.mask=self.keyer=self.track=self.boxes=self.last=None
        try:
            if clip.get("mask"):
                self.mask=Source(local(root,clip["mask"]))
            elif model is not None:
                self.keyer=stagefx.Matte(model)
            if clip.get("track"):
                self.track=matchcut.read(local(root,clip["track"]))
        except Exception:
            self.close()
            raise

    def close(self):
        self.video.close()
        if self.mask:
            self.mask.close()

    def layout(self,w,h):
        out_w,out_h=self.size
        safe=safe_box(self.clip)*[w,h,w,h]
        region=safe[2:]-safe[:2]
        z=min(region[0]/out_w,region[1]/out_h)/self.clip.get("zoom",1.)
        wh=np.minimum(z*np.array(self.size),region)
        if self.track:
            eyes=np.array([[self.track.get(i,{}).get(k,np.nan) for k in ("x","y")]
                           for i in range(self.lo,self.hi)])*[w,h]
            self.boxes=stagefx.camera(eyes,float(rate(self.clip["fps"])),safe,wh,
                                      target=self.clip.get("target",[.50,.238]))
        else:
            cx=pair(self.clip.get("focus",[.5,.5]),"focus")*[w,h]
            pos=np.clip(cx-wh*.5,safe[:2],np.maximum(safe[2:]-wh,safe[:2]))
            self.boxes=np.tile(np.r_[pos,wh],(self.hi-self.lo,1))
        self.dims=w,h

    def get(self,f):
        n=self.clip["first"]+(f-self.clip["at"])//self.stride
        need(self.lo<=n<self.hi,f"missing transition coverage at {f}")
        if self.last is not None and n==self.last[2]:
            return self.last
        img=self.video.get(n)
        h,w=img.shape[:2]
        if self.boxes is None:
            self.layout(w,h)
        need((w,h)==self.dims,"source size changes within a shot")
        box=self.boxes[n-self.lo]
        v=stagefx.crop_frame(img,box,self.size)
        alpha=None
        if self.mask:
            m=self.mask.get(n)
            need(m.shape[:2]==(h,w),"mask and frame have different pixel dimensions")
            plane=cv.cvtColor(m,cv.COLOR_BGR2GRAY)
            alpha=stagefx.crop_frame(plane,box,self.size).astype("f")/255
        elif self.keyer:
            alpha=self.keyer(v,n)
        if alpha is not None and self.clip.get("isolate"):
            xy=pair(self.clip.get("center",[.5,.50]),"center")*self.size
            alpha=stagefx.isolate(alpha,xy)
        if self.clip.get("lift") or self.clip.get("detail"):
            need(alpha is not None,"selective lift/detail needs a subject mask")
            v=stagefx.relight(v,alpha,lift=self.clip.get("lift",0),detail=self.clip.get("detail",0))
        self.last=(v,alpha,self.video.index,":".join(f"{x:.5f}" for x in box))
        return self.last


def positions(c,size):
    w,h=size
    origin=pair(c.get("center",[.50,.50]),"center")*size
    x,y,r=c.get("head",[.5,.238,.105])
    return origin,(x*w,y*h,r*h)


def wave_light(img,dt,duration,centre,palette):
    # No optical flow or guessed silhouette in unmasked mode. Keep a single exposure on screen.
    size,s,x,y=accents._plane(img)
    u=min(1.,abs(dt)/max(1,duration))
    v=(1.-u)**2
    travel=(1.-u if dt<0 else u)
    radius=(.28+.62*(1.-travel if dt<0 else travel))*min(size)
    dist=np.hypot(x-s*centre[0],y-s*centre[1])-radius
    soft=accents._beam(dist,min(size)*.106)
    rim=accents._beam(dist,min(size)*.0065)
    beam=accents._tint(v*(.092+.43*soft+.54*rim),palette)
    return accents._screen(img,beam)


def composited(p,root,info,model,trace):
    size=deliver.sizepair(p["size"])
    fps=rate(p["fps"])
    clips=p["clips"]
    heads=[positions(c,size) for c in clips]
    mode=p.get("mode","light")
    effects={}
    owners=[None]*p["frames"]
    for j,c in enumerate(clips):
        pre,post,bg=clock.handles(c)
        if j and mode!="cut":
            for f in range(c["at"]-pre,c["at"]+post):
                owners[f]=(j,pre,post,bg)
        if c.get("effect"):
            effects[j]=c["effect"]
    fade=p.get("ending",{}).get("fade_start",p["frames"])
    alive={}
    clean={}
    def take(j):
        if j not in alive:
            alive[j]=Take(clips[j],root,size,info["native_ranges"][j],fps,model)
        return alive[j]
    primary=0
    try:
        for f in range(p["frames"]):
            if primary+1<len(clips) and f==clips[primary+1]["at"]:
                primary+=1
            c=clips[primary]
            plate,alpha,n,key=take(primary).get(f)
            frame=plate
            if owners[f]:
                j,pre,post,backing=owners[f]
                b=clips[j]
                delta=f-b["at"]
                center,head=heads[primary]
                if mode=="light":
                    frame=wave_light(plate,delta,pre if delta<0 else post,center,
                                     (250,203,255) if j%2 else (255,221,144))
                else:
                    old_f=f if backing=="live" else min(b["at"]-1,f)
                    old,ma,_,_=take(j-1).get(old_f)
                    new,mb,_,_=take(j).get(f)
                    if backing=="clean" and j not in clean:
                        path=local(root,b["clean"])
                        background=cv.imdecode(np.fromfile(path,"uint8"),cv.IMREAD_COLOR)
                        need(background is not None and background.shape[1::-1]==size,
                             "clean backdrop must match output pixels")
                        clean[j]=background
                    frame=stagefx.reveal(old,new,ma,mb,float(delta/fps),center,
                          heads[j-1][1],next_head=heads[j][1],clean=clean.get(j),
                          pre=float(max(pre,1)/fps),post=float(post/fps),shape=b.get("shape","round"),
                          direction=b.get("direction",1))
            if primary in effects:
                delta=float((f-c["at"])/fps)
                if delta<.35:
                    center,head=heads[primary]
                    frame=accents.accent(frame,alpha,delta,center,kind=effects[primary],
                                         duration=.35,seed=primary+123)
            if f>=fade:
                gain=float(stagefx._ease((p["frames"]-1-f)/max(1,p["frames"]-1-fade)))
                frame=cv.convertScaleAbs(frame,alpha=gain**.74)
            trace.writerow([f,c["source"],n,key])
            yield f,frame
            for j in list(alive):
                if j<primary and (owners[f] is None or owners[f][0]-1>j):
                    alive.pop(j).close()
                    clean.pop(j+1,None)
    finally:
        for src in alive.values():
            src.close()


def render(path,dest,rvm=None,cap_mb=None,cache=None):
    p,info=load(path,rvm)
    root=path.resolve().parent
    size=deliver.sizepair(p["size"])
    base=rate(p["fps"])
    mobile=rate(p.get("share_fps",p["fps"]))
    stride=int(base/mobile)
    chunk=max(1,round(1.2*mobile))*stride
    report={"timeline":info}
    roles=[("master",base,1),("share",mobile,stride)]
    segments={name:[] for name,_,_ in roles}
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        scratch=Path(tmp)
        store=cache.resolve() if cache else scratch/"cache"
        store.mkdir(parents=True,exist_ok=True)
        mix=audio(p,info,root,scratch)
        trace=dest/"trace.csv"
        with trace.open("x",encoding="utf-8",newline="") as log:
            writer=csv.writer(log)
            writer.writerow([*clock.FIELDS,"camera"])
            files=[]
            for f,img in composited(p,root,info,rvm,writer):
                plate=scratch/f"{f:06}.bgr"
                img.tofile(plate)
                files.append(plate)
                if len(files)==chunk or f==p["frames"]-1:
                    for name,fps,step in roles:
                        current=files[::step]
                        kbps=deliver.capacity(info["duration"],cap_mb,name=="share")
                        segment=deliver.piece(store,current,fps,size,kbps,name=="share")
                        segments[name].extend(["file "+segment.name,f"duration {len(current)/float(fps):.12f}"])
                    for file in files:
                        file.unlink()
                    print(f"Frames {f+1}/{p['frames']}",flush=True)
                    files=[]
        clock.audit(p,trace)
        for name,fps,step in roles:
            out=dest/(name+".mp4")
            deliver.mux(store,segments[name],out,mix,p["frames"]//step,fps,size,cap_mb)
            report[name]=verify_mix.audit(out,p,name,mix,p["size"],delivery=True)
        deliver.pack(Namespace(master=dest/"master.mp4",share=dest/"share.mp4",output=dest/"phone.zip",
                     cap_mb=cap_mb,stem="video",cover=None,credits=None))
    report["trace_matches"]=True
    report["review"]=info["review"]+[name+": "+x for name,_,_ in roles for x in report[name]["review"]]
    (dest/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
    if report["review"]:
        print("Review:",*report["review"],sep="\n")
        return 2
    return 0
