#!/usr/bin/env python3
"""Compare attacks in the same windows. Optionally duck a music bed, reinforce selected hits and ring out."""
import argparse
import json
import math
from pathlib import Path
import sys
import wave

import numpy as np
from mixclock import boundary, count, cuts, inspect, need, rate
from musicfit import write_wav


def smooth(t):
    x=np.clip(t,0.,1.)
    return x*x*(3-2*x)


def band(x,sr,low,high):
    """Zero phase approximation for analysis or a short, softly gated modification."""
    f=np.fft.rfftfreq(len(x),1./sr)
    r=1/np.sqrt((1+(low/np.maximum(1.,f))**6)*(1+(f/high)**6))
    spectrum=np.fft.rfft(x,axis=0)*r.reshape((-1,)+(1,)*(x.ndim-1))
    return np.fft.irfft(spectrum,n=len(x),axis=0).astype("f")


def read(path,sr):
    with wave.open(str(path),"rb") as src:
        ch=src.getnchannels()
        need(ch in (1,2) and src.getsampwidth()==2 and src.getframerate()==sr,
             "need mono/stereo PCM16 at the plan sample rate")
        n=src.getnframes()
        need(n>0,"empty WAV")
        arr=np.frombuffer(src.readframes(n),"<i2").reshape(-1,ch).astype("f")/32768
        need(len(arr)==n,"truncated WAV")
        return arr


def contrast(y,sr,points):
    """Measure dB from [-57,-10] ms to [0,44] ms. Exclude silent baselines from medians."""
    def db(x):
        return float(10*math.log10(max(1e-12,np.mean(x*x))))
    out=[]
    for frame,k in points:
        row={"frame":frame}
        if k<round(.057*sr) or k+round(.044*sr)>len(y):
            row["review"]="incomplete comparison window"
        else:
            a,b=max(0,k-round(.15*sr)),min(len(y),k+round(.15*sr))
            mono=y[a:b].mean(axis=1)
            mid=k-a
            for name,sig in (("full",mono),("body",band(mono,sr,44,284)),
                             ("attack",band(mono,sr,165,min(7220,sr*.45)))):
                lo=db(sig[mid-round(.057*sr):mid-round(.01*sr)])
                hi=db(sig[mid:mid+round(.044*sr)])
                row[name+"_hit_db"]=round(hi,2)
                row[name+"_delta_db"]=round(hi-lo,2) if min(lo,hi)>-66 else None
            if row["full_delta_db"] is None:
                row["review"]="near-silent pre-hit or hit"
        out.append(row)
    valid=[row["full_delta_db"] for row in out if row.get("full_delta_db") is not None]
    return dict(median_db=round(float(np.median(valid)),2) if valid else None,
                measured=len(valid),windows=out)


def paired(a,b):
    """Use only time codes measurable in BOTH versions, even if one version has a longer tail."""
    va={r["frame"]:r["full_delta_db"] for r in a["windows"] if r.get("full_delta_db") is not None}
    vb={r["frame"]:r["full_delta_db"] for r in b["windows"] if r.get("full_delta_db") is not None}
    common=sorted(va.keys() & vb.keys())
    def med(d):
        return round(float(np.median([d[k] for k in common])),2) if common else None
    return dict(frames=common,before_db=med(va),after_db=med(vb))


def strikes(plan):
    allowed=set(cuts(plan))|{i for i,_ in plan.get("cues",[])}
    out=[]
    for at,amount in plan.get("punches",[]):
        count(at,"punch frame")
        need(at in allowed and (not out or at>out[-1][0]),"punches must be ordered, unique cuts or cues")
        need(type(amount) in (int,float) and 0<amount<=1,"punch amount must be in (0,1]")
        out.append((at,float(amount)))
    return out


def reinforce(y,sr,k,weight,hz):
    """Leave the natural hit in place. Open a short pocket, then layer a pitched kick and beater."""
    start=max(0,k-round(.19*sr))
    stop=min(len(y),k+round(.48*sr))
    t=(np.arange(start,stop)-k)/sr
    old=y[start:stop]
    g=smooth((t+.092)/.071)*(1-smooth(t/.019))
    lower=smooth((t+.109)/.077)*(1-smooth((t-.037)/.126))
    low=band(old,sr,24,165)
    old-=np.float32(.55*weight*lower)[:,None]*low
    old*=np.float32(1.-.47*weight*g)[:,None]
    d=t[t>=0]
    phase=2*np.pi*(hz*d+2.6*(1-np.exp(-d/.022))+.86*(1-np.exp(-d/.005)))
    body=.73*np.sin(phase)+.24*np.sin(2*phase)+.15*np.sin(3*phase)
    box=2*np.pi*(141*d+1.77*(1-np.exp(-d/.012)))
    thud=.65*np.tanh(1.55*body)*np.exp(-d/.091)
    thud+=(.32*np.sin(box)+.12*np.sin(2*box))*np.exp(-d/.032)
    edge=np.sin(2*np.pi*(518*d+2.37*(1-np.exp(-d/.0029))))*np.exp(-d/.006)
    attack=(thud+.29*edge)*smooth(d/.00055)*smooth((.44-d)/.076)
    y[k:stop]+=(weight*attack)[:,None]


def ring_out(y,sr,hit,bed_end,echo,root=None):
    """Resolve a chosen last stab into a stereo decay, without repeating the picture or a full bass hit."""
    n=len(y)-hit
    lead=min(round(.30*sr),bed_end-hit,round(n*.5))
    need(n>=sr*.40 and lead>=sr*.11, "leave a longer last hit and at least 0.4 s to resolve")
    need(.07<=echo<=.66 and echo*sr<n*.8, "adjust echo length to the tail")
    z=y[hit:]
    t=np.arange(n,dtype="f")/sr
    # The master before the hit is untouched. The bed fades into its own short reflections.
    z[:lead]*=smooth((lead-np.arange(lead))/(.7*lead))[:,None]
    z[lead:]=0
    pad=np.pad(z[:lead],((0,round(sr*.06)),(0,0)))
    bright=band(pad,sr,300,min(6300,sr*.42))[:lead]
    bright*=smooth(t[:lead,None]/.008)
    for j in range(1,8):
        start=round(echo*j*sr)
        if start>=n:
            break
        count=min(n-start,lead)
        z[start:start+count]+=.33*(.59**(j-1))*bright[:count,::(-1)**j]
    if root is not None:
        need(55<=root<=880,"choose a matching resolving tone in Hz")
        sig=np.zeros(n,"f")
        for j,r in enumerate([1.,2.,3.,4.006]):
            sig+=(.07/(1+j))*np.sin(2*np.pi*t*r*root)*np.exp(-t*(1.85+j*.94))
        z+=(sig*smooth(t/.023))[:,None]
    z*=smooth((t[-1]-t)/min(.55,n/sr*.48))[:,None]


def limit(y,sr):
    """Channel-linked short look-ahead limiter. The encoded true peak still needs checking."""
    block=round(sr*.002)
    levels=np.abs(y).max(axis=1)
    peak=np.pad(levels,(0,(-len(levels))%block)).reshape(-1,block).max(axis=1)
    g=np.minimum(1.,.83/(peak+1e-8))
    for i in range(1,len(g)):
        g[i]=min(g[i],1-(1-g[i-1])*.956)
    for i in range(len(g)-2,-1,-1):
        g[i]=min(g[i],1-(1-g[i+1])*.78)
    for a in range(0,len(y),sr):
        ix=np.arange(a,min(len(y),a+sr))
        curve=np.interp(ix,np.arange(len(g))*block+block*.5,g)
        y[a:a+len(ix)]*=np.minimum(curve,g[ix//block])[:,None]


def run(opt):
    plan=json.loads(opt.plan.read_text(encoding="utf-8-sig"))
    summary=inspect(plan)
    sr=plan.get("sample_rate",48000)
    fps=rate(plan["fps"])
    need(16000<=sr<=96000,"use a PCM mix at 16–96 kHz")
    y=read(opt.source,sr)
    hits=strikes(plan)
    frames=[a for a,_ in hits] or cuts(plan) or [a for a,_ in plan.get("cues",[])]
    if opt.all_cues:
        frames=sorted(set(cuts(plan)) | {a for a,_ in plan.get("cues",[])})
    points=[(n,boundary(n,fps,sr)) for n in frames]
    need(points,"supply cues or cuts")
    n=summary["audio_samples"]
    need(len(y) in (n,summary["music_samples"]),"check aligned WAV duration")
    report={"input":contrast(y,sr,points)}
    if opt.output:
        need(hits or opt.ring,"choose punches or --ring, or omit the output for analysis")
        need(35<=opt.root<=120,"choose a kick root in Hz")
        need(not opt.output.exists(), "choose a new mix output")
        bed=len(y)
        if bed<n:
            need(opt.ring,"short music bed needs a planned tail with --ring")
            y=np.pad(y,((0,n-bed),(0,0)))
        if opt.ring:
            need("ending" in plan, "declare ending.last_hit first")
            hit=plan["ending"]["last_hit"]
            need(not hits or hits[-1][0]<=hit,"punch scheduled in the decay")
        for f,weight in hits:
            reinforce(y,sr,boundary(f,fps,sr),weight,opt.root)
        if opt.ring:
            ring_out(y,sr,boundary(hit,fps,sr),bed,opt.echo_ms/1000,opt.tone)
        limit(y,sr)
        report["output"]=contrast(y,sr,points)
        report["edit"]=paired(report["input"],report["output"])
        write_wav(opt.output,y,sr)
    if opt.previous:
        old=read(opt.previous,sr)
        report["vs_previous"]=paired(contrast(old,sr,points),contrast(y,sr,points))
    if opt.phone:
        # Approximate phone band in bounded blocks for listening only.
        mono=y.mean(1)
        hp=np.empty_like(mono)
        for i in range(0,len(mono),sr*6):
            a,b=max(0,i-sr//3),min(len(mono),i+sr*6)
            hp[i:b]=band(mono[a:b+sr//3],sr,200,min(sr*.44,11000))[i-a:b-a]
        write_wav(opt.phone,hp[:,None]*.85,sr)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plan",type=Path)
    ap.add_argument("source",type=Path,help="aligned PCM16 WAV")
    ap.add_argument("output",type=Path,nargs="?",help="new PCM16 WAV, omit to measure only")
    ap.add_argument("--root",type=float,default=55.,help="kick frequency, Hz")
    ap.add_argument("--ring",action="store_true",help="replace audio after the last stab with a decay")
    ap.add_argument("--echo-ms",type=float,default=250.)
    ap.add_argument("--tone",type=float,help="optional harmonically matched resolving pitch, Hz")
    ap.add_argument("--previous",type=Path,help="earlier PCM16 mix, same origin and sample rate")
    ap.add_argument("--phone",type=Path,help="write a new, filtered mono audition copy")
    ap.add_argument("--all-cues",action="store_true",help="measure every cue and cut, keep punches selective")
    try:
        opt=ap.parse_args()
        need(not opt.ring or opt.output, "--ring needs an output")
        need(opt.tone is None or opt.ring, "--tone requires --ring")
        if opt.phone:
            need(not opt.phone.exists() and (not opt.output or opt.phone.resolve()!=opt.output.resolve()),
                 "use a separate new phone-test file")
        run(opt)
    except (ValueError,KeyError,IndexError,OSError,TypeError,wave.Error,ZeroDivisionError) as e:
        sys.exit(f"punch: {e}")
