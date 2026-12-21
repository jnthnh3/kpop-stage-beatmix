#!/usr/bin/env python3
"""Read the actual export, check its display clock, decode once and review potential faults."""
import argparse
from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import subprocess as sp
import sys
import wave
from mixclock import inspect, need, rate, boundary, cuts


def tool(name):
    paths = [os.environ.get(name.upper()), shutil.which(name)]
    for p in paths:
        if p and Path(p).is_file() and os.access(p,os.X_OK):
            return str(Path(p).resolve())
    raise ValueError(f"set {name.upper()} or put {name} on PATH")


def probe(path,*args):
    data = sp.check_output([tool("ffprobe"),"-v","error",*args,"-of","json",str(path)])
    return json.loads(data)


def listen(raw, mix, sr, points):
    """Estimate onset near a cue. Test AAC lag separately against final-mix PCM."""
    import numpy as np
    y = np.frombuffer(raw,dtype="<i2").astype(float)/32768
    x = None
    if mix:
        with wave.open(str(mix),"rb") as w:
            need(w.getsampwidth()==2 and w.getframerate()==sr and w.getnchannels() in (1,2),
                 "supply the actual mono/stereo PCM16 mix at plan sample rate")
            need(abs(len(y)-w.getnframes()) <= max(4096,round(.03*sr)), "mix length mismatch")
            x = np.frombuffer(w.readframes(w.getnframes()),"<i2").reshape(-1,w.getnchannels()).mean(1)/32768
    marks = []
    block = max(1,round(sr/1000))
    for f,i in points:
        row = {"frame":f}
        # Search broadly first. Report competing onsets rather than forcing one at the planned beat.
        row["nearby_attack_ms"]=None
        a=125*block
        if a<=i<=len(y)-a:
            clip=y[i-a:i+a].copy()
            fade=np.hanning(64*block)
            clip[:32*block]*=fade[:32*block]
            clip[-32*block:]*=fade[-32*block:]
            spectrum=np.fft.rfft(clip)
            freq=np.fft.rfftfreq(2*a,1/sr)
            def onsets(lo,hi):
                gain=1/np.sqrt((1+(lo/np.maximum(1,freq))**8)*(1+(freq/hi)**8))
                v=np.fft.irfft(spectrum*gain)
                power=np.square(v.reshape(-1,block)).mean(1)
                env=np.sqrt(np.convolve(power,np.ones(5)/5,'same'))
                return np.maximum(0,env-np.roll(env,5))
            flux=onsets(190,7200)+.30*onsets(860,7800)+.17*onsets(35,140)
            wide=flux[60:191]
            p=int(wide.argmax())+60
            q=int(flux[109:142].argmax())+109
            if flux[p]>.0001 and flux[p]>3*np.median(wide):
                row["strongest_attack_ms"]=round((p-125)*block*1000/sr,2)
                row["local_relative_strength"]=round(float(flux[q]/flux[p]),3)
                if flux[q]>=.55*flux[p]:
                    row["nearby_attack_ms"]=round((q-125)*block*1000/sr,2)
        if x is not None:
            # Verify a local offset using a normalized search of +/-80 ms. A clipped search is inconclusive.
            spread = round(.08*sr)
            half = round(.064*sr)
            if i<half+spread or i+half+spread>min(len(x),len(y)):
                row["lag_ms"] = None
            else:
                ref=x[i-half:i+half]
                observed=y[i-half-spread:i+half+spread]
                nfft=1<<(len(ref)+len(observed)-1).bit_length()
                dot=np.fft.irfft(np.fft.rfft(observed,nfft)*np.fft.rfft(ref[::-1],nfft),nfft)
                energy=np.r_[0.,np.cumsum(observed*observed)]
                scores=dot[len(ref)-1:len(observed)]/np.sqrt(1e-16+np.sum(ref*ref)*np.maximum(
                    0,energy[len(ref):]-energy[:-len(ref)]))
                j=int(scores.argmax())
                row["correlation"]=round(float(scores[j]),4)
                row["lag_ms"]=round(1000*(j-spread)/sr,3) if scores[j]>.80 and 0<j<2*spread else None
        marks.append(row)
    return marks


def terminal_fade(line,plan,length,fps):
    """A candidate only. A human must opt in after viewing the planned end."""
    if not plan or "fade_start" not in plan.get("ending",{}):
        return False
    match=re.search(r"black_start:([\d.]+)\s+black_end:([\d.]+)",line)
    if not match:
        return False
    start,end=map(float,match.groups())
    fade=plan["ending"]["fade_start"]/float(rate(plan["fps"]))
    return (start+1e-5>=fade and 0<=float(length)-start<=.18
            and start<=end and abs(float(length)-end)<=1.1/float(fps)+1e-5)


def faststart(path):
    """Look for real top-level boxes without reading the compressed payload."""
    total=path.stat().st_size
    with path.open("rb") as f:
        while f.tell()+8<=total:
            start=f.tell()
            header=f.read(8)
            size=int.from_bytes(header[:4],"big")
            if size==1:
                size=int.from_bytes(f.read(8),"big")
            if size < f.tell()-start or start+size>total:
                return False
            if header[4:] in (b"moov",b"mdat"):
                return header[4:]==b"moov"
            f.seek(start+size)
    return False


def audit(path,plan,version,mix=None,dimensions=None,*,accept_tail=False,delivery=False):
    path=path.resolve(strict=True)
    meta=probe(path,"-show_streams")
    vid=next((d for d in meta["streams"] if d["codec_type"]=="video" and
              not d.get("disposition",{}).get("attached_pic",0)),None)
    aud=next((d for d in meta["streams"] if d["codec_type"]=="audio"),None)
    need(vid and aud,"missing video or audio")
    actual=rate(vid["avg_frame_rate"])
    sr=int(aud["sample_rate"])
    size=f'{vid["width"]}x{vid["height"]}'
    issues=[]
    fade_candidates=[]
    if delivery:
        if not faststart(path):
            issues.append("check MP4 faststart")
        if vid["codec_name"]!="h264" or vid.get("pix_fmt")!="yuv420p" or aud["codec_name"]!="aac":
            issues.append("check H.264, yuv420p and AAC for mobile")
        if any(vid.get(key)!="bt709" for key in ("color_space","color_primaries","color_transfer")):
            issues.append("check all SDR BT.709 labels against the source")
        if aud.get("channels")!=2 or sr!=48000:
            issues.append("check stereo 48 kHz delivery")
    if dimensions and size!=dimensions:
        issues.append("resolution mismatch")
    vt=Fraction(vid["time_base"])
    start=Fraction(vid["start_time"])
    astart=Fraction(aud["start_time"])
    length=Fraction(vid["duration"])
    need(length>0 and 8000<=sr<=192000, "check video duration and sample rate")
    points=[]
    if plan:
        info=inspect(plan)
        base=rate(plan["fps"])
        target=rate(plan.get("share_fps",plan["fps"])) if version=="share" else base
        count=info["frames"]*target/base
        need(count.denominator==1,"fractional output frame")
        need(sr==plan.get("sample_rate",48000),"audio sample rate differs from EDL")
        points=[(f,boundary(f,base,sr)) for f in sorted(set(info["cuts"])|{r[0] for r in plan.get("cues",[])})]
    else:
        target=actual
        count=round(length*actual)
    need(actual==target, f"expected {target} fps, found {actual}")
    if abs(start)>vt or abs(astart-start)>max(vt,Fraction(1,1000)):
        issues.append("stream start offset")
    if abs(length-count/target)>max(vt,Fraction(1,1000000)):
        issues.append("duration disagrees with frame count")
    if abs(Fraction(aud["duration"])-length)>max(Fraction(1,1000),Fraction(1,sr)):
        issues.append("audio/video duration mismatch")
    packets=probe(path,"-select_streams",str(vid["index"]),"-show_entries","packet=pts,duration")["packets"]
    pts=sorted(int(p["pts"]) for p in packets)
    need(len(pts)==count,"video packet count differs from expected frame count")
    worst=max(abs(p*vt-start-Fraction(i,1)/target) for i,p in enumerate(pts))
    if len(set(pts))!=len(pts) or worst>vt+Fraction(1,1000000):
        issues.append("nonuniform or duplicate presentation timestamps")
    vf="blackdetect=d=0.08:pix_th=0.08:pic_th=0.95,freezedetect=n=0.002:d=0.12"
    cmd=[tool("ffmpeg"),"-nostdin","-hide_banner","-nostats","-v","info","-xerror",
         "-i",str(path),"-map",f'0:{vid["index"]}',
         "-vf",vf,"-fps_mode","passthrough","-f","null","-",
         "-map",f'0:{aud["index"]}',"-ac","1","-ar",str(sr),"-c:a","pcm_s16le","-f","s16le","pipe:1"]
    if delivery:
        idx=cmd.index("-ac")
        cmd[idx:idx]=["-af","ebur128=peak=true:framelog=verbose"]
    p=sp.run(cmd,stdout=sp.PIPE,stderr=sp.PIPE)
    log=p.stderr.decode(errors="replace")
    need(p.returncode==0, "decode failed: "+log[-500:])
    need(abs(len(p.stdout)//2-round(length*sr))<=max(2048,round(.025*sr)),"decoded audio length mismatch")
    m=re.findall(r"frame=\s*(\d+)",log)
    if not m or int(m[-1])!=count:
        issues.append("decoded frame count needs review")
    meter={}
    if delivery:
        report=log.rsplit("Summary:",1)[-1]
        for key,pat in (("lufs",r"\bI:\s+([-+.\d]+) LUFS"),("true_peak_db",r"Peak:\s+([-+.\d]+) dBFS")):
            found=re.search(pat,report)
            meter[key]=float(found.group(1)) if found else None
        if None in meter.values():
            issues.append("check loudness meter and silent audio")
        elif meter["true_peak_db"]>-.5:
            issues.append("low true-peak headroom after AAC, inspect and remaster if needed")
    for line in log.splitlines():
        if "black_start:" in line or "freeze_start:" in line:
            if terminal_fade(line,plan,length,actual):
                fade_candidates.append(line.strip())
                if accept_tail:
                    continue
            issues.append(line.strip())
    if mix and not points:
        points=[(int(count*t/4),boundary(int(count*t/4),target,sr)) for t in (1,2,3)]
    results=listen(p.stdout,mix,sr,points) if points else []
    point_rate=base if plan else target
    for row in results:
        display=row["frame"]*target/point_rate
        row["time_s"]=round(float(row["frame"]/point_rate),6)
        row["output_frame"]=int(display) if display.denominator==1 else None
    if mix and any(z.get("lag_ms") is None or abs(z["lag_ms"])>2 for z in results):
        issues.append("align or review low-confidence audio match")
    ambiguous=[z["frame"] for z in results if plan and (z.get("nearby_attack_ms") is None or
               abs(z.get("strongest_attack_ms",0))>16)]
    on_cuts=[z.get("strongest_attack_ms") for z in results if plan and z["frame"] in cuts(plan)]
    return dict(file=path.name,size=size,fps=str(actual),frames=len(pts),duration_s=float(length),
                max_clock_error_ms=round(float(worst*1000),5),codec=vid["codec_name"],
                pixel_format=vid["pix_fmt"],color=vid.get("color_space"),audio=aud["codec_name"],
                review=issues,listen_again=ambiguous,cue_fps=str(point_rate),sound_windows=results,
                cut_attacks_ms=on_cuts,terminal_fade=fade_candidates,
                accepted_tail=bool(accept_tail and fade_candidates),meter=meter)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video",type=Path)
    ap.add_argument("--plan",type=Path)
    ap.add_argument("--share",action="store_true")
    ap.add_argument("--mix",type=Path,help="PCM16 master mix before AAC encoding")
    ap.add_argument("--size",help="expected storage dimensions, e.g. 1080x1920")
    ap.add_argument("--accept-tail",action="store_true",help="after manual check only, allow planned terminal fade")
    ap.add_argument("--delivery",action="store_true",help="check SDR mobile formatting, faststart and loudness")
    args=ap.parse_args()
    try:
        plan=json.loads(args.plan.read_text(encoding="utf-8-sig")) if args.plan else None
        result=audit(args.video,plan,"share" if args.share else "master",args.mix,args.size,
                     accept_tail=args.accept_tail,delivery=args.delivery)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        sys.exit(2 if result["review"] else 0)
    except (OSError, KeyError, IndexError, TypeError, ValueError, ZeroDivisionError,
            ImportError, wave.Error, sp.CalledProcessError) as e:
        sys.exit(f"verify_mix: {e}")
