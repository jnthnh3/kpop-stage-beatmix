#!/usr/bin/env python3
"""Serial, resumable SDR export from BGR24 plates, or a verified local sharing archive."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
import re
import subprocess as sp
import sys
from tempfile import TemporaryDirectory
import wave
import zipfile

from mixclock import inspect, rate, need
from verify_mix import tool, probe, faststart


def capacity(seconds,limit_mb,share):
    """Use decimal MB, include audio and leave room for segment starts and MP4 metadata."""
    k=8000 if share else 20000
    if limit_mb is not None:
        k=min(k,math.floor(limit_mb*8000*.91/seconds-276))
    need(k>=240,"budget too small, choose another duration or a separate delivery")
    return k


def budget(path,limit):
    if limit is not None:
        need(path.stat().st_size<=limit*1e6,"file exceeds delivery limit; reduce bitrate and rerun")


def publish_file(src,dst):
    """Expose a finished file without overwriting a previous edit, also on removable drives."""
    try:
        os.link(src,dst)
    except FileExistsError:
        raise
    except OSError:
        with src.open("rb") as f, dst.open("xb") as out:
            try:
                shutil.copyfileobj(f,out)
                out.flush()
            except BaseException:
                out.close()
                dst.unlink(missing_ok=True)
                raise


def digest(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for piece in iter(lambda:f.read(1024**2),b""):
            h.update(piece)
    return h.hexdigest()


def sizepair(s):
    w,h=map(int,s.split("x"))
    need(min(w,h)>0 and w%2==h%2==0,"expected positive even WIDTHxHEIGHT")
    return w,h


def fields(path):
    streams=probe(path,"-show_streams")["streams"]
    v=[s for s in streams if s["codec_type"]=="video" and not s.get("disposition",{}).get("attached_pic")]
    a=[s for s in streams if s["codec_type"]=="audio"]
    need(len(v)==1 and len(a)<=1,"choose a single video and audio program")
    return v[0],a[0] if a else None


def validate(path,n,fps,dimensions,muxed=False):
    v,a=fields(path)
    need((v["width"],v["height"])==dimensions and rate(v["avg_frame_rate"])==fps,"wrong geometry or fps")
    need(int(v["nb_frames"])==n and abs(float(v["start_time"]))<1e-5,"unexpected video timing")
    expected=n/float(fps)
    need(abs(float(v["duration"])-expected)<.0001,"segment length drift")
    if muxed:
        need(a and a["codec_name"]=="aac" and faststart(path),"verify audio and MP4 faststart")
        need(abs(float(a["duration"])-expected)<.0011 and abs(float(a["start_time"]))<.001,
             "audio/video length or offset mismatch")


def piece(cache,files,fps,size,k,share):
    w,h=size
    binary=tool("ffmpeg")
    scale=math.lcm(1000,fps.numerator)
    cmd=[binary,"-v","error","-nostdin","-xerror","-f","rawvideo","-framerate",str(fps),
         "-pix_fmt","bgr24","-s",f"{w}x{h}","-i","-","-an",
         "-vf","scale=out_color_matrix=bt709:in_range=pc:out_range=tv:flags=lanczos+accurate_rnd+full_chroma_inp,format=yuv420p,setsar=1",
         "-c:v","libx264","-profile:v","high","-preset","medium",
         "-crf","16" if share else "14","-maxrate",f"{k}k","-bufsize",f"{round(.52*k)}k",
         "-color_primaries","bt709","-colorspace","bt709","-color_trc","bt709",
         "-x264-params","vbv-init=.59:aq-mode=3:aq-strength=.87:ref=4:rc-lookahead=25:"
         "colorprim=bt709:transfer=bt709:colormatrix=bt709",
         "-video_track_timescale",str(scale),"-movie_timescale",str(scale)]
    signature=hashlib.sha256(json.dumps([cmd,Path(binary).stat().st_mtime_ns]).encode())
    hashes=[]
    for f in files:
        need(f.stat().st_size==w*h*3,f"bad BGR24 frame length: {f.name}")
        value=digest(f)
        signature.update(value.encode())
        hashes.append(value)
    target=cache/(signature.hexdigest()+".mp4")
    if target.exists():
        validate(target,len(files),fps,size)
        print("reused",target.name[:12],len(files),flush=True)
        return target
    with TemporaryDirectory(dir=cache) as tmp:
        raw=Path(tmp)/"part.mp4"
        proc=sp.Popen(cmd+[str(raw)],stdin=sp.PIPE)
        try:
            for j,f in enumerate(files):
                data=f.read_bytes()
                need(hashlib.sha256(data).hexdigest()==hashes[j],f"frame changed during encode: {f}")
                proc.stdin.write(data)
        finally:
            try:
                proc.stdin.close()
            finally:
                code=proc.wait()
        need(code==0,"encode failed")
        validate(raw,len(files),fps,size)
        publish_file(raw,target)
    print("encoded",target.name[:12],len(files),flush=True)
    return target


def encode(o):
    plan=json.loads(o.plan.read_text(encoding="utf-8-sig"))
    summary=inspect(plan)
    base=rate(plan["fps"])
    fps=rate(plan.get("share_fps",plan["fps"])) if o.share else base
    step=int(base/fps)
    size=sizepair(o.size)
    need(o.output.suffix.lower()==".mp4" and not o.output.exists(),"choose a new MP4")
    with wave.open(str(o.mix),"rb") as src:
        hz=src.getframerate()
        need(hz==48000 and src.getnchannels()==2 and src.getsampwidth()==2,
             "use the final stereo 48 kHz PCM16 mix")
        need(plan.get("sample_rate",48000)==hz and src.getnframes()==summary["audio_samples"],
             "supply the full mix including the tail")
    limit=capacity(summary["duration"],o.cap_mb,o.share)
    k=limit if o.kbps is None else min(o.kbps,limit)
    need(k>=240,"bitrate too low")
    stride=max(1,round(o.chunk_seconds*fps))*step
    need(.2<=o.chunk_seconds<=30,"choose 0.2 to 30 second chunks")
    if o.cache:
        o.cache.mkdir(parents=True,exist_ok=True)
    ctx=nullcontext(o.cache) if o.cache else TemporaryDirectory(dir=o.output.parent)
    with ctx as directory:
        cache=Path(directory).resolve()
        lines=[]
        for start in range(0,plan["frames"],stride):
            last=min(start+stride,plan["frames"])
            files=[o.frames/f"{f:06}.bgr" for f in range(start,last,step)]
            path=piece(cache,files,fps,size,k,o.share)
            lines.extend(["file "+path.name,f"duration {len(files)/float(fps):.12f}"])
        mux(cache,lines,o.output,o.mix,plan["frames"]//step,fps,size,o.cap_mb)
    print("saved",o.output,o.output.stat().st_size,"bytes, target ceiling",k,"kbps")


def mux(cache,lines,output,mix,n,fps,size,cap_mb):
    """Join encoded segments and encode one continuous stereo track."""
    scale=math.lcm(fps.numerator,48000)
    need(scale<2**31,"use a standard timescale")
    with TemporaryDirectory(dir=output.parent) as tmp:
        out=Path(tmp)/"mux.mp4"
        # Only one source of AAC priming, and no audio at segment boundaries.
        # The concat list must be closed before a child process opens it on Windows.
        fd,name=tempfile.mkstemp(dir=cache,suffix=".ffconcat")
        try:
            with os.fdopen(fd,"w",encoding="utf-8",newline="\n") as listing:
                listing.write("\n".join(lines)+"\n")
            sp.run([tool("ffmpeg"),"-v","error","-xerror","-nostdin","-f","concat","-safe","1",
                    "-i",name,"-i",str(mix),"-map","0:v","-map","1:a",
                    "-c:v","copy","-c:a","aac","-b:a","248k","-ar","48000",
                    "-video_track_timescale",str(math.lcm(1000,fps.numerator)),
                    "-movie_timescale",str(scale),"-movflags","+faststart",str(out)],check=True)
        finally:
            Path(name).unlink(missing_ok=True)
        validate(out,n,fps,size,True)
        budget(out,cap_mb)
        publish_file(out,output)


def aac_digest(path):
    return sp.check_output([tool("ffmpeg"),"-nostdin","-v","error","-xerror","-i",str(path),
                           "-map","0:a:0","-c:a","copy","-f","hash","-hash","sha256","-"]).strip()


def pack(o):
    need(not o.output.exists() and o.output.suffix.lower()==".zip","choose a new ZIP")
    need(re.fullmatch("[A-Za-z0-9_-]{1,30}",o.stem),"use a short ASCII filename stem")
    stamps=[]
    for f in (o.master,o.share):
        budget(f,o.cap_mb)
        v,a=fields(f)
        need(faststart(f) and a and a["codec_name"]=="aac" and v["codec_name"]=="h264",
             "expected H.264 and AAC with faststart")
        need(abs(float(v["start_time"]))<1e-4 and abs(float(a["start_time"]))<.001,
             "review non-zero starting timestamps")
        stamps.append([float(v["duration"]),float(a["duration"])])
    need(max(sum(stamps,[]))-min(sum(stamps,[]))<=.001,"durations differ")
    need(aac_digest(o.master)==aac_digest(o.share),"the AAC streams differ, use a common audio master")
    files={o.stem+".mp4":o.share}
    for f,exts,k in ((o.credits,(".md",".txt"),"credits"),(o.cover,(".jpg",".jpeg",".png"),"cover")):
        if f:
            ext=f.suffix.lower()
            need(ext in exts,"unexpected credits or cover format")
            files[k+ext]=f
    with TemporaryDirectory(dir=o.output.parent) as folder:
        new=Path(folder)/"phone.zip"
        with zipfile.ZipFile(new,"x",compression=zipfile.ZIP_STORED) as z:
            for name,p in files.items():
                z.write(p,name)
        budget(new,o.cap_mb)
        with zipfile.ZipFile(new) as z:
            need(z.namelist()==list(files),"archive names differ")
            for name,p in files.items():
                with p.open("rb") as f,z.open(name) as member:
                    while True:
                        buf=f.read(1024*1024)
                        need(member.read(max(1,len(buf)))==buf,"archive data mismatch")
                        if not buf:
                            break
        publish_file(new,o.output)
    print("verified",o.output,list(files),o.output.stat().st_size,"bytes")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest="op",required=True)
    e=cmd.add_parser("encode",help="render one version from 000000.bgr, 000001.bgr, ...")
    for k in ("plan","frames","mix","output"):
        e.add_argument(k,type=Path)
    e.add_argument("--size",default="1080x1920")
    e.add_argument("--kbps",type=int)
    e.add_argument("--chunk-seconds",type=float,default=1.2)
    e.add_argument("--share",action="store_true")
    e.add_argument("--cache",type=Path,help="project-local directory to reuse finished segments")
    z=cmd.add_parser("pack",help="compare audio, create and verify a local phone ZIP")
    for k in ("master","share","output"):
        z.add_argument(k,type=Path)
    z.add_argument("--stem",default="video")
    z.add_argument("--cover",type=Path)
    z.add_argument("--credits",type=Path)
    for parser in (e,z):
        parser.add_argument("--cap-mb",type=float,help="per-file decimal MB, including the final ZIP")
    try:
        args=p.parse_args()
        (encode if args.op=="encode" else pack)(args)
    except (OSError,ValueError,IndexError,KeyError,TypeError,OverflowError,ZeroDivisionError,
            wave.Error,sp.CalledProcessError,zipfile.BadZipFile) as exc:
        sys.exit(f"deliver: {exc}")
