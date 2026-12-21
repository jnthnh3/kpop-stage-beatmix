"""Estimate a fixed grid for audition. Never modifies the music or selects the choreography."""
from pathlib import Path
import math
import subprocess as sp

import numpy as np

from mixclock import need
from verify_mix import tool


def estimate(x):
    """Use a 200 Hz flux envelope from mono 12 kHz samples, with weighted phase voting."""
    need(len(x)>=4*12000,"use at least four seconds of rhythmic music")
    need(np.isfinite(x).all() and np.max(np.abs(x))>1e-5,"no audible signal to analyse")
    x=np.pad(x,(240,240))
    windows=np.lib.stride_tricks.sliding_window_view(x,480)[::60]
    taper=np.hanning(480).astype("f")
    parts=[]
    for pos in range(0,len(windows),512):
        stft=np.abs(np.fft.rfft(windows[pos:pos+512]*taper,axis=1))
        parts.append(np.log1p(2*stft))
    s=np.vstack(parts)
    flux=np.maximum(0,s[2:]-s[:-2])
    bands=np.stack([flux[:,u:v].mean(1) for u,v in [(1,7),(7,61),(61,219)]])
    norm=np.percentile(bands,97,axis=1)[:,None]
    y=np.array([.62,.73,.35])@np.minimum(3.,bands/np.maximum(.0001,norm))
    stronger=(y>=np.roll(y,1)) & (y>np.roll(y,-1)) & (y>max(.12,np.percentile(y,78)))
    ids=np.flatnonzero(stronger)
    ids=ids[(ids>2)&(ids<len(y)-3)]
    need(len(ids)>=5,"few clear attacks: choose another excerpt or supply BPM by ear")
    times=(ids+2)/200.
    weights=np.maximum(.01,y[ids]-np.median(y))
    bpm=np.arange(65.,185.01,.05)
    coherence=np.empty(len(bpm),complex)
    for k in range(0,len(bpm),64):
        phase=(2j*np.pi/60)*bpm[k:k+64,None]*times
        coherence[k:k+64]=np.exp(phase)@weights/weights.sum()
    score=np.abs(coherence)
    chosen=[]
    for n in np.argsort(-score):
        if any(abs(bpm[n]-row["bpm"])<max(4.,90/times[-1]) for row in chosen):
            continue
        seconds=60/bpm[n]
        lag=(np.angle(coherence[n])%(2*np.pi))*seconds/(2*np.pi)
        # Estimate slope from the recurring strong attacks, not from a single offbeat.
        cycle=np.rint((times-lag)/seconds)
        errors=np.abs(times-(lag+cycle*seconds))
        near=errors<min(.055,.1*seconds)
        if int(near.sum())>=5 and np.ptp(cycle[near])>=4:
            pick=np.array([np.argmax(weights*(cycle==c)*near) for c in np.unique(cycle[near])])
            slope,intercept=np.polyfit(cycle[pick],times[pick],1,w=weights[pick])
            if abs(slope-seconds)<.015*seconds and 65<=60/slope<=185:
                lag=intercept%slope
                seconds=slope
        if min(seconds-lag,lag)<.012:
            lag=0.
        chosen.append(dict(bpm=round(float(60/seconds),2),first_beat=round(float(lag),4),
                           concentration=round(float(score[n]),3)))
        if len(chosen)==3:
            break
    return chosen


def analyse(path,start,seconds):
    need(math.isfinite(start) and start>=0 and 4<=seconds<=90,
         "use a nonnegative start and 4 to 90 seconds for tempo estimation")
    path=Path(path).resolve(strict=True)
    need(path.is_file(),"choose a local music file")
    data=sp.check_output([tool("ffmpeg"),"-nostdin","-v","error","-xerror","-ss",str(start),
                         "-i",str(path),"-t",str(seconds),"-map","0:a:0","-vn","-ar","12000",
                         "-ac","1","-f","f32le","-"])
    return {"music_start":start,"audition_seconds":round(len(data)/48000,3),
            "candidates":estimate(np.frombuffer(data,"<f4")),
            "note":"First beat is an estimated phase in seconds after music_start. Audition it; check half and double tempo."}
