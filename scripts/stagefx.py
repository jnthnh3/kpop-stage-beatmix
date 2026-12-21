"""Per-shot camera, RVM alpha, and garment-first composite. Input frames are BGR uint8."""
from pathlib import Path
import math
import numpy as np
import cv2 as cv


def smooth(x, sigma):
    n = max(1, math.ceil(sigma*3))
    w = np.exp(-.5*(np.arange(-n,n+1)/max(.01,sigma))**2)
    w /= w.sum()
    return np.stack([np.convolve(np.pad(v,(n,n),mode="edge"),w,"valid") for v in x.T],axis=1)


def flow_step(prev, cur, eye, radius):
    """Predict a short displacement in same-sized grayscale proxy coordinates. Return None on drift."""
    if prev.shape!=cur.shape or prev.ndim!=2 or prev.dtype!=np.uint8 or cur.dtype!=np.uint8:
        raise ValueError("supply aligned grayscale uint8 camera proxies")
    mask=np.zeros_like(prev)
    cv.circle(mask,tuple(np.int32(np.rint(eye))),int(radius),255,-1)
    pts=cv.goodFeaturesToTrack(prev,55,.008,4,mask=mask,blockSize=4)
    if pts is None or len(pts)<5:
        return None
    options=dict(winSize=(19,19),maxLevel=3,criteria=(cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,18,.012))
    nxt,ok,err=cv.calcOpticalFlowPyrLK(prev,cur,pts,None,**options)
    if nxt is None:
        return None
    back,valid,_=cv.calcOpticalFlowPyrLK(cur,prev,nxt,None,**options)
    if back is None:
        return None
    good=(ok[:,0]>0)&(valid[:,0]>0)&(err[:,0]<42)&(np.linalg.norm(back[:,0]-pts[:,0],axis=1)<1.75)
    if good.sum()<5:
        return None
    moves=(nxt-pts)[good,0]
    med=np.median(moves,axis=0)
    keep=np.linalg.norm(moves-med,axis=1)<max(2.4,.10*radius)
    if keep.sum()<max(5,.48*len(moves)) or np.linalg.norm(med)>radius:
        return None
    return np.asarray(eye)+np.median(moves[keep],axis=0)


def camera(eyes, fps, safe, crop, target=(.50,.21), strength=.90, max_gap=.16):
    """Eyes are source pixel pairs on native exposures. Mark unreliable pairs NaN.
    safe is a clean source-pixel rectangle x0,y0,x1,y1. Returns source crop x,y,w,h.
    crop may be a pair or an N x 2 path. Change size along a smooth dolly, not per detection.
    A single shot only. Connect different cameras via composition, never track across a cut.
    """
    p=np.asarray(eyes,dtype=float).copy()
    if (p.ndim!=2 or p.shape[1]!=2 or not len(p) or not 0<=strength<=1
        or not math.isfinite(fps) or fps<=0 or not math.isfinite(max_gap) or max_gap<0):
        raise ValueError("expected non-empty Nx2 observations, positive fps and strength 0..1")
    rect=np.asarray(safe,dtype=float)
    wh=np.broadcast_to(np.asarray(crop,dtype=float),p.shape)
    dest=np.broadcast_to(np.asarray(target,dtype=float),p.shape)
    if (rect.shape!=(4,) or not np.all(np.isfinite(wh)) or not np.all(np.isfinite(rect)) or
        not np.all(np.isfinite(wh)) or np.any(wh<=0) or np.any(rect[2:]-rect[:2]<wh)
        or not np.all((dest>=0)&(dest<=1))):
        raise ValueError("crop or target outside safe area. Select a cleaner take")
    valid=np.isfinite(p).all(axis=1)
    ii=np.flatnonzero(valid)
    if not valid[0] or not valid[-1] or np.any(np.diff(ii)-1 > max_gap*fps):
        raise ValueError("add a verified head anchor at the edge or in the occlusion")
    if not valid.all():
        for j in (0,1):
            p[:,j]=np.interp(np.arange(len(p)),ii,p[ii,j])
    # Two scales reduce jitter while maintaining a small amount of organic movement.
    fast=smooth(p,.033*fps)
    slow=smooth(p,.165*fps)
    pos=fast*strength+slow*(1-strength)
    pos-=smooth(dest,.048*fps)*wh
    # Average positions inside a convex, fixed clean rectangle. No one-frame boundary snap.
    pos=smooth(np.clip(pos,rect[:2],rect[2:]-wh),.029*fps)
    return np.column_stack([np.clip(pos,rect[:2],rect[2:]-wh),wh])


def lock_edge(boxes, eyes, face_heights, target, safe, span, at_start=True, max_zoom=1.10):
    """Ease a shot towards a shared final eye x,y and face height (all fractions).
    Only crop within the available clean source. Report residuals rather than invent pixels.
    """
    out=np.array(boxes,dtype=float,copy=True)
    pts=np.asarray(eyes,dtype=float)
    heights=np.asarray(face_heights,dtype=float)
    rect=np.asarray(safe,dtype=float)
    goal=np.asarray(target,dtype=float)
    if (out.ndim!=2 or out.shape[1]!=4 or not len(out) or pts.shape!=(len(out),2)
        or heights.shape!=(len(out),) or rect.shape!=(4,) or goal.shape!=(3,)
        or not all(np.isfinite(v).all() for v in (out,pts,heights,rect,goal))
        or np.any(out[:,2:]<=0) or np.any(heights<=0) or np.any(goal<0)
        or goal[2]<=0 or np.any(goal>1) or span<2 or not math.isfinite(max_zoom) or max_zoom<1
        or np.any(out[:,:2]<rect[:2]-1e-5) or np.any(out[:,:2]+out[:,2:]>rect[2:]+1e-5)):
        raise ValueError("provide clean crops, filled anchors, normalized target and at least two exposures")
    if len(out)<2:
        raise ValueError("shot too short for an eased move")
    i=0 if at_start else -1
    w=_ease(1-np.arange(len(out))/(min(span,len(out))-1))
    w=w if at_start else w[::-1]
    wh=out[:,2:].copy()
    old=(pts-out[:,:2])/wh
    factor=np.clip(heights[i]/(goal[2]*wh[i,1]),1/max_zoom,
                   np.min((rect[2:]-rect[:2])/wh[i]))
    wh*=np.minimum(1+(factor-1)*w,np.min((rect[2:]-rect[:2])/wh,axis=1))[:,None]
    desired=old+(goal[:2]-old[i])*w[:,None]
    out[:,:2]=np.clip(pts-wh*desired,rect[:2],rect[2:]-wh)
    out[:,2:]=wh
    achieved=np.r_[(pts[i]-out[i,:2])/wh[i],heights[i]/wh[i,1]]
    return out,achieved-goal


def crop_matrix(xywh,size):
    """Original pixel centres to final pixel centres. Left-multiply by any later transform."""
    x,y,w,h=xywh
    ow,oh=size
    if min(w,h,ow,oh)<=0 or not np.isfinite([x,y,w,h,ow,oh]).all():
        raise ValueError("invalid crop")
    return np.float64([[ow/w,0,(.5-x)*ow/w-.5],[0,oh/h,(.5-y)*oh/h-.5],[0,0,1]])


def project(matrix,points):
    """Project one point or an array of pixel pairs, including perspective photo frames."""
    m=np.asarray(matrix,dtype=float)
    p=np.asarray(points,dtype=float)
    if m.shape==(2,3):
        m=np.vstack([m,[0,0,1]])
    if m.shape!=(3,3) or p.shape[-1:]!=(2,) or not np.isfinite(p).all() or not np.isfinite(m).all():
        raise ValueError("need a finite transform and pixel pairs")
    xy=p@m[:2,:2].T+m[:2,2]
    divisor=p@m[2,:2]+m[2,2]
    if np.any(abs(divisor)<1e-8):
        raise ValueError("point projects to infinity")
    return xy/np.asarray(divisor)[...,None]


def crop_frame(frame, xywh, size):
    """Pixel-centred subpixel recrop. size is the final width and height."""
    x,y,w,h=xywh
    ow,oh=size
    if min(ow,oh,w,h)<=0 or x<0 or y<0 or x+w>frame.shape[1]+1e-5 or y+h>frame.shape[0]+1e-5:
        raise ValueError("out of frame")
    m=crop_matrix(xywh,size)
    return cv.warpAffine(frame,m[:2],(ow,oh),flags=cv.INTER_CUBIC,
                         borderMode=cv.BORDER_REPLICATE)


class Matte:
    """FP32 RVM recurrent inference. Call once per native picture, in order, then reset per angle."""
    def __init__(self,path):
        import onnxruntime as ort
        self.session=ort.InferenceSession(str(Path(path)),providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self):
        self.states=[np.zeros((1,1,1,1),"f") for _ in range(4)]
        self.last=None
        self.shape=None

    def __call__(self,bgr,n):
        if self.last is not None and (self.shape!=bgr.shape[:2] or n!=self.last+1):
            raise ValueError("reset state on an angle/size change. Process each exposure once")
        h,w=bgr.shape[:2]
        ratio=min(1.,896/max(h,w))
        small=cv.resize(bgr,(round(w*ratio),round(h*ratio)),interpolation=cv.INTER_AREA)
        src=cv.cvtColor(small,cv.COLOR_BGR2RGB).transpose(2,0,1)[None].astype("f")/255
        d=np.asarray([min(1.,420/max(small.shape[:2]))],"f")
        feed={f"r{i+1}i":r for i,r in enumerate(self.states)}
        _,pha,*self.states=self.session.run(None,dict(src=src,downsample_ratio=d,**feed))
        self.shape,self.last=(h,w),n
        return cv.resize(pha[0,0],(w,h),interpolation=cv.INTER_LINEAR).clip(0,1)


def _ease(x):
    u=np.clip(x,0,1)
    return u*u*(3-2*u)


def _mix(a,b,alpha):
    m=cv.resize(np.float32(alpha),a.shape[1::-1],interpolation=cv.INTER_LINEAR)
    return cv.blendLinear(a,b,1-m,m)


def _alpha(mask,size):
    if mask.ndim!=2:
        raise ValueError("alpha must have a single channel")
    a=cv.resize(mask.astype("f"),size,interpolation=cv.INTER_AREA)
    if mask.dtype==np.uint8 and mask.max()>1:
        a/=255
    if not np.all(np.isfinite(a)) or a.min()<0 or a.max()>1.001 or (a>.5).all() or not (a>.5).any():
        raise ValueError("check foreground mask, range and visible background")
    return np.clip(a,0,1)


def isolate(alpha, torso):
    """Keep the soft component at a verified torso pixel. Disjoint bystanders and lamps are excluded."""
    h,w=alpha.shape
    x,y=map(round,torso)
    a=_alpha(alpha,(w,h))
    _,labels=cv.connectedComponents(np.uint8(a>.42))
    if x<0 or y<0 or x>=w or y>=h or not labels[y,x]:
        raise ValueError("torso anchor misses the selected foreground")
    r=2*max(2,round(min(w,h)/120))+1
    keep=cv.dilate(np.uint8(labels==labels[y,x]),cv.getStructuringElement(cv.MORPH_ELLIPSE,(r,r)))
    return a*keep


def veil_curve(samples, reference, fps, strength=.58, cap=76):
    """Estimate additive BGR haze from matched dark-patch percentiles in one continuous shot.
    Use a clean patch from that same surface for the reference, never a whole-frame minimum.
    """
    dark=np.asarray(samples,dtype="f")
    base=np.asarray(reference,dtype="f")
    if (base.shape!=(3,) or dark.ndim!=2 or dark.shape[1]!=3 or not len(dark)
        or not np.isfinite(dark).all() or not np.isfinite(base).all()
        or not 0<=strength<=1 or not 0<=cap<=160 or not 0<fps<=1000
        or dark.min()<0 or dark.max()>255 or base.min()<0 or base.max()>255):
        raise ValueError("use matched 0..255 BGR statistics and bounded correction")
    windows=np.lib.stride_tricks.sliding_window_view(np.pad(dark,((1,1),(0,0)),mode="edge"),3,axis=0)
    stable=np.median(windows,axis=-1)
    return np.minimum(cap,np.maximum(0,smooth(stable,.026*fps)-base)*strength).astype("f")


def relight(img,alpha,veil=(0,0,0),lift=0,detail=.24):
    """Feather a bounded correction over an existing subject. SDR BGR24 only."""
    offset=np.asarray(veil,dtype="f")
    if (img.dtype!=np.uint8 or img.ndim!=3 or img.shape[2]!=3 or offset.shape!=(3,)
        or not np.isfinite(offset).all() or offset.min()<0 or offset.max()>160
        or not -24<=lift<=24 or not 0<=detail<=.8):
        raise ValueError("check BGR24, additive veil, midtone lift and detail gain")
    # Re-stretch a limited black level offset, retaining the upper shoulder.
    x=np.arange(256,dtype="f")[:,None]
    tone=np.clip((x-offset)/(255-offset),0,1)
    tone=tone*255+lift*np.sin(tone*np.pi)
    lut=np.uint8(np.clip(np.rint(tone),0,255))[:,None,:]
    graded=cv.LUT(img,lut)
    if detail>0:
        y=cv.cvtColor(graded,cv.COLOR_BGR2GRAY)
        low=cv.GaussianBlur(y,(5,5),1.)
        diff=cv.addWeighted(y,detail,low,-detail,128)
        ripple=cv.cvtColor(np.clip(diff,120,136),cv.COLOR_GRAY2BGR)
        graded=cv.addWeighted(graded,1,ripple,1,-128)
    scale=min(1.,720/max(img.shape[:2]))
    size=tuple(max(1,round(d*scale)) for d in img.shape[1::-1])
    mask=cv.GaussianBlur(_alpha(alpha,size),(0,0),1.6)
    return _mix(img,graded,mask)


def reveal(old,new,old_alpha,new_alpha,dt,center,head,clean=None,
           pre=.125,post=.36,tint=(243,174,255),gain=.88,*,
           next_head=None,protect=None,garment=None,shape="round",direction=1,backdrop_dim=.18):
    """Reveal the costume from the torso, switch the whole subject at dt=0, then open the stage.
    center=(x,y), head=(x,y,protect_radius) in image pixels, tint=BGR, dt in seconds.
    Inputs are independently aligned live pictures with isolated masks in the same geometry.
    """
    if old.shape!=new.shape or old.dtype!=np.uint8 or new.dtype!=np.uint8 or old.ndim!=3 or old.shape[2]!=3:
        raise ValueError("match BGR uint8 pictures first")
    if next_head is None:
        next_head=head
    if (min(pre,post,head[2],next_head[2])<=0 or not np.isfinite(
            [dt,pre,post,*head,*next_head,*center,gain]).all() or gain<0
            or shape not in ("round","heart","sweep") or direction not in (-1,1)
            or not 0<=backdrop_dim<=1):
        raise ValueError("check durations, protection, shape, direction and light")
    if dt<=-pre:
        return old.copy()
    if dt>=post:
        return new.copy()
    h,w=old.shape[:2]
    scale=min(1.,512/min(h,w),940/max(h,w))
    ww,hh=round(w*scale),round(h*scale)
    size=(ww,hh)
    a,b=[_alpha(m,size) for m in (old_alpha,new_alpha)]
    y,x=np.ogrid[:hh,:ww]
    x=x.astype("f")
    y=y.astype("f")
    cx,cy=np.asarray(center,dtype="f")*scale
    def outside(p):
        hx,hy,r=np.asarray(p,dtype="f")*scale
        return _ease((np.hypot((x-hx)*1.05,y-hy)-r)/max(.01,.45*r))
    face=np.minimum(outside(head),outside(next_head))
    def optional(m):
        if m is None:
            return None
        if m.ndim!=2:
            raise ValueError("use a single channel mask")
        v=cv.resize(m.astype("f"),size,interpolation=cv.INTER_LINEAR)
        if m.dtype==np.uint8 and m.max()>1:
            v/=255
        if not np.isfinite(v).all() or v.min()<0 or v.max()>1.001:
            raise ValueError("bad effect mask")
        return np.clip(v,0,1)
    protect=optional(protect)
    if protect is not None:
        face*=1-protect
    unit=max(.50,min(size)/360.)
    if dt<0:
        u=_ease(1+dt/pre)
        dx=x-cx
        dy=y-cy
        radius=u**1.48*min(size)*.49
        if shape=="heart":
            dy=dy+np.sqrt(.34*radius*abs(dx))-.24*radius
        dist=np.hypot(dx*1.1,dy)
        if shape=="sweep":
            dist+=.56*dx*direction+.16*dy
        front=dist-radius
        gate=a*b*face
        cloth=optional(garment)
        if cloth is not None:
            gate*=cloth
        else:
            _,hy,r=np.asarray(head,dtype="f")*scale
            gate*=_ease((y-hy-.50*r)/(.68*r))
        chosen=_ease((2*unit-front)/(5*unit))*gate*u
        shade=(1-backdrop_dim*u*face*(1-a)).astype("f")
        z=_mix(cv.multiply(old,cv.cvtColor(cv.resize(shade,(w,h)),cv.COLOR_GRAY2BGR),
                           dtype=cv.CV_8U),new,chosen)
        glow=gate*u
    else:
        m=(b>.5).astype("uint8")
        sdf=cv.distanceTransform(1-m,cv.DIST_L2,5)-cv.distanceTransform(m,cv.DIST_L2,5)
        u=dt/post
        # The zero contour hugs the silhouette first. The front then travels past all corners.
        front=sdf-(1.8*unit+unit*12*u+math.hypot(hh,ww)*u**2.36)
        if shape=="sweep":
            front-=.32*direction*(x-cx)*_ease(u/.38)*(1-_ease((u-.50)/.35))
        # Refracted secondary edge; keep the incoming actor entirely live after the hit.
        chosen=np.maximum(b,_ease((2.6*unit-front)/(5.2*unit)))
        chosen=np.maximum(chosen,1-outside(next_head))
        chosen=np.maximum(chosen,_ease((u-.33)/.62))
        if clean is None:
            # Inpaint only inside the outgoing matte. Prefer a tracked clean stage plate.
            tiny=(max(24,ww//4),max(24,hh//4))
            mask=cv.dilate(np.uint8(a>.06),np.ones((9,9),"uint8"))
            bg=cv.inpaint(cv.resize(old,tiny,interpolation=cv.INTER_AREA),
                          cv.resize(mask,tiny,interpolation=cv.INTER_NEAREST),4,cv.INPAINT_NS)
            clean=_mix(old,cv.resize(bg,(w,h)),cv.GaussianBlur(mask.astype("f"),(0,0),1.35))
        elif clean.shape!=old.shape or clean.dtype!=old.dtype:
            raise ValueError("clean stage plate has different geometry")
        z=_mix(clean,new,chosen)
        glow=_ease((sdf+unit)/(4*unit))*(1-_ease((u-.18)/.82))
    # Put the protected zone over both registered faces. Keep diffraction away from the eyes.
    beam=lambda center,width: np.exp(-np.minimum(24,((front/unit-center)/width)**2))
    v=glow*face*gain
    rim=(.81*beam(0,1.55)+.19*beam(0,4))*v
    ripple=np.sin(.032*x/unit+.055*y/unit-12*dt)
    band=(.54*beam(1.5,10)+.32*beam(11+2*ripple,1.3)+.17*beam(-7,2.3))*v
    light=np.clip(245*rim[...,None]+band[...,None]*np.float32(tint),0,255).astype("uint8")
    light=cv.resize(light,(w,h))
    return cv.add(z,cv.multiply(cv.bitwise_not(z),light,scale=1/255))
