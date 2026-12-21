"""Small, deterministic overlays for edited stage footage. Images are BGR uint8.
All points are display pixels except for explicitly named source coordinates.
"""
from math import cos, sin, pi
import cv2 as cv
import numpy as np
from stagefx import _ease, _mix, project


def _plane(img):
    if img.dtype!=np.uint8 or img.ndim!=3 or img.shape[2]!=3:
        raise ValueError("expected BGR uint8")
    h,w=img.shape[:2]
    s=min(1.,432/min(w,h),900/max(w,h))
    sw,sh=round(s*w),round(s*h)
    y,x=np.ogrid[:sh,:sw]
    return (sw,sh),s,x.astype("f"),y.astype("f")


def _mask(a,size):
    if a.ndim!=2:
        raise ValueError("mask must be 2D")
    v=cv.resize(a.astype("f"),size,interpolation=cv.INTER_LINEAR)
    if a.dtype==np.uint8 and a.max()>1:
        v/=255
    if not np.isfinite(v).all() or v.min()<0 or v.max()>1.001:
        raise ValueError("mask must be normalized, or uint8")
    return np.clip(v,0,1)


def _screen(img,light):
    overlay=cv.resize(np.uint8(np.clip(light,0,255)),img.shape[1::-1])
    return cv.add(img,cv.multiply(cv.bitwise_not(img),overlay,scale=1/255))


def _beam(d,width):
    return np.exp(-np.minimum((d/width)**2,22))


def _tint(a,bgr):
    return np.asarray(a,dtype="f")[...,None]*np.float32(bgr)


def card(src,background,quad, *, alpha=None,radius=.052,phase=0.,tint=(255,190,240)):
    """Fit an intact shot in an animated glass surround. Quad is TL,TR,BR,BL on background.
    Return (final pixels, warped subject alpha or None, source-to-output matrix).
    Provide a real background without a second face. Compute corners once per native frame.
    """
    h,w=src.shape[:2]
    _plane(src)
    size,s,x,y=_plane(background)
    dest=background.shape[1::-1]
    q=np.float32(quad)
    if (q.shape!=(4,2) or not np.isfinite(q).all() or not cv.isContourConvex(q)
            or cv.contourArea(q,oriented=True)<32 or min(h,w)<2 or not 0<=radius<=.3):
        raise ValueError("check clockwise card corners, source and bevel")
    M=cv.getPerspectiveTransform(np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]),q)
    # An inverse homography gives a rounded, antialiased edge. Project masks with the same M.
    n=np.linalg.inv(M)@np.diag([1/s,1/s,1.])
    denom=n[2,0]*x+n[2,1]*y+n[2,2]
    good=np.abs(denom)>1e-6
    denom=np.where(good,denom,1)
    u=(n[0,0]*x+n[0,1]*y+n[0,2])/denom-(w-1)/2
    v=(n[1,0]*x+n[1,1]*y+n[1,2])/denom-(h-1)/2
    unit=min(w,h)/360
    r=radius*min(w,h)
    a,b=np.abs(u)-(w-1)/2+r,np.abs(v)-(h-1)/2+r
    d=(np.minimum(np.maximum(a,b),0)+np.hypot(np.maximum(a,0),np.maximum(b,0))-r)/unit
    d=np.where(good,d,2000)
    visible=_ease((-d+.5)/2)
    plate=cv.warpPerspective(src,M,dest,flags=cv.INTER_CUBIC,borderMode=cv.BORDER_REPLICATE)
    veil=_beam(d-10,17)
    bg=_mix(background,cv.convertScaleAbs(background,alpha=.6),veil)
    photo=_mix(bg,plate,visible)
    shimmer=.5+.5*np.cos((u*.6+v)/unit*.021-2*pi*phase)
    white=.7*_beam(d+.6,1.2)+.42*_beam(d-5.8,1.3)+.24*_beam(d+4.,1.)
    light=_tint(white,(255,253,255))+_tint(_beam(d-2,10)*(.23+.59*shimmer**5),tint)
    m=None
    if alpha is not None:
        m=cv.warpPerspective(_mask(alpha,(w,h)),M,dest,flags=cv.INTER_LINEAR)
        m*=cv.resize(np.float32(visible),dest)
    return _screen(photo,light),m,M


def trace_point(keys,t,matrix=None):
    """Strictly increasing (seconds, x, y) keys in a single camera. No crossing long hidden gestures."""
    k=np.asarray(keys,dtype=float)
    if k.ndim!=2 or k.shape[1]!=3 or len(k)<2 or not np.isfinite(k).all() or (np.diff(k[:,0])<=0).any():
        raise ValueError("supply ordered time,x,y keys for one visible gesture")
    if not k[0,0]<=t<=k[-1,0]:
        return None
    p=np.array([np.interp(t,k[:,0],k[:,i]) for i in (1,2)])
    if matrix is None:
        return p
    return project(matrix(t) if callable(matrix) else matrix,p)


def trail(img,keys,t,*,matrix=None,protect=None,tint=(233,165,255),life=.14,gain=.8):
    """Trace a leading star with a short tail. Each point uses the camera at its own time."""
    tip=trace_point(keys,t,matrix)
    if tip is None:
        return img.copy()
    if life<=0 or not 0<=gain<=3:
        raise ValueError("check trail duration and intensity")
    size,s,_,_=_plane(img)
    unit=max(.5,min(size)/360)
    canvas=np.zeros(size[::-1],"f")
    fade=_ease((t-keys[0][0])/(life*.5))*_ease((keys[-1][0]-t)/(life*.7))
    times=np.linspace(max(keys[0][0],t-life),t,20)
    xy=np.asarray([trace_point(keys,u,matrix) for u in times])*s
    if not np.isfinite(xy).all() or np.max(np.abs(xy))>1e6:
        raise ValueError("check projected hand coordinates")
    coords=np.rint(xy*16).astype("int32")
    for j in range(1,len(coords)):
        cv.line(canvas,tuple(coords[j-1]),tuple(coords[j]),float((j/len(coords))**1.8),
                max(1,round(unit)),cv.LINE_AA,4)
    u,v=tip*s
    a=np.arange(16)*pi/8
    r=unit*np.tile([1,.29,.165,.29],4)*(13+2*sin(26*t))
    verts=np.stack([u+np.cos(a)*r,v+np.sin(a)*r*1.3],1)
    cv.fillPoly(canvas,[np.int32(np.rint(16*verts))],1.3,shift=4)
    near=cv.GaussianBlur(canvas,(0,0),1.55*unit)
    halo=cv.GaussianBlur(canvas,(0,0),5.6*unit)
    g=_tint(canvas+near,(251,252,255))+_tint(2.3*halo+.31*near,tint)
    if protect is not None:
        g*=(1-_mask(protect,size))[...,None]
    return _screen(img,g*(gain*fade))


def _facets(size,center,unit,u,seed):
    """Deterministic shards with separate specular faces, foreshortening and fall."""
    sw,sh=size
    light=np.zeros((sh,sw),"f")
    rng=np.random.default_rng(seed)
    for j in range(37):
        phi=(j+rng.uniform(-.45,.45))*2*pi/37
        speed,depth,spin=rng.uniform(.64,1.35),rng.uniform(.4,1.),rng.uniform(-5.2,5.2)
        dist=unit*(rng.uniform(40,145)+speed*315*(u**.84))
        centre=np.float32([center[0]+dist*cos(phi),center[1]+dist*sin(phi)+u*u*unit*118])
        size0=unit*depth*(.85+.29*u)
        tilt=phi+spin*u
        along=np.float32([cos(tilt),sin(tilt)])*size0
        across=np.float32([-sin(tilt),cos(tilt)])*size0*max(.04,abs(cos(tilt+.72*j)))
        tail=centre-rng.uniform(12,31)*along
        outside=centre+rng.uniform(13,25)*along
        wing=centre+rng.uniform(12,34)*across
        inner=centre-rng.uniform(5,16)*across
        opacity=float(.15+.37*abs(cos(phi*2+u*spin*2))**6)
        pts=np.int32(np.rint(np.stack((tail,wing,outside,inner))*8))
        cv.fillConvexPoly(light,pts,opacity*.51,shift=3)
        cv.fillConvexPoly(light,pts[:3],opacity,shift=3)
        cv.polylines(light,[pts],True,.72+opacity,1,cv.LINE_AA,3)
        cv.line(light,tuple(pts[0]),tuple(pts[2]),opacity*1.4,1,cv.LINE_AA,3)
    return light


def accent(img,alpha,dt,center,*,kind="echo",tint=(255,166,230),protect=None,
           duration=.32,gain=.95,seed=71):
    """One beat behind the performer. dt and duration in seconds. Seed is constant for a cue."""
    if kind not in ("echo","heart","wings","glass") or not duration>0 or not 0<=gain<=3:
        raise ValueError("check cue kind, duration or gain")
    if not -.25*duration<dt<duration:
        return img.copy()
    size,s,x,y=_plane(img)
    sw,sh=size
    unit=max(.5,min(size)/360.)
    a=_mask(alpha,size)
    allowed=(1-a)
    if protect is not None:
        allowed*=1-_mask(protect,size)
    cx,cy=np.float32(center)*s
    x=(x-cx)/unit
    y=(y-cy)/unit
    u=max(0.,dt/duration)
    rise=_ease(1+dt/(duration*.25))
    sweep=1-(1-u)**2.4
    power=gain*rise*(1-_ease((u-.10)/.9))
    radius=np.hypot(x,y)
    if kind=="heart":
        r=85+52*rise+96*sweep
        front=np.hypot(x,y+np.sqrt(.34*r*abs(x))-.24*r)-r
        echo=front-11
    elif kind=="wings":
        front=np.full(size[::-1],999,"f")
        for j in range(6):
            ang=.13+j*.21+.065*sweep
            z=abs(x)*cos(ang)-y*sin(ang)
            v=abs(x)*sin(ang)+y*cos(ang)
            length=(132+24*sin(j*1.21)-j*4)*(.45+.55*rise+.34*sweep)
            f=(z-48)/length
            blade=(12+3*cos(j))*np.sin(np.clip(f,0.,1.) * pi).clip(0)**.76
            d=np.abs(abs(v+10*np.sin(4*f))-blade)
            front=np.minimum(front,np.where((f>=0)&(f<=1),d,999))
        echo=front-4
    elif kind=="echo":
        binary=np.uint8(a>.42)
        if not binary.any() or binary.all():
            raise ValueError("echo needs foreground and background")
        edge=cv.distanceTransform(1-binary,cv.DIST_L2,5)-cv.distanceTransform(binary,cv.DIST_L2,5)
        front=edge/unit-3-58*sweep
        echo=front-17
    else:
        # Fractures radiate from the gesture. Never sample a face into a flying fragment.
        phi=np.arctan2(y,x)
        delta=np.full(size[::-1],np.pi,"f")
        rng=np.random.default_rng(seed)
        for j in range(15):
            angle=2*pi*(j+rng.uniform(-.3,.3))/15
            delta=np.minimum(delta,np.abs((phi-angle+pi)%(2*pi)-pi))
        ring=radius-(19+290*sweep)
        front=np.minimum(abs(ring),delta*radius+np.maximum(0,-ring-90))
        echo=abs((radius*np.cos(delta)+8*np.sin(phi*9)-210*sweep+32)%68-34)
    beam=_beam(front,1.24)+.36*_beam(echo,1.07)
    fill=.47*_beam(front,7)+.23*_beam(front,20)+.16*_beam(echo,4)
    if kind=="glass":
        beam+=.39*_beam(radius-35-330*sweep,2.17)
        if dt>=0:
            shards=_facets(size,(cx,cy),unit,u,seed)
            beam+=shards*.85
            fill+=cv.GaussianBlur(shards,(0,0),unit*3.4)
    g=(_tint(beam,(253,248,255))+_tint(fill,tint))*(allowed*power)[...,None]
    dim=_mix(img,cv.convertScaleAbs(img,alpha=.66),allowed*min(1.,power))
    return _screen(dim,g)
