"""Create a small original, rights-independent rehearsal with three views of the same moving prism."""
from argparse import Namespace
from functools import lru_cache
import json
import math
import subprocess as sp

import cv2 as cv
import numpy as np

import footage
from musicfit import write_wav
from verify_mix import tool

W,H=360,640
PI=math.pi
# BGR studio palettes. The same mesh, timing and camera are used for all three acts.
PALETTE=[((244,186,49),(254,84,128),(80,38,13)),
         ((99,68,254),(51,187,255),(29,19,67)),
         ((204,81,255),(245,192,119),(81,18,38))]


@lru_cache(maxsize=3)
def background(index):
    a,b,shade=map(np.float32,PALETTE[index])
    y,x=np.mgrid[:H,:W].astype("f")
    X=(x-W/2)/W
    Y=(y-H*.49)/W
    dist=np.hypot(X,Y)
    g=np.exp(-4.6*dist**2)
    glow=np.exp(-18*(Y-.49)**2-3*X**2)*.27
    beams=(.5+.5*np.cos(18*np.arctan2(Y,X)))**8
    img=np.float32([14,7,8])+g[...,None]*shade
    img+=(glow+.13*g+.1*g*beams)[...,None]*a
    img+=(.17*np.exp(-22*(Y+.49)**2-5*X**2))[...,None]*b
    img+=np.random.default_rng(49).normal(size=(H,W,1))*1.85
    return np.uint8(np.clip(img,0,255))


def star_shape(t):
    facets=16
    angles=np.arange(facets)*2*PI/facets-PI/2
    r=np.array([1.,.385,.675,.385]*4)
    ring=np.stack([np.cos(angles)*r,np.sin(angles)*r*1.08,np.zeros(facets)],1)
    layers=[ring,ring*.79+[0,0,.155],ring*.41+[0,0,.287]]
    pts=np.vstack(layers+[[.037,-.06,.40]])
    tip=len(pts)-1
    faces=[]
    for i in range(facets):
        j=(i+1)%facets
        faces.extend([(i,j,i+16),(i+16,j,j+16),(i+16,j+16,i+32),
                      (i+32,j+16,j+32),(i+32,j+32,tip)])
    x=.27*math.cos(t*2.74)
    y=.69*math.sin(t*2.16)
    z=t*1.08+.10*math.cos(t*PI*4)
    cx,cy,cz=np.cos([x,y,z])
    sx,sy,sz=np.sin([x,y,z])
    mat=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]])@np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]])@np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]])
    return pts@mat.T,np.int32(faces)


def artwork(index,t,mask=False):
    centre=np.array([W*.5+10*np.sin(t*PI),H*.49-13*np.cos(t*PI)])
    pulse=np.exp(-((t*2-round(t*2))/.117)**2)
    points,tri=star_shape(t)
    pixel=centre+(114+10*pulse)*points[:,:2]/(1-points[:,2:]*.22)
    verts=np.int32(np.round(pixel*8))
    if mask:
        alpha=np.zeros((H,W),"uint8")
        cv.fillPoly(alpha,[verts[:16]],255,cv.LINE_AA,shift=3)
        return alpha
    a,b,shade=map(np.float64,PALETTE[index])
    frame=background(index).copy()
    light=np.zeros_like(frame)
    centre_px=tuple(np.rint(centre).astype(int))
    for k in range(4):
        radius=137+12*k+round(pulse*7)
        phi=round(t*22)*(1 if k%2 else -1)+61*k
        for j in range(4):
            cv.ellipse(light,centre_px,(radius,radius),phi+j*90,0,68,tuple(a*(.5-.09*k)),1,cv.LINE_AA)
    for j in range(50):
        x,y=int((j*127+np.sin(t+j)*12)%W),int((j*181-12*t*(1.1+.41*np.sin(j)))%H)
        k=.44+.55*np.sin(j*4.51+5*t)
        if k>0:
            cv.circle(light,(x,y),1,tuple(b*k),-1,cv.LINE_AA)
    for j in range(3):
        cv.ellipse(light,(180,505+j*9),(120-16*j,13-j*2),0,0,360,
                   tuple(a*(.59-j*.17)),1,cv.LINE_AA)
    # Illuminated rails mark the beats, leaving the face of the gem unobstructed.
    for j in range(12):
        u=(t*2-j)%12
        cv.line(light,(65+j*20,585),(75+j*20,585),tuple(a*(.2+.78*np.exp(-u*3))),3,cv.LINE_AA)
    cv.drawContours(light,[verts[:16]//8],-1,tuple(a*.93),4,cv.LINE_AA)
    soft=cv.resize(cv.GaussianBlur(cv.resize(light,(120,213)),(0,0),2.4),(W,H))
    frame=cv.add(frame,cv.addWeighted(light,.95,soft,2.3,0))
    T=points[tri]
    normal=np.cross(T[:,1]-T[:,0],T[:,2]-T[:,0])
    normal/=np.linalg.norm(normal,axis=1)[:,None]
    ref=2*normal[:,2:3]*normal-[0,0,1]
    x,y,z=ref.T
    refl=.5+.5*np.cos(4.5*y+2.7*x+2*z+.83*t)
    blend=(a[None,:]*refl[:,None]+b[None,:]*(1-refl[:,None]))
    shine=np.exp(-((x+.38-.2*y)/.135)**2)+np.exp(-((y-.43)/.093)**2)
    rgb=np.clip(blend*(.40+.64*abs(z[:,None]))+14+shine[:,None]*165+24*pulse,0,255)
    for j in np.argsort(T[:,:,2].mean(1)):
        cv.fillConvexPoly(frame,verts[tri[j]],tuple(rgb[j]),cv.LINE_AA,3)
    for i in (0,16,32):
        cv.polylines(frame,[verts[i:i+16]],True,(235,234,255),1,cv.LINE_AA,3)
    u,v=pixel[np.argmax(pixel[:,0])].round().astype(int)
    for angle in (0,PI/2,PI/4,-PI/4):
        d=round((7+8*pulse)*(1.8 if angle==0 else 1))
        dx,dy=round(math.cos(angle)*d),round(math.sin(angle)*d)
        cv.line(frame,(u-dx,v-dy),(u+dx,v+dy),(247,252,255),1,cv.LINE_AA)
    for label,scale,y0,clr in [("B E A T M I X",.68,66,(240,240,248)),
                              (("I   /   ICE","II   /   SOLAR","III   /   ORCHID")[index],.39,97,tuple(a))]:
        width=cv.getTextSize(label,cv.FONT_HERSHEY_SIMPLEX,scale,1)[0][0]
        cv.putText(frame,label,((W-width)//2,y0),cv.FONT_HERSHEY_SIMPLEX,scale,clr,1,cv.LINE_AA)
    return frame


def source(path,i,fps,mask):
    cmd=[tool("ffmpeg"),"-v","error","-nostdin","-xerror","-f","rawvideo",
         "-pixel_format","gray" if mask else "bgr24","-s",f"{W}x{H}","-framerate",str(fps),
         "-i","-","-an","-c:v","libx264","-preset","veryfast","-crf","12","-pix_fmt","yuv420p",
         "-movflags","+faststart",str(path)]
    proc=sp.Popen(cmd,stdin=sp.PIPE)
    try:
        for n in range(round(fps*2.5)):
            img=artwork(i,2*i+n/fps-.2,mask)
            proc.stdin.write(img.tobytes())
    finally:
        try:
            proc.stdin.close()
        finally:
            status=proc.wait()
    if status:
        raise ValueError(f"could not generate {path.name}")


def score(path):
    sr=48000
    rng=np.random.default_rng(203)
    y=np.zeros((sr*6,2),"f")
    def add(t,sig,pan=0):
        n=round(t*sr)
        stop=min(len(y),n+len(sig))
        y[n:stop]+=sig[:stop-n,None]*np.sqrt([1-pan,1+pan])
    d=np.arange(sr)/sr
    for j in range(12):
        pitch=[110,110,130.813,98,87.307,87.307,110,98,110,130.813,110,110][j]
        env=np.minimum(1,d/.005)*np.exp(-d/.18)
        add(.5*j,.18*env*(np.sin(2*PI*d*pitch)+.35*np.sin(4*PI*d*pitch)))
        kick=.45*np.sin(2*PI*(53*d+2.3*(1-np.exp(-d/.017))))*np.exp(-d/.077)
        add(j*.5,kick)
        if j%2:
            add(j*.5,rng.normal(size=sr)*np.exp(-d/.028)*.104,.25)
        add(j*.5+.25,rng.normal(size=sr)*np.exp(-d/.013)*.041,-.26)
        for k,m in enumerate([2.,3.,4.,6.]):
            tone=np.sin(2*PI*d*m*pitch)+.27*np.sin(4.003*PI*d*m*pitch)
            add(j*.5+k*.125,tone*env*.083,(-1)**k*.39)
    write_wav(path,y,sr)


def generate(dest):
    """Regenerate the editable project without network requests or external footage."""
    assets=dest/"inputs"
    assets.mkdir()
    music=assets/"pulse.wav"
    score(music)
    videos=[]
    for j,fps in enumerate([30,60,30]):
        for mask in [False,True]:
            path=assets/(f"mask{j+1}.mp4" if mask else f"shot{j+1}.mp4")
            source(path,j,fps,mask)
            if not mask:
                videos.append(path)
    project=dest/"edit.json"
    footage.initialise(Namespace(out=project,beats=4,videos=videos,bpm=120,in_points=[.2]*3,
                              masks=[assets/f"mask{j+1}.mp4" for j in range(3)],
                              first_beat=0.,music_start=0.,size=f"{W}x{H}",mode="body",
                              music=music,punch=True))
    p=json.loads(project.read_text(encoding="utf-8"))
    for i,c in enumerate(p["clips"]):
        c.update(head=[.5,.12,.03],center=[.5,.49],
                 effect=["echo","glass","wings"][i],shape=["round","sweep","heart"][i],
                 gesture=["intro","prism","resolve"][i])
    p["ring"]=True
    p["tone_hz"]=220
    # The low-key set already reads as dark. Keep the last pose visible into the decay.
    p["ending"]["fade_start"]=p["frames"]-18
    project.write_text(json.dumps(p,indent=2)+"\n",encoding="utf-8")
    return project
