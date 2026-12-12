"""Small CPU landscape renderer. The panorama is periodic. The ground uses world coordinates."""
import math
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw

WIDTH = 1440
RAY = (np.arange(224, dtype=np.float32) - 112) / 115
DEPTH = 86 / np.arange(1, 113, dtype=np.float32)[:, None]
SIDE = DEPTH * RAY


def pine(d, x, y, h, color):
    d.line((x,y,x,y-h*.5), color, max(1,int(h*.045)))
    for i in range(4):
        w = h * (.09+i*.032)
        top = y-h+i*h*.16
        d.polygon([(x-w,top+h*.38),(x,top),(x+w,top+h*.38)],color)


@lru_cache(maxsize=1)
def horizon():
    rng = np.random.default_rng(42)
    y,x = np.mgrid[:112,:WIDTH]
    f = y[...,None]/100
    sky = (1-f)*[58,113,160] + f*[255,197,158]
    radius = np.hypot((x-80+WIDTH//2)%WIDTH-WIDTH//2,y-56)
    sky += np.exp(-radius[...,None]/50)*[136,80,30]
    sky[np.hypot((x-80)*.54,y-56)<11] = [255,250,195]
    im = Image.fromarray(sky.clip(0,255).astype('uint8'))
    d = ImageDraw.Draw(im)
    for _ in range(38):
        cx,cy = rng.integers([50,8],[WIDTH-50,64])
        for i in range(4):
            w = int(rng.integers(10,48))
            d.ellipse((cx-w,cy+i*2,cx+w,cy+i*2+3),'#ffdfbd')
    for layer,(base,amp,color) in enumerate([(77,29,'#94869b'),(90,19,'#656e88'),(105,8,'#385863')]):
        line = np.full(WIDTH,float(base))
        for n,scale in [(23,1),(57,.35),(140,.12),(400,.05)]:
            v = rng.uniform(-1,1,n)
            line += amp*scale*np.interp(np.arange(WIDTH)*n/WIDTH,np.arange(n+1),np.r_[v,v[0]])
        for i,h in enumerate(line):
            d.line((i,int(h),i,112),color)
            if layer==2 and rng.random()<.42:
                pine(d,i,h+3,int(rng.integers(5,16)),color)
    # A striped balloon and a distant watchtower mark different bearings.
    for cx,cy in [(360,35),(1035,48)]:
        for w,col in [(13,'#b44138'),(9,'#ffd582'),(5,'#df6040')]:
            d.polygon([(cx-w,cy),(cx+w,cy),(cx+3,cy+18),(cx-3,cy+18)],col)
            d.ellipse((cx-w,cy-14,cx+w,cy+10),col)
        d.rectangle((cx-2,cy+19,cx+2,cy+22),'#503841')
    for cx in (685,1260):
        d.polygon([(cx-11,110),(cx-5,57),(cx+5,57),(cx+11,110)],'#f9e3bc')
        for h in (70,87):
            d.rectangle((cx-7,h,cx+7,h+7),'#bd5144')
        d.rectangle((cx-6,50,cx+6,59),'#30394b')
        d.rectangle((cx-3,52,cx+3,57),'#ffe591')
        d.polygon([(cx-10,50),(cx,42),(cx+10,50)],'#a9493a')
    return np.asarray(im)


@lru_cache(maxsize=1)
def terrain():
    # A looping path, grassy islands and a river with two crossings.
    rng = np.random.default_rng(7)
    z,x = np.mgrid[-512:512,-512:512].astype('f')/24
    noise = rng.normal(0,1,x.shape).astype('f')
    waves = np.sin(x*1.9+z)+np.cos(z*2.7-x)+np.sin(z*12+x*9)*.3
    rgb = np.broadcast_to([116,148,91],x.shape+(3,)).astype('f').copy()
    rgb += waves[...,None]*[12,9,1]
    bank = np.abs(z-8-1.6*np.sin(x*.45))
    rgb[bank<2.1] = [184,166,110]
    path = (np.abs(np.hypot(x,z)-5.2)<.55)|(np.abs(x-1.3*np.sin(z*.6))<.52)
    rgb[path]=[202,168,113]
    water = bank<1.6
    rgb[water]=[61,124,145]
    rgb[water & (np.sin(z*32+x+waves*1.6)>.85)]=[119,176,178]
    bridge = (bank<2.35) & ((np.abs(x+1.25)<.8)|(np.abs(x-6)<.8))
    rgb[bridge]=[147,100,68]
    rgb[bridge & (np.cos(z*24)>.8)]=[89,65,56]
    rgb += noise[...,None]*7
    return rgb.clip(0,255).astype('uint8')


def landscape(pose):
    x,z,y=map(float,pose)
    y = float(y) % math.tau
    c,s=math.cos(y),math.sin(y)
    cols=np.floor((y+np.arctan(RAY))*(WIDTH/math.tau)).astype(int)%WIDTH
    ix=((x+c*SIDE+s*DEPTH)*24+512).astype(int)%1024
    iz=((z-s*SIDE+c*DEPTH)*24+512).astype(int)%1024
    im=Image.fromarray(np.vstack([horizon()[:,cols],terrain()[iz,ix]]))
    d=ImageDraw.Draw(im)
    # Nearby vegetation has parallax. It is decorative and never blocks a canvas.
    for X,Z,h in grove():
        u,v=c*(X-x)-s*(Z-z),s*(X-x)+c*(Z-z)
        if v<1 or v>32 or abs(u)>1.5*v: continue
        sx,sy=112+115*u/v,111+86/v
        size=min(130,h*115/v)
        d.ellipse((sx-size*.22,sy-2,sx+size*.28,sy+2),'#526c50')
        pine(d,sx,sy,size,'#224e47' if v<13 else '#39615b')
        pine(d,sx-size*.035,sy-size*.13,size*.81,'#397358')
    return im


@lru_cache(maxsize=1)
def grove():
    rng=np.random.default_rng(14)
    return [(r*math.sin(a),r*math.cos(a),rng.uniform(1.7,4.7))
            for r in (19,13,9) for a in rng.uniform(0,math.tau,12)
            if abs(r*math.cos(a)-8)>3]
