"""Controlled visual history probe. No live notebooks, actions or model training."""
import base64
import hashlib
import io
import numpy as np
from paired import OPTIONS, PROMPT, cosine

BRANCHES = [('off',0),('aligned',0)] + [('shuffled',s) for s in (5142,5143,5144)]
REPEATS = 6


def margin(a,b,refs):
    # Both orientations cancel any common preference for one reference photo.
    scores=[cosine(v,r) for v in (a,b) for r in refs]
    if None in scores: return None
    x,y,z,w=scores
    return round((x-y+w-z)/2,6)


def summary(rows):
    groups={}
    for r in rows:
        if r['round']==REPEATS:
            groups.setdefault(r['scene'],[]).append(r)
    valid=[g for g in groups.values() if len(g)==len(BRANCHES) and
           all(r['valid'] and r['active_margin'] is not None and r['slow_margin'] is not None for r in g)]
    if not valid: return dict(valid=0)
    def means(key):
        return [round(float(np.mean([r[key] for r in g if r['condition']==k])),6)
                for g in valid for k in ('off','aligned','shuffled')]
    def pack(key):
        matrix=np.array(means(key)).reshape(-1,3)
        return dict(zip(('off','aligned','shuffled'),matrix.mean(0).round(6).tolist()))
    values=np.array(means('active_margin')).reshape(-1,3)
    return dict(valid=len(valid),wins=int(((values[:,1]>values[:,0]) & (values[:,1]>values[:,2])).sum()),
                active=pack('active_margin'),slow=pack('slow_margin'),observe=pack('observe'))


class Study:
    def __init__(self,photos,mind,cfg,step):
        unique={hashlib.sha256(im.tobytes()).hexdigest():im for im in photos}
        self.photos=list(unique.values())[:10]
        if len(self.photos)<3: raise ValueError('Need three distinct photos')
        self.mind=mind
        self.cfg=dict(cfg,mode='talk',bridge='real',gain=.06,executive=True,share=False)
        self.next=0
        self.bank=[]
        self.thumbnail=''
        self.report=dict(protocol='history',source='photos',step=step,settings=self.cfg,
            photos=list(unique)[:10],rounds=len(self.photos)*len(BRANCHES)*REPEATS,
            samples=[],complete=False,summary=dict(valid=0),prepared=0,
            method='A and B start with the next two photos cyclically. Six common exposures. Higher margin means closer to own prior than opposite prior. Frame gain 0 or 0.02. Votes at exposure six only.')
    def fresh(self,name):
        return self.mind(name,np.zeros(3),'grey')

    def advance(self,engine):
        if len(self.bank)<len(self.photos):
            m=self.fresh('A')
            engine.step(m,[self.photos[len(self.bank)]],dict(self.cfg,frame=0),True,'')
            self.bank.append((m.signal,m.eye,m.bridge_info,m.delta))
            self.report=dict(self.report,prepared=len(self.bank))
            return
        i,j=divmod(len(self.report['samples']),len(BRANCHES)*REPEATS)
        branch,n=divmod(j,REPEATS)
        kind,seed=BRANCHES[branch]
        cfg=dict(self.cfg,frame=0 if kind=='off' else .02,feedback_control=kind,control_seed=seed)
        if not n:
            self.people=[self.fresh(k) for k in 'AB']
            self.refs=[self.bank[(i+k)%len(self.bank)][3] for k in (1,2)]
            self.valid=cosine(*self.refs) is not None and cosine(*self.refs)<.9999
            for m,ref in zip(self.people,self.refs):
                m.memory=ref.clone() if hasattr(ref,'clone') else ref.copy()
            buf=io.BytesIO()
            self.photos[i].save(buf,'JPEG')
            self.thumbnail=base64.b64encode(buf.getvalue()).decode()
        a,b=self.people
        for m in self.people: engine.repeat_view(m,self.bank[i][:3],cfg)
        image=cosine(a.delta,b.delta)
        self.valid=self.valid and image is not None and image>=.9999
        row=dict(scene=i+1,condition=kind,seed=seed,round=n+1,image_cos=image,
                 active_margin=margin(a.active,b.active,self.refs),
                 slow_margin=margin(a.memory,b.memory,self.refs),valid=self.valid)
        if n==REPEATS-1:
            row['votes']={m.name:engine.decide(m,OPTIONS,PROMPT) for m in self.people}
            row['observe']=sum(v['observe'] for v in row['votes'].values())/2
        rows=self.report['samples']+[row]
        self.report=dict(self.report,samples=rows,complete=len(rows)==self.report['rounds'],
                         summary=summary(rows) if n==REPEATS-1 else self.report['summary'])
