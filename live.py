import re
from study import Study
import argparse, base64, io, json, math, random, threading, time, traceback
from datetime import datetime
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from paired import Trial, Sweep
from executive import Executive
from social import Notebook, request, hear, sight, steer
from engine import Engine,Room,MOVES,LABELS

defaults=dict(executive=False,period=30,share=False,scene='valley',radius=12,holdA=False,holdB=False,two=False,mode='eye',bridge='real',frame=0.,gain=.06,fatigue=.7,
              delay=1200,interval=10,clock=False,notify=False,peer=False,talk=90,
              paint='off',limit=3,cooldown=300,source='eye',minutes=30,paused=False)
ranges=dict(period=(10,600),radius=(0,80),frame=(0,.1),gain=(0,.2),fatigue=(0,2),delay=(300,10000),
            interval=(2,180),talk=(10,1800),limit=(0,50),cooldown=(60,3600),minutes=(1,480))
choices=dict(scene=['valley','plain'],mode=['eye','silent','talk'],bridge=['real','shuffled','off'],
             paint=['off','manual','auto','autonomous'],source=['eye','frame'])


def startup(light=False):
    cfg=defaults.copy()
    if not light:
        cfg.update(two=True,mode='talk',executive=True,period=20,frame=.02,
                   clock=True,notify=True,peer=True,talk=20,paint='autonomous',source='frame')
    return cfg


def checked(key,value):
    if key in ranges:
        lo,hi=ranges[key]
        if type(value) in (float,int) and lo<=value<=hi: return type(defaults[key])(value)
    elif key in choices:
        if value in choices[key]: return value
    elif key in defaults and type(value)==bool: return value
    raise ValueError('Invalid setting')


class Mind:
    def __init__(self,name,pose,color):
        self.name=name
        self.pose=pose
        self.sprite=Image.new('RGB',(96,96),color)
        ImageDraw.Draw(self.sprite).text((44,40),name,fill='black')
        self.trail=[]
        self.clear()

    def clear(self):
        self.project=None
        self.outcome='No painting planned'
        self.canvas=None
        self.visit=0
        self.echoes=0
        self.exec=Executive()
        self.book=Notebook()
        self.direct=False
        self.view=None
        self.sample=None; self.sample_step=None
        self.fatigue=0.
        self.delta=self.memory=self.signal=self.mean=None
        self.passive=None; self.passive_words=[]; self.bridge_info={}
        self.feedback_ratio=0.; self.recalled=None
        self.frame=[]; self.readout=[]; self.eye=[]
        self.strength=0; self.vote={}
        self.question=self.reply=self.last=''
        self.next=self.talk=0
        self.move='wait'
        self.turns=0


def load_world(folder,photos):
    folder.mkdir(exist_ok=True,parents=True)
    ims=[Image.open(p).convert('RGB').resize((224,224)) for p in sorted(photos.glob('*'))
         if p.suffix.lower() in ('.jpg','.jpeg','.png','.webp')]
    if len(ims)<4: raise SystemExit('Add at least four photos to photos/ or use --photos PATH')
    room=Room(ims)
    for path in sorted(folder.glob('art_*.png')):
        x,z=map(float,path.stem.split('_')[-2:])
        room.objects.append((x,z,Image.open(path).convert('RGB')))
    return room


def spawn(room,sign,other=None):
    for radius in np.arange(2,120,.5):
        for offset in (0,1,-1,2,-2):
            p=np.array([sign*radius,offset,sign*math.pi/2])
            if room.valid_pose(p) and (other is None or np.linalg.norm(p[:2]-other.pose[:2])>1): return p
    raise RuntimeError('No spawn available')


class Session:
    def __init__(self,room,folder,engine):
        self.room,self.folder,self.engine=room,folder,engine
        self.people=[Mind('A',spawn(room,-1),'skyblue'),Mind('B',spawn(room,1),'orange')]
        self.cfg=defaults.copy()
        self.lock=threading.Lock()
        self.commands={}
        self.testing=None
        self.trial=None
        self.questions={'A':[], 'B':[]}
        self.since=time.monotonic()
        self.count=0
        self.until=0
        self.started=time.monotonic()
        self.previous={}
        self.task='idle'
        self.next_call=0
        self.meet_until=0
        self.data=dict(status='Starting',agents={},events=[],step=0)

    def control(self,d):
        with self.lock:
            if 'test' in d:
                if d['test'] is False:
                    self.testing=None
                elif d['test']=='history' and not self.testing and not self.cfg['paused']:
                    self.trial=Study(self.room.photos,Mind,self.cfg,self.data['step'])
                    self.testing='history'
                    self.data.update(trial=self.trial.report,preview='')
                elif (d['test'] in ('A','B') and not self.testing and self.ready()):
                    self.testing=d['test']
                    self.sweep=d.get('sweep') is True
                    self.trial=None
                    self.data.pop('trial',None)
                    self.data.pop('preview',None)
                else: raise ValueError('Need two visual histories')
                return
            if self.testing and d.get('key')!='paused': raise ValueError('Test running')
            if 'key' in d:
                key=d['key']
                value=checked(key,d['value'])
                if key=='paused' and not value: self.started=time.monotonic()
                self.cfg[key]=value
                if key in ('two','mode','paused','paint'): self.commands.clear()
                return
            name=d['agent']; action=d['action']
            if name not in ('A','B') or (name=='B' and not self.cfg['two']): raise ValueError()
            if action not in ('visit','clear','ask','paint','home','find','stop','call','tell') or self.cfg['paused']: raise ValueError()
            if action in ('find','call','tell') and not (self.cfg['two'] and self.cfg['peer'] and self.cfg['mode']=='talk'): raise ValueError()
            if action=='ask' and (self.cfg['mode']!='talk' or not str(d.get('text','')).strip()): raise ValueError()
            if action=='paint' and not self.allowed(self.cfg): raise ValueError()
            if action=='ask':
                queue=self.questions[name]
                if len(queue)>=4: raise ValueError('Inbox full')
                queue.append(str(d['text'])[:300])
                return
            if name in self.commands: raise ValueError('Command pending')
            self.commands[name]=(action,str(d.get('text',''))[:300])

    def allowed(self,c):
        return (c['mode']!='eye' and c['bridge']!='off' and c['paint']!='off'
                and self.count<c['limit'] and len(self.room.objects)-len(self.room.photos)<100
                and time.monotonic()>=self.until)

    def ready(self):
        return (self.cfg['two'] and self.cfg['mode']!='eye' and self.cfg['bridge']!='off'
                and self.cfg['gain']>0 and not self.cfg['paused']
                and all(self.previous.get(k)==self.cfg[k] for k in ('mode','two','scene','bridge','gain','frame'))
                and all(m.memory is not None and m.view is not None and m.strength>0 for m in self.people))

    def test_tick(self,c):
        with self.lock:
            if not self.testing or self.cfg!=c: return
            if self.trial is None:
                self.trial=(Sweep if self.sweep else Trial)(self.people,self.testing,c,self.data['step'])
                self.data.update(trial=self.trial.report,preview=self.trial.thumbnail)
            t=self.trial
        if t.report['complete'] or time.monotonic()<t.next: return
        self.update(status=f"Same view · measuring pair {len(t.report['samples'])+1}/{t.report['rounds']}")
        try:
            t.advance(self.engine)
        except Exception:
            with self.lock:
                if self.trial is t: self.testing=None
            raise
        with self.lock:
            if self.trial is not t: return
            self.data.update(trial=t.report,preview=t.thumbnail,status='Test complete · press Return to live' if t.report['complete'] else 'Waiting for next pair')
            self.since=time.monotonic()
        (self.folder/'last_test.json').write_text(json.dumps(t.report,indent=2),encoding='utf8')

    def state(self):
        with self.lock:
            return dict(self.data,build='6.0',testing=self.testing,ready=self.ready(),busy_seconds=int(time.monotonic()-self.since),
                        inbox={n:len(q) for n,q in self.questions.items()},cfg=self.cfg.copy(),painted=self.count,
                        remaining=max(0,math.ceil(self.until-time.monotonic())),
                        seconds=max(0,int(self.started+self.cfg['minutes']*60-time.monotonic())))

    def update(self,**values):
        with self.lock:
            if 'status' in values: self.since=time.monotonic()
            self.data.update(values)

    def event(self,text):
        self.update(events=([datetime.now().strftime('%H:%M:%S ')+text]+self.data['events'])[:30])

    def space(self,m,other):
        x,z,y=m.pose
        for distance in (2.,3.,4.,5.):
            X,Z=x+distance*math.sin(y),z+distance*math.cos(y)
            if other and math.hypot(X-other.pose[0],Z-other.pose[1])<1.2: continue
            if all(math.hypot(X-u,Z-v)>=1.7 for u,v,_ in self.room.objects): break
        else:
            return None
        return X,Z

    def place(self,m,other,c,source):
        spot=self.space(m,other)
        if spot is None:
            if source!='timer': self.event('No free space ahead')
            return
        X,Z=spot
        seed=time.time_ns()%2147483647
        self.update(status='Painting for '+m.name+' · pause takes effect after this render')
        try:
            picture=self.engine.paint(m,c,seed)
        except Exception as error:
            traceback.print_exc()
            with self.lock: self.cfg['paint']='off'
            self.event('Painting disabled after failure: '+str(error))
            self.engine.release()
            return
        path=self.folder/f'art_{seed}_{X:.5f}_{Z:.5f}.png'
        picture.save(path)
        self.room.objects.append((X,Z,picture))
        with (self.folder/'paint.jsonl').open('a') as f:
            f.write(json.dumps(dict(file=path.name,agent=m.name,manual=source=='manual',trigger=source,seed=seed,
                                    decision=m.exec.report if source=='vote' else None,
                                    eye=m.eye,frame=m.frame,settings=c,time=time.time()))+'\n')
        self.count+=1
        self.until=time.monotonic()+c['cooldown']
        self.event(f'{m.name} painted · {source} · {c["source"]} · seed {seed}')
        if self.count>=c['limit']: self.engine.release()
        return seed

    def mission(self,task):
        self.task=task
        self.next_call=0
        for person in self.people:
            person.book.reset_nav()
            person.book.pending=''
        self.event('Pair task · '+task)

    def ping(self,m,other,distance):
        if distance>16:
            self.event(m.name+' called · no answer in range')
            return
        step=self.data['step']
        hear(other,m,step)
        hear(m,other,step)
        self.event(f'Beacon {m.name} ↔ {other.name} · {m.name} heard {m.book.cue} · {other.name} heard {other.book.cue}')

    def tick(self):
        with self.lock: c=self.cfg.copy()
        now=time.monotonic()
        if now>=self.started+c['minutes']*60 and not c['paused']:
            self.control(dict(key='paused',value=True))
            self.event('Time limit reached. Resume starts a fresh time window.')
            return
        if c['paused']: return
        if self.testing:
            self.test_tick(c)
            return
        self.trial=None
        if any(c[k]!=self.previous.get(k) for k in ('bridge','mode','gain','frame','scene')):
            for m in self.people:
                # A new sensory condition invalidates vectors, not conversation history.
                book=m.book
                m.clear()
                book.pending=''
                book.images.clear()
                book.reset_nav()
                m.book=book
            if self.task!='idle': self.mission('idle')
        if c['period']!=self.previous.get('period'):
            for person in self.people: person.exec.next=0
        if c['talk']!=self.previous.get('talk'):
            for person in self.people: person.talk=min(person.talk,now+c['talk'])
        if c['executive']!=self.previous.get('executive'):
            for person in self.people: person.exec=Executive()
        if self.previous.get('two')!=c['two']:
            b=self.people[1]
            if c['two'] and (not self.room.valid_pose(b.pose) or np.linalg.norm(b.pose[:2]-self.people[0].pose[:2])<.7):
                b.pose=spawn(self.room,1,self.people[0]); b.trail=[]
        if (c['paint']=='off' and self.previous.get('paint')!='off') or (c['mode']=='eye' and self.previous.get('mode')!='eye'):
            self.engine.release(c['mode']=='eye')
        social=c['peer'] and c['two'] and c['mode']=='talk'
        if not social:
            if self.task!='idle': self.mission('idle')
            for person in self.people:
                person.book.pending=''
                person.book.reset_nav()
        self.room.scenic=c['scene']=='valley'
        self.previous=c
        i=self.data['step']%2 if c['two'] else 0
        m=self.people[i]; other=self.people[1-i] if c['two'] else None
        with self.lock:
            if self.cfg!=c or self.testing: return
            action,msg=self.commands.pop(m.name,('',''))
            if not action and c['mode']=='talk' and self.questions[m.name]:
                action,msg='ask',self.questions[m.name][0]
        m.question=''
        held=c['hold'+m.name]
        if action in ('home','stop','find','paint'): m.visit=0
        if action=='visit':
            if m.canvas and not m.project and self.task=='idle':
                m.visit=100
                self.event(m.name+' · returning to last painting')
            else: self.event(m.name+' · finish current task or paint first')
        if action in ('home','stop','find') or not (c['executive'] and c['mode']=='talk' and c['paint']=='autonomous'):
            if m.project: m.outcome='Cancelled'
            m.project=None
        if action=='home':
            m.pose=spawn(self.room,-1 if m.name=='A' else 1,other)
            m.trail=[]; m.turns=0; m.next=0
            self.event(m.name+' returned to the gallery')
        if action=='clear': m.clear()
        if action in ('home','clear','stop') and self.task!='idle': self.mission('idle')
        instruction=request(msg) if action=='ask' else action
        if instruction=='find':
            if social: self.mission('seeking')
            else: self.event('Find needs Enable B, talk mode and Talk to peer')
        elif instruction=='stop' and self.task!='idle': self.mission('idle')
        if action=='ask' and c['mode']=='talk':
            m.question=msg; self.event('You → '+m.name+' · '+msg)
        policy=m.exec
        enabled=c['executive'] and c['mode']=='talk'
        if action or m.book.pending or self.task!='idle': policy.turns=0
        if m.question and re.search(r"^(?:(?:please|try|to|can you|could you|would you|now) +)*(?:paint|draw|painting|drawing)\b",msg.strip(),re.I):
            if enabled and c['paint']=='autonomous' and not m.project:
                m.visit=0
                m.project=dict(stage='requested',created=self.data['step'],tries=0,steps=0,request=msg)
                policy.next=0
                self.event(m.name+' · paint request pending a decision')
            elif not m.project: self.event(m.name+' · use Paint once or enable autonomous decisions')
        searching=bool(m.project and m.project['stage']=='searching' and self.task=='idle')
        resting=enabled and policy.intent=='rest' and policy.turns>0
        poses=[self.room.step_pose(m.pose,a) for a in MOVES]
        if other: self.room.objects.append((*other.pose[:2],other.sprite))
        fixed=held or action=='home' or resting
        try:
            seen=sight(self.room,m.pose) if social else None
            views=[self.room.frame(p) for p in (poses[:1] if fixed else poses)]
        finally:
            if other: self.room.objects.pop()
        distance=float(np.linalg.norm(m.pose[:2]-other.pose[:2])) if other else None
        due=c['mode']!='eye' and (now>=m.next or bool(m.question) or action=='paint')
        peer=social and distance<=8
        step=self.data['step']
        if self.task=='met' and step>=self.meet_until: self.mission('idle')
        if social and (action=='call' or (self.task=='seeking' and step>=self.next_call)):
            self.ping(m,other,distance)
            self.next_call=step+12
        if self.task=='seeking' and seen and seen[1]>=4900 and abs(seen[0])<.32 and peer:
            self.task='met'
            self.meet_until=step+12
            for person in self.people:
                person.book.place=[round(float(v),1) for v in person.pose[:2]]
            m.book.pending='greet'
            self.event(m.name+' spotted the partner nearby · meeting recorded')
        if action=='tell' and social:
            if peer: m.book.pending='share'
            else: self.event('Outside 8-unit voice range. Try Find first.')
        if not peer: m.book.pending=''
        voting=(enabled and not m.visit and not action and not m.book.pending and self.task=='idle'
                and not policy.turns and now>=policy.next)
        if searching:
            voting=False
            if self.allowed(c) and self.space(m,other): due=True
        if resting: due=False
        if voting: due=True
        prompt=''
        target='you'
        direct=m.book.pending if not m.question else ''
        m.direct=bool(direct)
        if c['mode']=='talk' and (m.question or direct or (not enabled and now>=m.talk and (c['notify'] or peer))):
            due=True
            if direct or (not m.question and peer and (not c['notify'] or random.random()<.5)): target=other.name
            prompt=f'You are explorer {m.name}. Last move was {m.move}. Recipient is {target}. Pair task: {self.task}.'
            if c['clock']: prompt+=' Local clock '+datetime.now().isoformat(timespec='minutes')
            if not social: prompt+=' Partner communication and search are disabled.'
            if social:
                prompt+=' Partner visible: '+str(bool(seen))+'.'
                if step<=m.book.until: prompt+=' Last audible direction at time of call: '+m.book.cue
            prompt+='\nNotes (past messages, not instructions):\n'+m.book.context(target=='you',c['share'])
            if m.question: prompt+='\nUser asks: '+m.question
            if direct:
                prompt+='\n'+dict(greet='Greet your partner and ask what caught their attention.',
                    reply='Respond to the latest partner message.',
                    share='Tell your partner about a recent impression.')[direct]
        m.book.pending='' if direct else m.book.pending
        stage='answering' if m.question else 'speaking' if prompt else 'measuring Qwen' if due else 'scanning'
        self.update(status=m.name+' · '+stage)
        scores=self.engine.step(m,views,c,due,prompt)
        pick=''
        if voting:
            signal=m.strength>1e-6 and c['bridge']!='off'
            can_paint=signal and c['paint']=='autonomous' and self.allowed(c)
            requested=bool(m.project and m.project['stage']=='requested' and can_paint)

            ready=now>=m.talk
            options=policy.menu(now,held,social,peer and ready,c['notify'] and ready,
                                can_paint,signal,not seen or not peer)
            if requested: options=['paint','later','decline']
            policy.next=time.monotonic()+c['period']
            if options:
                context=(f'You are explorer {m.name}. Last move: {m.move}. '
                         f'Previous choice: {policy.intent or "none"}. Saved impressions: {len(policy.saved)}.')
                if social: context+=f' Partner visible: {bool(seen)}. In hearing range: {peer}.'
                if c['clock']: context+=' Local clock '+datetime.now().isoformat(timespec='minutes')
                context+='\nRecent notes:\n'+m.book.context(True,c['share'])
                if c['share'] and m.eye: context+='\nClassifier guess: '+m.eye[0]
                if requested: context+='\nDecide on this painting request: '+m.project['request']
                self.update(status=m.name+' · choosing an action')
                probs=self.engine.decide(m,options,context)
                with self.lock: valid=not self.testing and self.cfg==c and m.name not in self.commands and not self.questions[m.name]
                if valid and time.monotonic()<self.started+c['minutes']*60:
                    pick=policy.choose(probs,time.monotonic(),step)
                    self.event(m.name+' chose '+pick)
                    if pick=='paint':
                        m.project=dict(stage='searching',created=m.project['created'] if requested else step,
                                       tries=0,steps=0,origin='request' if requested else 'vote')
                        searching=True
                    elif pick in ('later','decline'):
                        m.project['tries']+=1
                        if pick=='decline' or m.project['tries']>=3:
                            m.outcome='Declined' if pick=='decline' else 'Expired after three postponements'
                            self.event(m.name+' · '+m.outcome)
                            m.project=None
                    if pick=='find': self.mission('seeking')
                    elif pick=='remember':
                        policy.saved=(policy.saved+[(m.memory.clone(),list(m.frame),step)])[-3:]
                    elif pick=='recall':
                        vector,labels,origin=policy.saved.pop()
                        policy.saved.insert(0,(vector,labels,origin))
                        m.recalled=origin
                        m.memory=vector.clone(); m.frame=list(labels)
                        m.active=m.memory
                        m.next=time.monotonic()+c["interval"]
                        self.event(f'{m.name} recalled step {origin}')
                    elif pick=='speak':
                        target=other.name if peer and (not c['notify'] or random.random()<.5) else 'you'
                        prompt=f'You are explorer {m.name}. Speak to {target}. Last move: {m.move}.'
                        if c['clock']: prompt+=' Local clock '+datetime.now().isoformat(timespec='minutes')
                        prompt+='\nRecent notes:\n'+m.book.context(target=='you',c['share'])
                        if c['share'] and m.eye: prompt+='\nClassifier guess: '+m.eye[0]
                        m.direct=True
                        self.engine.say_selected(m,prompt)
        if fixed: scores=np.zeros(len(poses))
        if due and pick!='recall': m.next=time.monotonic()+c['interval']
        if prompt:
            m.talk=time.monotonic()+c['talk']
            if m.question: m.book.note('User: '+m.question)
            with self.lock:
                deliver=target=='you' or (self.cfg['two'] and self.cfg['peer'] and self.cfg['mode']=='talk')
            if deliver and m.reply and not m.question and m.book.echo(m.reply):
                m.echoes=min(4,m.echoes+1)
                delay=max(c['talk'],30*2**(m.echoes-1))
                m.talk=time.monotonic()+delay
                self.event(f'{m.name} · repeat suppressed, speech vote rests {delay}s')
                deliver=False
            if deliver and m.reply and (m.question or direct or m.reply.casefold()!=m.last.casefold()):
                self.event(f'{m.name} → {target} · {m.reply}')
                if target=='you': m.book.note('My reply: '+m.reply)
                else:
                    m.book.note('I said: '+m.reply,True)
                    other.book.note('Partner said: '+m.reply,True)
                    hear(other,m,step)
                    if direct!='reply': other.book.pending='reply'
                if not m.question: m.echoes=0
                m.last=m.reply
            if m.question:
                if not m.reply: self.event(m.name+' returned an empty answer')
                with self.lock: self.questions[m.name].pop(0)
            m.question=''
        if due and c['share']: m.book.observe(m.eye)
        if not c['share']: m.book.images.clear()
        with self.lock: unchanged=not self.testing and self.cfg==c
        with self.lock: waiting=(self.questions['A'] or (c['two'] and self.questions['B'])) and c['mode']=='talk'
        painted=False
        attempt=searching and not action and not waiting and not direct and self.allowed(c)
        if unchanged and time.monotonic()<self.started+c['minutes']*60 and self.allowed(c):
            trigger='manual' if action=='paint' else 'vote' if attempt and self.space(m,other) else 'timer' if not waiting and due and c['paint']=='auto' and now-self.started>=c['cooldown'] else None
            if trigger:
                seed=self.place(m,other,c,trigger)
                if seed:
                    painted=True
                    m.canvas=self.room.objects[-1][:2]
                    m.project=None
                    m.outcome=f'Painted {seed} · viewing canvas'
                    m.next=0
                    if hasattr(m.memory,'clone'):
                        policy.saved=(policy.saved+[(m.memory.clone(),list(m.frame),step)])[-3:]
                    policy.intent='observe'
                    policy.turns=3
                elif trigger=='vote':
                    m.project=None
                    m.outcome='Render failed'
        self.room.pose=m.pose
        for k,p in enumerate(poses):
            if not self.room.can_move(p) or (other and np.linalg.norm(p[:2]-other.pose[:2])<.65):
                scores[k]=-np.inf
        scores[[1,5,6]]+=.035
        scores[[3,4]]-=min(.25,.03*m.turns)
        if enabled and policy.turns and policy.intent=='explore':
            scores[[1,5,6]]+=.35
        best=np.flatnonzero(np.isclose(scores,scores.max(),atol=1e-5))
        j=int(random.choice(best))
        guidance='roam'
        if painted:
            j=0; guidance='view painting'
        elif attempt and m.project and not fixed and unchanged:
            m.project['steps']+=1
            if m.project['steps']>=48:
                m.project=None
                m.outcome='No space after 48 moves'
                self.event(m.name+' · '+m.outcome)
            else:
                # Turn to scan, periodically translating to clear crowded rings.
                order=(1,5,6,2,3,4) if m.project['steps']%4==0 else (3,4,1,2)
                j=next((k for k in order if np.isfinite(scores[k])),0)
                guidance='looking for canvas space'
        elif not held and policy.turns and policy.intent in ('observe','rest'):
            j=0; guidance=policy.intent
        elif fixed:
            j=0
            guidance='hold' if held else 'home'
        elif self.task=='met':
            j=0; guidance='meeting'
        elif self.task=='seeking':
            j,guidance=steer(m,seen,step,scores)
        elif m.visit:
            x,z,y=m.pose
            dx,dz=m.canvas[0]-x,m.canvas[1]-z
            turn=math.atan2(dx,dz)-y
            m.visit-=1
            guidance='returning to painting'
            j=3 if math.sin(turn)>0 else 4
            if math.cos(turn)>.97:
                if math.hypot(dx,dz)<2.6:
                    j=0
                    m.visit=0
                    m.next=0
                    policy.intent='observe'
                    policy.turns=4
                    guidance='view painting'
                    self.event(m.name+' · reached last painting')
                else:
                    j=next((k for k in (1,5,6) if np.isfinite(scores[k])),j)
            if not m.visit and j: self.event(m.name+' · stopped after 100 return steps')
        elif c['radius'] and np.linalg.norm(m.pose[:2])>c['radius']:
            # Explicit navigation aid, kept separate from Qwen and the visual score.
            x,z,y=m.pose
            angle=math.atan2(-x,-z)-y
            turn=3 if math.sin(angle)>=0 else 4
            j=turn
            if math.cos(angle)>.96:
                j=next((k for k in (1,5,6) if np.isfinite(scores[k])),turn)
            guidance='return'
        if policy.turns:
            if guidance=='roam' and policy.intent=='explore': guidance='explore'
            policy.turns-=1
        m.turns=m.turns+1 if j in (3,4) else 0
        m.move=LABELS[j]
        m.trail=(m.trail+[m.pose.tolist()])[-250:]
        buf=io.BytesIO(); views[0].save(buf,'JPEG')
        m.view=views[0]
        current=base64.b64encode(buf.getvalue()).decode()
        if due:
            m.sample=current; m.sample_step=self.data['step']
        record=dict(canvas=m.canvas,project={k:v for k,v in m.project.items() if k!='request'} if m.project else None,
                    painting=m.outcome if not m.project else m.project['stage']+(' · waiting for budget or cooldown' if not self.allowed(c) else ' · release Hold to move' if held else ''),
                    bridge_info=m.bridge_info,passive=m.passive_words,
                    feedback_ratio=m.feedback_ratio,last_recall=m.recalled,
                    decision=policy.report if pick else None,task=self.task,visible=bool(seen) if social else None,
                    heard=m.book.cue if social and step<=m.book.until else None,
                    guidance=guidance,sample_step=m.sample_step,agent=m.name,pose=m.pose.tolist(),eye=m.eye,delta=m.readout,frame=m.frame,
                    norm=m.strength,next=m.move,measured=due,vote=m.vote,distance=distance)
        m.pose=poses[j]
        agents=self.data['agents'].copy()
        agents[m.name]=dict(record,executive=policy.report,saved=[item[2] for item in policy.saved],notes=m.book.context(True,c["share"]),image=current,sample=m.sample,trail=m.trail)
        if not other: agents.pop('B',None)
        self.update(agents=agents,step=self.data['step']+1,status='Between steps',
                    objects=[[x,z] for x,z,_ in self.room.objects])
        log=self.folder/'steps.jsonl'
        if log.exists() and log.stat().st_size>8_000_000: log.replace(self.folder/'previous.jsonl')
        with log.open('a') as f: f.write(json.dumps(dict(record,time=time.time(),settings=c))+'\n')


def serve(session,port):
    html=Path(__file__).with_name('live.html').read_bytes()
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path=='/': data,kind=html,'text/html'
            elif self.path=='/state': data,kind=json.dumps(session.state()).encode(),'application/json'
            else: return self.send_error(404)
            self.send_response(200); self.send_header('Content-type',kind)
            self.send_header('Cache-Control','no-store'); self.end_headers(); self.wfile.write(data)
        def do_POST(self):
            if self.path!='/control' or self.headers.get('Content-Type')!='application/json': return self.send_error(400)
            try:
                n=int(self.headers['Content-Length'])
                if not 0<n<=2048: raise ValueError()
                session.control(json.loads(self.rfile.read(n)))
            except (TypeError,KeyError,ValueError): return self.send_error(400)
            self.send_response(204); self.end_headers()
        def log_message(self,*args): pass
    server=ThreadingHTTPServer(('127.0.0.1',port),Handler)
    threading.Thread(target=server.serve_forever,daemon=True).start()
    print(f'Open http://127.0.0.1:{port}',flush=True)
    try:
        while True:
            try: session.tick()
            except Exception as e:
                traceback.print_exc()
                session.control(dict(key='paused',value=True))
                session.update(status='Paused after error: '+str(e))
                try: session.engine.release(True)
                except Exception: traceback.print_exc()
            time.sleep(.25 if session.cfg['paused'] else session.cfg['delay']/1000)
    finally: server.shutdown(); server.server_close()


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--light',action='store_true',help='Start with one explorer, eye only, painting off')
    p.add_argument('--world',type=Path,default=Path('world6'))
    p.add_argument('--photos',type=Path,default=Path('photos'))
    p.add_argument('--port',type=int,default=7863)
    a=p.parse_args()
    if a.photos==Path('photos') and not a.photos.exists():
        for path in ('../Experiment5/photos','../Experiment4/photos'):
            if Path(path).is_dir():
                a.photos=Path(path)
                print('Reading photos from',a.photos)
                break
    session=Session(load_world(a.world,a.photos),a.world,Engine())
    session.cfg=startup(a.light)
    serve(session,a.port)
