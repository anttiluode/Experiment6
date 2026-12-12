"""Explicit simulation sensors, motor skills and bounded conversation state."""
import math
import re
import numpy as np


def request(text):
    text = text.casefold().replace("’","'")
    if re.search(r"\b(stop|cancel|don't|never|do not)\b", text):
        return 'stop' if re.search(r'find|meet|search|seek|approach', text) else ''
    if re.search(r'\b(find|meet|locate|approach|look for|search for)\b.{0,45}\b(him|her|them|partner|explorer|peer|other|b|agent a)\b',text):
        return 'find'
    return ''


class Notebook:
    def __init__(self):
        self.private=[]
        self.contact=[]
        self.images=[]
        self.place=None
        self.pending=''
        self.reset_nav()

    def reset_nav(self):
        self.heading=None
        self.until=-1
        self.cue='No call'
        self.scan=0
        self.detour=0

    def note(self,line,public=False):
        entries=self.contact if public else self.private
        entries.append(line[:300])
        del entries[:-6]

    def echo(self,text):
        # Catch minor punctuation, spacing and spelling variants in automatic turns.
        from difflib import SequenceMatcher
        def compact(s):
            return ''.join(ch for ch in s.casefold() if ch.isalnum())
        candidate=compact(text)
        for line in self.private+self.contact:
            if not line.startswith(('My reply:','I said:','Partner said:')): continue
            prior=compact(line.partition(':')[2])
            if len(candidate)>=24 and SequenceMatcher(None,candidate,prior).ratio()>=.80:
                return True
        return False

    def observe(self,labels):
        if labels and (not self.images or self.images[-1]!=labels[0]):
            self.images=(self.images+[labels[0]])[-3:]

    def context(self,private,share):
        lines=(self.private if private else [])+self.contact
        if self.place: lines=lines+['Last meeting at my own local position '+str(self.place)]
        if share and self.images:
            lines=lines+['Recent fallible classifier guesses, oldest first: '+', '.join(self.images)]
        return '\n'.join(lines)


def hear(listener,speaker,step):
    dx,dz=speaker.pose[:2]-listener.pose[:2]
    angle=math.atan2(dx,dz)-listener.pose[2]
    sector=round(math.atan2(math.sin(angle),math.cos(angle))/(math.pi/8))
    book=listener.book
    book.heading=listener.pose[2]+sector*math.pi/8
    book.until=step+14
    book.cue=('ahead' if sector==0 else 'behind' if abs(sector)==8 else
              f'{abs(sector)*22.5:g}° '+('right' if sector>0 else 'left'))


def sight(room,pose):
    # The partner is appended last by the renderer. Occluding canvases win by depth.
    mask=np.asarray(room.frame(pose,ids=True))==len(room.objects)-1
    _,xs=np.nonzero(mask)
    if len(xs)<24: return None
    return (math.atan((float(xs.mean())-112)/115),len(xs))


def steer(m,seen,step,scores):
    book=m.book
    if seen:
        angle=seen[0]; cue='sprite'
    elif step<=book.until:
        angle=book.heading-m.pose[2]; cue='call'
    else:
        # Scan a full circle, then use own odometry to search near the gallery.
        book.scan+=1
        if book.scan<=27: return 3,'scan'
        x,z,y=m.pose
        angle=math.atan2(-x,-z)-y
        cue='search near home'
        if math.hypot(x,z)<2: book.scan=0
    if book.detour:
        book.detour-=1
        if book.detour>=4: return 3,'avoid'
        if np.isfinite(scores[1]): return 1,'avoid'
        return 3,'avoid'
    if math.cos(angle)<.976: return (3 if math.sin(angle)>0 else 4),cue
    for j in (1,5,6):
        if np.isfinite(scores[j]): return j,cue
    book.detour=9
    return 3,'avoid'
