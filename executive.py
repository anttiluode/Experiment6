"""Per-explorer policy. Qwen supplies the evidence. Python enforces permissions."""
import math

ACTIONS = {
    'observe': 'Stay here and examine this view.',
    'explore': 'Move to see something different.',
    'speak': 'Send one message.',
    'paint': 'Create a picture from this impression.',
    'remember': 'Keep this impression for later.',
    'recall': 'Bring a saved impression back.',
    'find': 'Search for the other explorer.',
    'rest': 'Take a short break.',
}
ACTIONS.update(later='Postpone painting and reconsider later.',decline='Decline this request.')
MENU=tuple(k for k in ACTIONS if k not in ('later','decline'))
# Extra recovery time, in seconds, independent of visual fatigue and render limits.
RECOVERY = dict(observe=15, explore=15, speak=40, paint=120, remember=60,
                recall=60, find=180, rest=45,later=20,decline=20)


class Executive:
    def __init__(self):
        self.baselines = {}
        self.last = {}
        self.saved = []
        self.next = 0
        self.intent = ''
        self.turns = 0
        self.report = {}

    def menu(self, now, held, social, peer, notify, paint, signal, can_find):
        available = dict(observe=True, explore=not held, speak=peer or notify,
                         paint=paint, remember=signal, recall=bool(self.saved),
                         find=social and not held and can_find, rest=True)
        return [k for k in MENU if available[k] and now-self.last.get(k,-1e9)>=RECOVERY[k]*.2]

    def choose(self, probs, now, step):
        # Compare only identical ballots, to avoid rewarding changes of menu size.
        key = tuple(probs)
        previous = self.baselines.setdefault(key,dict(probs))
        rows = {}
        for k,p in probs.items():
            base=previous[k]
            fatigue=math.exp(-max(0,now-self.last.get(k,-1e9))/RECOVERY[k])
            lift=math.log((p+1e-6)/(base+1e-6))
            score=lift+.25*math.log(p+1e-6)-1.5*fatigue
            rows[k]=dict(p=p,base=base,fatigue=fatigue,score=score)
            previous[k]=.85*base+.15*p
        winner=max(rows,key=lambda k:rows[k]['score'])
        self.report=dict(step=step,choice=winner,rows=rows)
        self.last[winner]=now
        self.intent=winner
        self.turns={'observe':3,'rest':3,'explore':4}.get(winner,0)
        return winner
