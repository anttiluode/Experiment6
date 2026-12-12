"""One sequential worker. Only session state and images cross between explorers."""
import math
from contextlib import contextmanager
import numpy as np
from PIL import Image, ImageDraw

class Room:
    def __init__(self, photos):
        self.scenic = False
        self.photos = photos
        n = len(photos)
        self.objects = [
            (3.4 * math.sin(i * 2 * math.pi / n), 3.4 * math.cos(i * 2 * math.pi / n), p)
            for i, p in enumerate(photos)
        ]
        self.pose = np.zeros(3)

    @staticmethod
    def step_pose(pose, a):
        x, z, y = float(pose[0]), float(pose[1]), float(pose[2])
        y += float(a[1]) * 0.24
        x += math.sin(y) * float(a[0]) * 0.28
        z += math.cos(y) * float(a[0]) * 0.28
        return np.array([x, z, y])

    def valid_pose(self, pose):
        x,z=pose[:2]
        return all((x-X)**2+(z-Z)**2 >= .85**2 for X,Z,_ in self.objects)

    def can_move(self, candidate):
        # Permit escape from legacy overlapping canvases, but never deepen overlap.
        for X,Z,_ in self.objects:
            old=(self.pose[0]-X)**2+(self.pose[1]-Z)**2
            new=(candidate[0]-X)**2+(candidate[1]-Z)**2
            if new < .85**2 and new < old-1e-9: return False
            if new < .85**2 and old >= .85**2: return False
        return True

    def spawn(self):
        for radius in np.arange(0,100,.5):
            for angle in np.linspace(0,2*math.pi,32,endpoint=False):
                pose=np.array([radius*math.sin(angle),radius*math.cos(angle),angle])
                if self.valid_pose(pose): return pose
        raise RuntimeError("No safe spawn found")

    def move(self, a):
        candidate=self.step_pose(self.pose,a)
        if self.can_move(candidate):
            self.pose=candidate

    def frame(self, pose=None, *, ids=False):
        pose = self.pose if pose is None else pose
        im = Image.new("RGB", (224, 224), (125, 155, 175))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 112, 224, 224), fill=(115, 105, 90))
        if ids: im = Image.new("I", (224,224), -1)
        elif self.scenic:
            from valley import landscape
            im = landscape(pose)
            d = ImageDraw.Draw(im)
        x, z, y = pose
        c, s = math.cos(y), math.sin(y)
        visible = []
        for index,(X, Z, p) in enumerate(self.objects):
            dx, dz = X - x, Z - z
            u, v = c * dx - s * dz, s * dx + c * dz
            if v > 0.25:
                visible.append((v, u, p, index))
        for v, u, p, index in sorted(visible, key=lambda t: -t[0]):
            size = max(1, min(300, int(130 / v)))
            left = int(112 + 115 * u / v - size / 2)
            top = 112 - size // 2
            if left < 224 and left + size > 0:
                if ids:
                    im.paste(index, (left, top, left+size, top+size))
                    continue
                if self.scenic and size>=8:
                    w=max(1,size//40)
                    base=112+int(86/v)
                    mid=left+size//2
                    d.ellipse((left,base-w,left+size,base+w),'#5c6846')
                    d.line((mid,112,mid,base),'#54362c',w*3)
                    d.rectangle((left-w*2,top-w*2,left+size+w*2-1,top+size+w*2-1),'#47342e')
                    d.rectangle((left-w,top-w,left+size+w-1,top+size+w-1),'#f8deb4')
                im.paste(p.resize((size, size)), (left, top))
        return im

MOVES = [(0,0),(1,0),(-1,0),(0,1),(0,-1),(.7,.7),(.7,-.7)]
LABELS = ['wait','forward','back','right','left','forward right','forward left']


@contextmanager
def injected(module, vector):
    def hook(mod, args, out):
        h = out[0] if isinstance(out, tuple) else out
        value = h + vector.to(h)
        return (value,) + out[1:] if isinstance(out, tuple) else value
    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


class Engine:
    def __init__(self):
        import torch
        from transformers import AutoImageProcessor, ViTForImageClassification
        self.t = torch
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        name = 'facebook/deit-small-patch16-224'
        self.proc = AutoImageProcessor.from_pretrained(name)
        self.eye = ViTForImageClassification.from_pretrained(name).to(self.device).eval()
        self.brain = self.painter = None

    def load(self):
        if self.brain is not None:
            self.brain.model.to(self.device)
            return
        from buddy.brain import load
        t = self.t
        b = load('', self.device, 'bfloat16' if self.device=='cuda' else 'float32')
        pairs = {}
        for j,label in self.eye.config.id2label.items():
            for word in label.lower().split(','):
                w = word.strip()
                if w.isalpha() and w in b.reader.index and w not in pairs:
                    pairs[w] = int(j)
                    break
        self.words = list(pairs)
        self.ids = list(pairs.values())
        self.rows = t.nn.functional.normalize(b.reader.V[[b.reader.index[w] for w in pairs]].float())
        self.rows -= self.rows.mean(0)
        self.shuffle = t.randperm(len(pairs),generator=t.Generator().manual_seed(42)).to(self.device)
        self.brain = b

    def bridge_info(self,logits,evidence,mode,gain):
        """Show the exact class subset and destination names for the measured view."""
        if mode=='off' or not gain: return {}
        top=int(logits.argmax())
        indices=evidence.topk(min(3,len(self.words))).indices.tolist()
        return dict(label=self.eye.config.id2label[top].split(',')[0],
                    available=top in self.ids,
                    weights=[[self.words[k], self.words[int(self.shuffle[k])] if mode=='shuffled' else self.words[k],
                              round(float(evidence[k]),5)] for k in indices])

    def step(self, m, views, cfg, reason, prompt):
        t = self.t
        if cfg["mode"]!="eye": self.load()
        with t.inference_mode():
            inputs = self.proc(images=views,return_tensors='pt').pixel_values.to(self.device)
            logits = self.eye(inputs).logits.float()
            m.eye = [self.eye.config.id2label[i].split(',')[0] for i in logits[0].topk(4).indices.tolist()]
            norm = t.nn.functional.normalize
            vision = norm(logits-logits.mean(1,keepdim=True))
            m.fatigue = .9*m.fatigue+.1*vision[0]
            scores = -cfg['fatigue']*(vision@m.fatigue)
            if cfg['mode']!='eye':
                evidence = (logits[:,self.ids]/2).softmax(-1)
                rows = self.rows[self.shuffle] if cfg['bridge']=='shuffled' else self.rows
                goals = norm(evidence@rows)
                if reason:
                    m.bridge_info=self.bridge_info(logits[0],evidence[0],cfg['bridge'],cfg['gain'])
                    self.measure(m,goals[0],cfg,prompt)
                if m.delta is not None and cfg['bridge']!='off':
                    scores += goals@norm(m.active,dim=0)
            return scores.cpu().numpy()

    def repeat_view(self,m,cached,cfg):
        source,m.eye,m.bridge_info=cached
        with self.t.inference_mode():
            self.measure(m,source,cfg,'')

    def measure(self,m,source,cfg,prompt):
        """Three identical carriers: clean, image, image with previous frame."""
        from buddy.qwen import resid_module
        t,b = self.t,self.brain
        unit = lambda v:t.nn.functional.normalize(v.float(),dim=-1)
        visual = source if cfg['bridge']!='off' else t.zeros_like(source)
        m.signal = visual
        visual = unit(visual@b.R)*b.hbar*cfg['gain']
        feedback = t.zeros_like(visual)
        if cfg['frame'] and m.memory is not None:
            feedback = unit(m.memory@b.R)*b.hbar*cfg['frame']
            kind=cfg.get('feedback_control')
            if kind in ('random','shuffled'):
                from paired import control_direction
                v=t.as_tensor(control_direction(kind,m.name,feedback.numel(),cfg.get('control_seed',5142)),device=feedback.device)
                feedback=feedback[v.long()] if kind=='shuffled' else v.to(feedback)*feedback.norm()
        push = t.stack([t.zeros_like(visual),visual,visual+feedback])[:,None,:]
        ids = b.tok('I pause for a moment and notice',return_tensors='pt').input_ids.to(self.device)
        with injected(resid_module(b.model,b.l_steer),push):
            states = b.model.model(input_ids=ids.repeat(3,1),use_cache=False,
                                   output_hidden_states=True).hidden_states[b.l_read][:,-1].float()
        m.delta = states[1]-states[0]
        m.active = active = states[2]-states[0]
        m.strength = round(float(m.delta.norm()),4)
        # Passive twin sees the same sequence, without feedback or memory recalls.
        m.passive = m.delta if m.passive is None else .85*m.passive+.15*m.delta
        m.feedback_ratio = round(float((active-m.delta).norm()/m.delta.norm().clamp_min(1e-6)),4)
        m.memory = active if m.memory is None else .85*m.memory+.15*active
        def labels(v):
            if float(v.norm())<1e-6: return []
            r=b.reader
            scores=(r.V@unit(v).to(r.V)).float()/r.sd.clamp_min(r.sd.median())
            return [r.words[i] for i in scores.topk(6).indices.tolist()]
        m.readout,m.frame = labels(m.delta),labels(m.memory)
        m.passive_words=labels(m.passive)
        m.reply = ''
        m.vote = {}
        m.vote_push=visual+feedback
        if prompt and cfg['share']:
            prompt+='\nCurrent classifier guess (uncertain): '+m.eye[0]
        if prompt:
            self.speak(m,prompt,visual+feedback)

    def decide(self,m,options,context):
        """Score single-token letters twice with opposite option order. No generation."""
        from buddy.qwen import resid_module
        from executive import ACTIONS
        t,b=self.t,self.brain
        letters='ABCDEFGH'[:len(options)]
        indices=[b.tok.encode(x,add_special_tokens=False)[-1] for x in letters]
        total=t.zeros(len(options),device=self.device)
        with t.inference_mode(), injected(resid_module(b.model,b.l_steer),m.vote_push):
            for reverse in (False,True):
                order=options[::-1] if reverse else options
                menu='\n'.join(f'{letter}. {ACTIONS[k]}' for letter,k in zip(letters,order))
                text=context+'\nChoose your next action. Answer with one letter only.\n'+menu
                ids=b.tok.apply_chat_template([dict(role='user',content=text)],tokenize=True,
                    add_generation_prompt=True,enable_thinking=False,return_tensors='pt').to(self.device)
                # Project only the final position to avoid a full prompt x vocabulary tensor.
                h=b.model.model(input_ids=ids,use_cache=False).last_hidden_state[:,-1]
                logits=b.model.get_output_embeddings()(h)[0,indices].float()
                total+=logits.flip(0) if reverse else logits
        return dict(zip(options,(total*.5).softmax(0).tolist()))

    def say_selected(self,m,prompt):
        with self.t.inference_mode():
            self.speak(m,prompt,m.vote_push)

    def speak(self,m,prompt,push):
        from buddy.qwen import resid_module
        t,b = self.t,self.brain
        def tokens(text):
            return b.tok.apply_chat_template([dict(role='user',content=text)],
                tokenize=True,add_generation_prompt=True,enable_thinking=False,
                return_tensors='pt').to(self.device)
        with injected(resid_module(b.model,b.l_steer),push):
            if not m.question and not m.direct:
                ids=tokens(prompt+'\nChoose A to remain quiet or B to send one useful message. Answer one letter.')
                options=[b.tok.encode(x,add_special_tokens=False)[-1] for x in ('A','B')]
                p=float(b.model(input_ids=ids,use_cache=False).logits[0,-1,options].float().softmax(0)[1])
                lift=0 if m.mean is None else p-m.mean
                m.mean=p-.95*lift
                m.vote=dict(send=round(p,3),lift=round(lift,3))
                if p<.5 or lift<.10: return
            ids=tokens(prompt+'\nWrite one short sentence. If uncertain, say so. No roleplay or placeholders.')
            out=b.model.generate(input_ids=ids,attention_mask=t.ones_like(ids),max_new_tokens=36,
                use_cache=True,do_sample=False,repetition_penalty=1.15,no_repeat_ngram_size=4,
                pad_token_id=b.tok.eos_token_id)
            m.reply=b.tok.decode(out[0,len(ids[0]):],skip_special_tokens=True).strip().split('\n')[0]

    def paint(self,m,cfg,seed):
        from painter import Painter
        source=m.signal if cfg['source']=='eye' else m.memory
        if source is None or float(source.norm())<1e-6:
            raise ValueError('No visual signal yet')
        self.brain.model.to('cpu')
        self.t.cuda.empty_cache()
        if self.painter is None:
            self.painter=Painter(self.brain,self.words,self.device)
        return self.painter.paint(source,False,seed)

    def release(self,eye_only=False):
        self.painter=None
        if eye_only and self.brain is not None:
            self.brain.model.to('cpu')
        import gc
        gc.collect()
        self.t.cuda.empty_cache()
