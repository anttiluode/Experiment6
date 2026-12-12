import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from live import Room,Session
from paired import cosine,ROUNDS

class Stub:
    def __init__(self): self.inputs=[]
    def release(self,*args): pass
    def step(self,m,views,c,due,prompt):
        if len(views)==1:
            self.inputs.append(views[0].tobytes())
        if due:
            m.delta=np.array([1.,0.])
            m.strength=1.
            m.passive=m.delta
            if m.memory is None: m.memory=np.array([0.,1. if m.name=='A' else -1.])
            m.active=m.delta+c['frame']*m.memory
            m.memory=.85*m.memory+.15*m.active
        return np.zeros(len(views))
    def decide(self,m,options,context):
        return {k:.25 for k in options}

class Paired(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s=Session(Room([]),Path(tmp.name),Stub())
        self.s.cfg.update(mode='silent',two=True,frame=.08)
    def test_isolation(self):
        s=self.s
        with self.assertRaises(ValueError): s.control(dict(test='B'))
        s.tick();s.tick()
        pose=[m.pose.copy() for m in s.people]
        history=[m.memory.copy() for m in s.people]
        s.control(dict(test='B'))
        with self.assertRaises(ValueError):s.control(dict(key='frame',value=0))
        for i in range(ROUNDS):
            if i:s.trial.next=0
            s.tick()
        s.tick()
        self.assertEqual(len(s.engine.inputs),2*ROUNDS)
        self.assertEqual(set(s.engine.inputs),{s.people[1].view.tobytes()})
        self.assertEqual(s.state()['step'],2)
        for i,m in enumerate(s.people):
            np.testing.assert_array_equal(m.pose,pose[i])
            np.testing.assert_array_equal(m.memory,history[i])
        result=json.loads((s.folder/'last_test.json').read_text())
        self.assertTrue(result['complete'])
        self.assertEqual(result['samples'][0]['image_cos'],1.)
        self.assertLess(result['samples'][0]['active_cos'],1.)
        s.control(dict(test=False))
        s.tick()
        self.assertEqual(s.state()['step'],3)

    def test_no_feedback(self):
        s=self.s
        s.cfg.update(frame=0.,mode='talk')
        s.tick();s.tick()
        s.cfg['executive']=True
        s.control(dict(test='A'))
        s.tick()
        row=s.state()['trial']['samples'][0]
        self.assertEqual(row['slow_cos'],row['no_feedback_cos'])
        self.assertEqual(row['A']['votes'],row['B']['votes'])
        self.assertIsNone(cosine(np.zeros(2),np.ones(2)))

    def test_sweep(self):
        from paired import control_direction
        s=self.s
        s.cfg.update(mode='talk')
        s.tick();s.tick()
        s.cfg['executive']=True
        history=[m.memory.copy() for m in s.people]
        engine=s.engine
        engine.repeat_view=lambda m,cache,c:engine.step(m,[],c,True,'')
        engine.decide=lambda m,*args:{'observe':float(.5+.1*m.memory[1])}
        s.control(dict(test='B',sweep=True))
        for _ in range(210): s.tick()
        t=s.state()['trial']
        self.assertTrue(t['complete'])
        rows=t['samples']
        self.assertEqual(len(rows),210)
        self.assertEqual(sum('A' in x for x in rows),28)
        self.assertEqual(rows[60]['A']['votes'],rows[180]['B']['votes'])
        self.assertNotEqual(rows[60]['A']['votes'],rows[180]['A']['votes'])
        self.assertEqual(rows[29]['slow_cos'],rows[29]['no_feedback_cos'])
        self.assertTrue(all(x['image_cos']==1 for x in rows))
        for m,v in zip(s.people,history):np.testing.assert_array_equal(m.memory,v)
        for k in ('A','B'):
            self.assertAlmostEqual(np.linalg.norm(control_direction('random',k,32)),1)
            self.assertEqual(sorted(control_direction('shuffled',k,32)),list(range(32)))
