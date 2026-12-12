import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from PIL import Image
from live import Session,Room
from test_executive import Model


class Probe(Model):
    def step(self,m,views,c,due,prompt):
        m.signal=np.eye(10)[views[0].getpixel((0,0))[0]]
        m.delta=m.signal
        return np.zeros(len(views))

    def repeat_view(self,m,cache,c):
        m.delta=cache[0]
        v=m.memory
        if c['feedback_control']=='shuffled':
            v=np.roll(v,4)
        m.active=m.delta+c['frame']*v
        m.memory=.85*m.memory+.15*m.active


class Six(unittest.TestCase):
    def session(self,study=False):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        photos=[Image.new('RGB',(224,224),(i,0,0)) for i in range(10)] if study else []
        s=Session(Room(photos),Path(folder.name),Probe() if study else Model())
        s.cfg.update(mode='talk',scene='plain',executive=True,paint='autonomous')
        return s

    def test_complete(self):
        s=self.session(True)
        s.control(dict(test='history'))
        for _ in range(310): s.tick()
        result=json.loads((s.folder/'last_test.json').read_text())
        self.assertTrue(result['complete'])
        self.assertEqual(len(result['samples']),300)
        self.assertEqual(result['summary']['valid'],10)
        self.assertEqual(result['summary']['active']['off'],0)
        self.assertGreater(result['summary']['active']['aligned'],0)
        self.assertEqual(s.data['step'],0)
        self.assertIsNone(s.people[0].memory)
        self.assertEqual(s.count,0)
        s.control(dict(test=False))
        self.assertFalse(s.testing)

    def test_stop(self):
        s=self.session(True)
        s.control(dict(test='history'))
        s.tick()
        s.control(dict(test=False))
        self.assertFalse(s.state()['trial']['complete'])
        self.assertEqual(s.data['step'],0)

    def test_ask(self):
        s=self.session()
        s.control(dict(agent='A',action='ask',text='try painting a picture'))
        s.tick()
        self.assertEqual(s.count,0)
        s.engine.pick='later'
        s.tick()
        self.assertEqual(s.engine.options,['paint','later','decline'])
        self.assertEqual(s.people[0].project['tries'],1)
        s.people[0].exec.next=0
        s.engine.pick='decline'
        s.tick()
        self.assertIsNone(s.people[0].project)
        self.assertEqual(s.count,0)

    def test_blocked(self):
        s=self.session()
        with patch.object(s,'space',return_value=None):
            s.tick()
            self.assertEqual(s.people[0].project['steps'],1)
            self.assertEqual(s.count,0)
        s.tick()
        self.assertEqual(s.count,1)
        self.assertIsNone(s.people[0].project)
        self.assertEqual(len(s.people[0].exec.saved),1)

    def test_echo(self):
        s=self.session()
        s.cfg.update(notify=True,talk=20)
        s.engine.pick='speak'
        with patch.object(s.people[0].book,'echo',return_value=True):
            s.tick()
        self.assertEqual(s.people[0].echoes,1)
        self.assertIn('30s',s.data['events'][0])

    def test_visit(self):
        s=self.session()
        s.tick()
        s.control(dict(agent='A',action='visit'))
        s.tick()
        self.assertEqual(s.data['agents']['A']['guidance'],'view painting')
        self.assertEqual(s.count,1)
