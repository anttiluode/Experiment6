import json
import tempfile
import unittest
from pathlib import Path
from live import Session, Room, checked
from test_session import Fake


class Vector:
    def clone(self):
        return Vector()


class Model(Fake):
    pick='paint'
    def step(self,m,views,c,due,prompt):
        if due:
            m.strength=1
            m.frame=['example']
            m.memory=Vector()
        return super().step(m,views,c,due,prompt)

    def decide(self,m,options,context):
        self.options=options
        if self.pick=='cancel':
            self.session.control(dict(key='paint',value='off'))
            self.pick='paint'
        winner=self.pick if self.pick in options else options[0]
        return {k:float(k==winner) for k in options}

    def say_selected(self,m,prompt):
        m.reply='I am here.'


class TestExecutive(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s=Session(Room([]),Path(tmp.name),Model())
        self.s.engine.session=self.s
        self.s.cfg.update(mode='talk',scene='plain',executive=True,paint='autonomous')

    def test_budget(self):
        s=self.s
        s.cfg.update(two=True,limit=1)
        s.tick()
        self.assertEqual(s.count,1)
        entry=json.loads((s.folder/'paint.jsonl').read_text())
        self.assertEqual(entry['trigger'],'vote')
        s.until=0
        s.tick()
        self.assertNotIn('paint',s.engine.options)
        self.assertEqual(s.count,1)

    def test_global_cooldown(self):
        s=self.s
        s.cfg['two']=True
        s.tick();s.tick()
        self.assertNotIn('paint',s.engine.options)
        self.assertEqual(s.count,1)

    def test_manual(self):
        s=self.s
        s.cfg['paint']='manual'
        s.tick()
        self.assertNotIn('paint',s.engine.options)
        s.control(dict(agent='A',action='paint'))
        s.tick()
        self.assertEqual(s.count,1)

    def test_revocation(self):
        self.s.engine.pick='cancel'
        self.s.tick()
        self.assertEqual(self.s.count,0)

    def test_recall(self):
        s=self.s
        s.engine.pick='remember'
        s.tick()
        m=s.people[0]
        self.assertEqual(len(m.exec.saved),1)
        self.assertNotIn('recall',s.engine.options)
        m.exec.next=0
        s.engine.pick='recall'
        s.tick()
        self.assertEqual(m.exec.intent,'recall')
        self.assertIs(m.active,m.memory)
        self.assertIsNot(m.memory,m.exec.saved[0][0])

    def test_movement(self):
        for action in ['observe','rest','explore']:
            s=self.s
            s.people[0].clear()
            s.engine.pick=action
            s.tick()
            self.assertEqual(s.data['agents']['A']['guidance'],action)

    def test_peer(self):
        s=self.s
        s.cfg.update(two=True,peer=True)
        s.engine.pick='speak'
        s.tick()
        self.assertEqual(s.people[1].book.pending,'reply')
        s.tick()
        self.assertFalse(s.people[0].book.pending)
        s.people[0].exec.next=0
        s.engine.pick='find'
        s.tick()
        self.assertEqual(s.task,'seeking')

    def test_silent(self):
        self.s.cfg['mode']='silent'
        self.s.tick()
        self.assertFalse(self.s.people[0].exec.report)
        self.assertEqual(checked('talk',10),10)
