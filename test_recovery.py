import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from live import Room,Session
from test_session import Fake


class Recovery(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s=Session(Room([]),Path(tmp.name),Fake())
        self.s.cfg.update(mode='talk',scene='plain')

    def test_queue(self):
        s=self.s
        for text in ['first','second']:
            s.control(dict(agent='A',action='ask',text=text))
        for key,value in [('paint','auto'),('two',True),('paused',True),('mode','eye')]:
            s.control(dict(key=key,value=value))
        s.tick()
        s.control(dict(key='paused',value=False))
        s.tick()
        self.assertEqual(s.state()['inbox']['A'],2)
        s.control(dict(key='mode',value='talk'))
        for _ in range(4): s.tick()
        self.assertEqual(s.state()['inbox']['A'],0)
        s.control(dict(key='gain',value=.1))
        s.tick()
        self.assertEqual(s.people[0].book.private[::2],['User: first','User: second'])

    def test_failed_answer(self):
        s=self.s
        s.control(dict(agent='A',action='ask',text='test'))
        with patch.object(s.engine,'step',side_effect=RuntimeError('test')):
            with self.assertRaises(RuntimeError): s.tick()
        self.assertEqual(s.state()['inbox']['A'],1)
        s.tick()
        self.assertEqual(s.state()['inbox']['A'],0)

    def test_failed_paint(self):
        s=self.s
        s.cfg['paint']='manual'
        s.control(dict(agent='A',action='paint'))
        with patch.object(s.engine,'paint',side_effect=RuntimeError('test')), patch('live.traceback.print_exc'):
            s.tick()
        self.assertEqual(s.cfg['paint'],'off')
        self.assertEqual(s.count,0)
        s.tick()
        self.assertEqual(s.state()['step'],2)
