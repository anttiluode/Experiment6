import tempfile
import unittest
from pathlib import Path
from PIL import Image
from live import Room, Session
from social import request, sight
from test_session import Fake


class Chat(Fake):
    def step(self,m,views,c,due,prompt):
        scores=super().step(m,views,c,due,prompt)
        if prompt:
            m.reply='Answer to user' if m.question else ('Hello partner' if m.direct else '')
        return scores


class SocialTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s=Session(Room([Image.new('RGB',(16,16))]*10),Path(tmp.name),Chat())
        self.s.cfg.update(two=True,mode='talk',peer=True,scene='plain')

    def test_phrase_and_stop(self):
        self.assertEqual(request('There is another explorer. Can you find him, you can talk to him too..'),'find')
        self.assertEqual(request('Stop searching'),'stop')
        self.assertNotEqual(request("Don't find him"),'find')
        self.assertFalse(request('Find a boat'))

    def test_meeting_and_bounded_reply(self):
        s=self.s
        s.control(dict(agent='A',action='ask',text='Can you find him? private text'))
        for _ in range(60):
            s.tick()
            if s.task=='met':break
        self.assertEqual(s.task,'met')
        self.assertNotIn('private text',s.engine.last[-1])
        s.tick()
        self.assertIn('Partner said: Hello partner',s.engine.last[-1])
        for _ in range(13): s.tick()
        self.assertEqual(s.task,'idle')
        for person in s.people:
            self.assertIsNotNone(person.book.place)
            self.assertEqual(len(person.book.contact),2)

    def test_range_and_cancel(self):
        s=self.s
        s.people[0].pose[0]=-20
        s.control(dict(agent='A',action='find'))
        s.tick()
        self.assertIsNone(s.people[1].book.heading)
        s.control(dict(key='peer',value=False))
        s.tick()
        self.assertEqual(s.task,'idle')

    def test_occlusion(self):
        r=Room([])
        im=Image.new('RGB',(8,8))
        r.objects=[(0,1,im),(0,3,im)]
        self.assertIsNone(sight(r,r.pose))
        r.objects.pop(0)
        self.assertIsNotNone(sight(r,r.pose))

    def test_notes(self):
        book=self.s.people[0].book
        for i in range(12): book.note('Secret '+str(i))
        self.assertEqual(len(book.private),6)
        self.assertFalse(book.context(False,False))
        book.observe(['macaw'])
        self.assertNotIn('macaw',book.context(True,False))
        self.assertIn('macaw',book.context(False,True))
