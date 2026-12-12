import tempfile,unittest,time
from live import *
from engine import injected

class Fake:
    def release(self,*args): pass
    def step(self,m,views,c,due,prompt):
        self.last=(m.name,due,prompt)
        if due: m.delta=1; m.readout=['sample']
        if prompt: m.reply='Hello'
        return np.zeros(7)
    def paint(self,*args): return Image.new('RGB',(64,64),'red')

class Tests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.s=Session(Room([]),Path(tmp.name),Fake())
    def change(self,**kw):
        for k,v in kw.items(): self.s.control(dict(key=k,value=v))
    def test_switch(self):
        s=self.s
        s.tick(); self.assertEqual(s.engine.last,('A',False,''))
        self.change(two=True,mode='silent',peer=True,notify=True)
        s.tick(); self.assertEqual(s.engine.last,('B',True,''))
        self.assertIsNone(s.people[0].delta)
        self.change(mode='talk',clock=True)
        s.control(dict(agent='A',action='ask',text='Time?'))
        s.tick(); self.assertIn('Local clock',s.engine.last[-1])
        self.assertIn('Hello',s.data['events'][0])
        self.change(two=False,mode='eye')
        s.tick(); self.assertEqual(list(s.data['agents']),['A'])
        self.assertIsNone(s.people[1].delta)
    def test_cap(self):
        s=self.s
        self.change(mode='silent',paint='manual',limit=1)
        cmd=dict(agent='A',action='paint')
        s.control(cmd); s.tick()
        self.assertEqual(s.count,1)
        self.change(limit=2)
        with self.assertRaises(ValueError):s.control(cmd)
        self.change(limit=1)
        s.until=0
        with self.assertRaises(ValueError):s.control(cmd)
        s.started-=2000;s.tick()
        self.assertTrue(s.cfg['paused'])
    def test_hold_home_and_measurement(self):
        s=self.s
        self.change(holdA=True,mode='silent')
        s.tick()
        a=s.people[0]
        self.assertEqual(a.move,'wait')
        self.assertEqual(a.sample,s.data['agents']['A']['image'])
        self.change(holdA=False)
        a.pose[0]=50.
        s.tick()
        self.assertEqual(s.data['agents']['A']['guidance'],'return')
        self.assertNotEqual(a.sample,s.data['agents']['A']['image'])
        s.control(dict(agent='A',action='home'))
        s.tick()
        self.assertLess(np.linalg.norm(a.pose[:2]),4.)
        self.assertEqual(a.sample_step,2)

    def test_valley(self):
        r=self.s.room
        plain=r.frame()
        r.scenic=True
        scene=r.frame()
        self.assertEqual(scene.size,(224,224))
        self.assertNotEqual(plain.tobytes(),scene.tobytes())
        self.assertEqual(scene.tobytes(),r.frame([0,0,math.tau]).tobytes())
        self.change(scene='plain',radius=0)
        self.s.people[0].pose[0]=-50.
        self.s.tick()
        self.assertEqual(self.s.data['agents']['A']['guidance'],'roam')

    def test_hook(self):
        class Module:
            removed=False
            def register_forward_hook(self,h): return self
            def remove(self): self.removed=True
        m=Module()
        with self.assertRaises(RuntimeError):
            with injected(m,None): raise RuntimeError()
        self.assertTrue(m.removed)

if __name__=='__main__': unittest.main()
