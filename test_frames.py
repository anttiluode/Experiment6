import unittest
from types import SimpleNamespace
from live import startup, checked, Engine
from social import Notebook


class Frames(unittest.TestCase):
    def test_preset(self):
        for light in (True,False):
            cfg=startup(light)
            for k,v in cfg.items(): self.assertEqual(checked(k,v),v)
        self.assertEqual(startup()['limit'],3)
        self.assertEqual(startup()['frame'],.02)
        self.assertTrue(startup()['two'])
        self.assertEqual(startup(True)['paint'],'off')

    def test_repeat(self):
        b=Notebook()
        b.note('Partner said: The wind is coming from the west and may affect our positioning near the campsite.',True)
        self.assertTrue(b.echo('The wind is coming_from THE WEST, may affect our position near the camp.site.'))
        self.assertFalse(b.echo('There is a large orange balloon over the trees.'))

    def test_missing_label(self):
        e=Engine.__new__(Engine)
        e.words=['boat','bird']; e.ids=[1,2]; e.shuffle=[1,0]
        e.eye=SimpleNamespace(config=SimpleNamespace(id2label={0:'king penguin'}))
        class Weights(list):
            def topk(self,k): return SimpleNamespace(indices=SimpleNamespace(tolist=lambda:[1,0]))
        result=e.bridge_info(SimpleNamespace(argmax=lambda:0),Weights([.1,.9]),'shuffled',.06)
        self.assertFalse(result['available'])
        self.assertEqual(result['weights'][0],['bird','boat',.9])
