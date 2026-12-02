import unittest
import numpy as np
from pathlib import Path
from hold_safety import StoneClearance, DepthGuard

class SafetyTests(unittest.TestCase):
    def test_rotation_and_translation(self):
        root=Path(__file__).resolve().parents[2]
        c=StoneClearance(root/'assets/rigid_pebble_1130/object_50g.xml')
        p=np.array([0.,0.,.04,0.,0.,0.,1.])
        self.assertAlmostEqual(c.mm(p),8.45,places=5)
        q=p.copy();q[2]+=.003
        self.assertAlmostEqual(c.mm(q)-c.mm(p),3.,places=6)
        # Reference point alone cannot represent clearance after rotation.
        q=p.copy();q[3:]=[0.,np.sin(np.pi/4),0.,np.cos(np.pi/4)]
        self.assertGreater(abs(c.mm(q)-c.mm(p)),.1)
    def test_guard_hysteresis_and_release(self):
        g=DepthGuard()
        for d,expected in [(.73,False),(.74,True),(.72,True),(.70,False)]:
            self.assertEqual(g.update(d),expected)
            delta=g.limit_closure(np.array([.00002,-.00003]))
            if expected:self.assertTrue(np.all(delta<=-.00001))
            else:self.assertAlmostEqual(delta[0],.00002)

    def test_earlier_guard_profile(self):
        g=DepthGuard(.72,.68)
        self.assertFalse(g.update(.719))
        self.assertTrue(g.update(.72))
        self.assertTrue(g.update(.69))
        self.assertFalse(g.update(.68))
        with self.assertRaises(ValueError):DepthGuard(.81,.68)

if __name__=='__main__':unittest.main()
