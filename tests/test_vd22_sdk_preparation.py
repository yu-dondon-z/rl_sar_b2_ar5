import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'deployment/vd22_real'))
from sdk_preparation import SDKPreparation, TERMINAL_LOAD_KG


class FakePreparation:
    """State plumbing only, not dynamics or real trajectory validation."""
    phase = 'idle'
    reference = None
    def begin(self, now, q, qd, **kw):
        if not kw['standing'] or not kw['clearance'](q):
            raise ValueError('not ready')
        self.reference = tuple(q)
        self.phase = 'raising'
    def tick(self, *args, **kwargs):
        self.reference = (.1,)*6
        self.phase = 'await_visual'
        return self.reference
    def stop(self, reason):
        self.phase = 'held'


class CoordinatorTests(unittest.TestCase):
    def test_prepare_stop_keeps_latest_not_start_and_never_lowers(self):
        c = SDKPreparation(FakePreparation())
        c.begin(0, [0]*6, feedback_time=0, mode='PASSIVE')
        def tick(t, **extra):
            return c.tick(t,[0]*6,[0]*6,feedback_time=t,mode='JOINTCTRL',
                          standing=True,clearance=lambda q: True,**extra)
        tick(.01,prepare=True)
        tick(.02)
        self.assertEqual(c.phase, 'staging_hold')
        result=tick(.03,stop=True)
        self.assertEqual(result['q'], (.1,)*6)
        self.assertFalse(tick(.04,prepare=True)['allow_trajectory'])
        self.assertEqual(TERMINAL_LOAD_KG,2.93)

    def test_invalid_geometry_blocks_without_passive(self):
        c = SDKPreparation(FakePreparation())
        c.begin(0,[0]*6,feedback_time=0,mode='PASSIVE')
        r=c.tick(.01,[0]*6,[0]*6,feedback_time=.01,mode='JOINTCTRL',
                 standing=True,clearance=lambda q: False,prepare=True)
        self.assertEqual(c.phase,'blocked')
        self.assertFalse(r['track'])
        self.assertIsNone(r['request'])

if __name__ == '__main__':
    unittest.main()
