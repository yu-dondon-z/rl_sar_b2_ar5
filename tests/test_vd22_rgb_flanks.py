"""A color-only flank never supplies missing center depth or overrides a tool mask."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'scripts/vision')]
from vd14_visual_rear import VD14RearEvidencePerception
from vd12_visual_rear import VD12RearSupportPerception


class FlankEvidence(unittest.TestCase):
    def capture(self,allowed,enabled):
        det=object.__new__(VD14RearEvidencePerception)
        det.rgb_flanks_without_depth=enabled
        det._rear_allowed_pixels=allowed
        det._rear_geometry_context={'allowed_pixels':allowed}
        det._rear_centerline_diagnostics={}
        im=np.full((80,80,3),120,dtype=np.uint8);im[:,38:43]=20
        with patch.object(VD12RearSupportPerception,'_centerline',
                          lambda self,image,anchor,roi:roi.copy()):
            result=det._centerline(im,.65,allowed)
        self.assertIs(det._rear_allowed_pixels,allowed)
        self.assertIs(det._rear_geometry_context['allowed_pixels'],allowed)
        return result

    def test_rgb_flanks_do_not_need_depth(self):
        allowed=np.zeros((80,80),bool);allowed[:,38:43]=True
        self.assertFalse(self.capture(allowed,False).any())
        self.assertTrue(self.capture(allowed,True)[40,40])

    def test_missing_center_and_tool_exclusion_remain_excluded(self):
        allowed=np.ones((80,80),bool);allowed[30:50,:]=False
        result=self.capture(allowed,True)
        self.assertFalse(result[30:50].any())
        self.assertFalse(self.capture(np.zeros((80,80),bool),True).any())


if __name__=='__main__':unittest.main()
