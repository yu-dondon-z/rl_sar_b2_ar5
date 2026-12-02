import sys
import tempfile
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'deployment/vd22_real'))
from prepare_sdk_controller import prepare
from sdk_acquisition import confirmed, feedback_jointctrl_ready


class ConfigTests(unittest.TestCase):
    def test_foreground_acquisition_boundaries(self):
        self.assertFalse(confirmed(.1,0,0,None))
        self.assertTrue(confirmed(.1,0,1,None))
        for t,ready,key in [(.5,1,None),(.1,-1,None),(.1,1,'9')]:
            with self.assertRaises(ValueError):confirmed(t,0,ready,key)

    def test_jointctrl_ack_comes_from_fresh_clean_feedback(self):
        sample=dict(z1_mode=2,fault=False,arm_fault=False,z1_receipt=1.0,
                    z1_error=[0]*6,z1_connected=[0]*6)
        self.assertTrue(feedback_jointctrl_ready(sample,1.01))
        for key,value in [('z1_mode',1),('fault',True),('arm_fault',True),
                          ('z1_receipt',.8),('z1_error',[0,0,4,0,0,0]),
                          ('z1_connected',[0,0,1,0,0,0])]:
            bad=sample.copy();bad[key]=value
            self.assertFalse(feedback_jointctrl_ready(bad,1.01))
    def test_missing_install_refused_without_creating_output(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            with self.assertRaises(FileNotFoundError):prepare(root/'vendor',root/'run')
            self.assertFalse((root/'run').exists())

    def test_no_load_refused(self):
        # Mock parse/read inputs, no controller or motor transport is opened.
        with patch('prepare_sdk_controller.Path.is_file',return_value=True), \
             patch('prepare_sdk_controller.ET.parse',return_value=ET.ElementTree(ET.fromstring('<config/>'))):
            with self.assertRaisesRegex(ValueError,'load'):prepare(Path('/unused/vendor'),Path('/unused/run'))


if __name__=='__main__':unittest.main()
