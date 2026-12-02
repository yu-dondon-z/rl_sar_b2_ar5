"""Rejected packets retain their original receipt and completion clocks."""
import copy
from pathlib import Path
import sys
import unittest

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'deployment/vd22_real')]
from vision_timing import diagnostics, control_diagnostics, VISION_MAX_CAPTURE_AGE_S


class TimingTests(unittest.TestCase):
    def message(self, valid=True):
        return dict(kind='packet',completed=9.9,packet=dict(valid=valid,
                    front=dict(capture_timestamp=9.5),rear=dict(capture_timestamp=9.52)))

    def test_valid_and_rejected_geometry_keep_ages(self):
        for valid in (True,False):
            msg=self.message(valid); original=copy.deepcopy(msg)
            row=diagnostics(msg,10.)
            self.assertAlmostEqual(row['vision_capture_age_s'],.5)
            self.assertAlmostEqual(row['vision_completed_age_s'],.1)
            self.assertEqual(msg,original)
            self.assertEqual(row['vision_rejection_reason'],None if valid else 'paired_geometry_invalid')

    def test_expired_packet_retains_age(self):
        row=diagnostics(self.message(),11.)
        self.assertAlmostEqual(row['vision_capture_age_s'],1.5)
        self.assertEqual(row['vision_rejection_reason'],'capture_age_exceeded')

    def test_worker_rejection_without_packet(self):
        row=diagnostics(dict(kind='invalid',reason='RGB/depth clock skew',
                        capture_timestamps=[9.5,9.52],completed=9.9),10.)
        self.assertAlmostEqual(row['vision_capture_age_s'],.5)
        self.assertEqual(row['vision_rejection_reason'],'RGB/depth clock skew')

    def test_fatal_does_not_reuse_old_completion(self):
        row=diagnostics(dict(kind='fatal',reason='camera failed'),10.)
        self.assertIsNone(row['vision_completed_age_s'])
        self.assertIsNone(row['vision_capture_age_s'])

    def test_future_receipt_is_not_clamped(self):
        row=diagnostics(self.message(),9.)
        self.assertLess(row['vision_capture_age_s'],0)
        self.assertEqual(row['vision_rejection_reason'],'capture_timestamp_in_future')

    def test_provisional_budget(self):
        self.assertEqual(VISION_MAX_CAPTURE_AGE_S,.9)

    def test_camera_exit_wins_over_last_packet_age(self):
        row=control_diagnostics(self.message(),100.,issue='camera process exited')
        self.assertEqual(row['vision_rejection_reason'],'camera process exited')
        self.assertIsNone(row['vision_capture_age_s'])
        self.assertIsNone(row['vision_completed_age_s'])
        row=control_diagnostics(None,100.,issue='camera process exited')
        self.assertEqual(row['vision_rejection_reason'],'camera process exited')


if __name__=='__main__':unittest.main()
