"""Host-receipt age policy and diagnostics, including rejected observations.

0.9 s is provisional, not a validated latency budget. The 1 s controller stale
timeout is not a guarantee of compensation accuracy over that interval.
"""
import math

VISION_MAX_CAPTURE_AGE_S = .9


def control_diagnostics(message, now, *, issue='', used=False):
    if issue == 'camera process exited':
        row = diagnostics(None, now)
        row['vision_rejection_reason'] = issue
        return row
    row = diagnostics(message, now)
    if not used and row['vision_rejection_reason'] is None:
        row['vision_rejection_reason'] = issue or 'not_used_in_current_state_or_motion_history_unavailable'
    return row


def diagnostics(message, now):
    message = message or {}
    packet = message.get('packet')
    stamps = ([packet[k].get('capture_timestamp') for k in ('front','rear')]
              if packet else message.get('capture_timestamps'))
    finite = lambda v: isinstance(v, (int,float)) and math.isfinite(v)
    ages = [now-v for v in stamps] if stamps and len(stamps)==2 and all(map(finite, stamps)) else None
    completed = message.get('completed')
    reason = message.get('reason')
    if ages is None:
        reason = reason or 'capture_timestamps_unavailable'
    elif min(ages) < 0:
        reason = 'capture_timestamp_in_future'
    elif max(ages) > VISION_MAX_CAPTURE_AGE_S:
        reason = 'capture_age_exceeded'
    elif packet and not packet.get('valid'):
        reason = 'paired_geometry_invalid'
    return dict(vision_capture_age_s=max(ages) if ages is not None else None,
                vision_front_capture_age_s=ages[0] if ages is not None else None,
                vision_rear_capture_age_s=ages[1] if ages is not None else None,
                vision_completed_age_s=now-completed if finite(completed) else None,
                vision_rejection_reason=reason)
