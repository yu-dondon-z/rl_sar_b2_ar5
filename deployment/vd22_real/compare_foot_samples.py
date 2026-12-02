"""Compare two raw telemetry records; no contact labels or thresholds invented."""
import argparse
import json
from pathlib import Path
from review_foot_baseline import review


def compare(first, second):
    a,b=review(first),review(second)
    slots=[]
    for i in range(4):
        lo=max(a['raw_counts']['p01'][i],b['raw_counts']['p01'][i])
        hi=min(a['raw_counts']['p99'][i],b['raw_counts']['p99'][i])
        slots.append(dict(sdk_slot=i,
            first_median=a['raw_counts']['median'][i],second_median=b['raw_counts']['median'][i],
            median_change=b['raw_counts']['median'][i]-a['raw_counts']['median'][i],
            first_p01_p99=[a['raw_counts']['p01'][i],a['raw_counts']['p99'][i]],
            second_p01_p99=[b['raw_counts']['p01'][i],b['raw_counts']['p99'][i]],
            central_intervals_overlap=bool(lo<=hi)))
    return dict(first=a,second=b,slots=slots,calibration_validated=False,
                inferred_contact_mask=None,physical_foot_mapping=None,
                thresholds=None,newtons_per_count=None,motor_commands_sent=0,
                note='Changes only. Physical load labels and repeatability must be established separately.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first',type=Path)
    parser.add_argument('second',type=Path)
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    text=json.dumps(compare(args.first,args.second),indent=2,allow_nan=False)+'\n'
    if args.output:
        # Preserve prior evidence rather than silently replacing an old review.
        with args.output.open('x') as output:output.write(text)
    print(text)
