"""File-size-based storage admission; no model/SSH/paid resource actions."""
import argparse
import json

GIB=1024**3
CHECKPOINT_BYTES=11188891648
EXPORT_BYTES=4493377536


def plan(free_bytes,*,checkpoint=CHECKPOINT_BYTES,export=EXPORT_BYTES,reserve=2*GIB):
    smoke=checkpoint
    rotation=2*checkpoint # pinned keep=1 retains old until new save completes
    pilot_export=checkpoint+export
    combined_peak=smoke+max(rotation,pilot_export)
    pilot_alone=max(rotation,pilot_export)+reserve
    required=combined_peak+reserve
    return {'schema':'quota-space-plan-v1','basis':'measured allocated files and pinned SDK keep1 save-before-rotation order; forecast, not a new-run peak measurement',
        'free_bytes':int(free_bytes),'checkpoint_bytes':checkpoint,'export_bytes':export,'reserve_bytes':reserve,
        'smoke_new_checkpoint_bytes':smoke,'pilot_rotation_peak_bytes':rotation,
        'pilot_final_checkpoint_plus_export_bytes':pilot_export,
        'combined_retained_smoke_plus_pilot_peak_bytes':combined_peak,
        'required_free_for_combined_session':required,'extra_free_needed':max(0,required-free_bytes),
        'combined_session_fits':free_bytes>=required,
        'smoke_only_fits':free_bytes>=max(20*GIB,smoke+reserve),
        'free_after_retaining_smoke':free_bytes-smoke,
        'pilot_only_required_free':max(20*GIB,pilot_alone),
        'pilot_only_fits':free_bytes>=max(20*GIB,pilot_alone),
        'after_smoke_transfer_and_explicit_remote_copy_removal_pilot_fits':free_bytes>=max(20*GIB,pilot_alone),
        'no_implicit_actions':['no training','no extra checkpoint deletion','no disk expansion','no remote checkpoint transfer/removal without a separate decision']}


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--free-bytes',type=int,required=True)
    print(json.dumps(plan(parser.parse_args().free_bytes),indent=2))
