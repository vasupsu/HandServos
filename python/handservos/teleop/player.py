"""Replay a Recording on an Arm."""
import time


def replay_waypoints(arm, recording, move_seconds=1.5, pause=0.3, sleep=time.sleep):
    """Move through the saved keyframes in order, easing between them."""
    for wp in recording.waypoints:
        print(f"-> waypoint {wp['name']}: {wp['pose']}")
        arm.move_to(wp['pose'], move_seconds)
        sleep(pause)


def replay_samples(arm, recording, speed=1.0, approach_seconds=2.0,
                   clock=time.monotonic, sleep=time.sleep):
    """Play back the recorded trajectory with its original timing (scaled by speed)."""
    if not recording.samples:
        return
    _, first = recording.sample_pose(0)
    arm.move_to(first, approach_seconds)       # get to the start without a jump
    t0 = clock()
    for i in range(len(recording.samples)):
        t, pose = recording.sample_pose(i)
        wait = t0 + t / speed - clock()
        if wait > 0:
            sleep(wait)
        arm.set_pose(pose)


def replay(arm, recording, **kw):
    """Samples if present, otherwise keyframes."""
    if recording.samples:
        replay_samples(arm, recording, **kw)
    else:
        replay_waypoints(arm, recording)
