# ACT imitation learning: experiments and learnings

Notes from teaching the arm a pick-and-place task (pick a cube, put it in a circular dish) with
[LeRobot](https://github.com/huggingface/lerobot)'s ACT policy. Status: the arm grasps, lifts and
carries, but does not yet aim the carry at the dish. Dates are 2026-12-27 to 2026-12-31.

## Setup

| Part | Detail |
|---|---|
| Arm | ROT3U 6-DOF aluminium arm, MG996R servos, PCA9685 (I2C 0x42), Jetson Orin Nano |
| Cameras | wrist-mounted CSI (IMX219) and a fixed overhead USB camera |
| Task | pick a cube, place it in a circular dish; cube and dish positions change every demo |
| Demos | 50 teleop demos (`recordings_1227_0413`), joints at 20 Hz, images at 1 fps (`--frame-every 20`) |
| Joint order | claw, shoulder_turn, shoulder_lift, elbow_lift, wrist_lift, wrist_turn |
| Training | LeRobot ACT on a Windows laptop (RTX 5070), chunk_size 40, n_action_steps 20, from scratch |
| Inference | `policy_server.py` on a Mac (CPU, about 60 ms per forward pass), `run_policy.py` on the Jetson over HTTP, 20 Hz |

Things that shape the results:

- **The servos are open loop.** The "state" is the last commanded angle. Logs from `run_policy.py`
  show commanded poses, not where the arm really is. An arm that does not move can still log
  a perfectly good trajectory.
- **A high claw angle means closed.** In every demo the first claw move goes from about 70 to
  about 120 (the grasp) and the second goes down from 120 (the release).
- **MPS crashes** on the Mac (`NSInvalidArgumentException ... arrayViewWithShape:strides:`).
  Use `--device cpu`.

## What the demos look like

Measured with `python/analyze_demos.py`:

- The demos are "staircase" teleop: one joint at a time, with many pauses.
- Before the grasp the arm stands still for a median of 2.6 s (p90 9.5 s, max 12.2 s); 36 of 50
  demos wait more than 2 s.
- After the grasp it waits a median of 2.2 s (p10 1.0, p90 4.3) before moving, creeping at about
  0.3 deg/s. The lift is then fast: the fastest joint moves about 18 deg/s (median), and
  shoulder_lift drops about 20 deg in 2 s. Only 5 of 50 demos move within 1 s of the grasp.
- 3 of 50 demos have 4 claw moves (a retry): `170725`, `185019`, `185650`.

A policy trained with an L1 loss predicts the median of what the demos did at that point. When
the wait is anywhere from 0 to 12 s, the median plan is "hold still", and the arm stops.

## Data conversion options

`python/convert_to_lerobot.py` options that came out of this work:

| Option | Effect |
|---|---|
| `--trim-idle SECONDS` | stretches where all joints move slower than `--still-speed` (3 deg/s) and last longer than SECONDS are thinned to SECONDS; slow drift is kept but played faster |
| `--max-claw-moves N` | drop demos with more than N claw moves (`2` removes retries) |
| `--max-duration`, `--exclude TEXT...` | drop long demos or named demos |

`--trim-idle 0.5` removes 43% of the steps (66,463 to 37,637); `--trim-idle 1` removes 33%
(to 44,258). I first estimated 10 to 20% for 0.5, which was far off.

## Runs

| # | Training data | Live result |
|---|---|---|
| 1 | `arm_act_40k`, untrimmed, 40k steps | reached the cube, then held still (plans under 1 deg, claw target equal to the current claw). The pose was 2.7 deg from a real demo's grasp pose. Cause: the variable pre-grasp wait |
| 2 | `arm_act_trim1`: `--trim-idle 1 --max-claw-moves 2`, 30k steps | the grasp happens (claw plan 70 to 110 or 120). After it, the arm only creeps at about 1 deg/s and never lifts. In one run the claw closed to 113, reopened to 84 and dithered at 84 to 102 |
| 3 | `--trim-idle 0.3` | the claw hunts between about 76 and 111 and never settles at 120; slow drift down, no lift |
| 4 | same pipeline, run with `--save-frames` | grasp at about 12 s (claw to about 105), then lift (shoulder_lift 106 to 92) and carry (shoulder_turn 112 to 128) in 13 to 20 s. The cube was carried away from the dish. From about 22 s the pose freezes (shoulder_turn about 127.8, shoulder_lift about 87) and the claw wanders between 87 and 106 without releasing |

Runner changes made along the way:

- `--min-move-deg` (default 1.5): servo writes only happen once the desired pose is that far from
  the last written pose. A PCA9685 step is about 0.42 deg and an MG996R has a deadband of about
  0.4 to 0.5 deg, so a loaded servo ignores tiny commands. Slow creep now accumulates into a move.
  In run 2 it did not make the arm lift, because the policy only commanded about 1 deg/s.
- `--save-frames DIR`: saves exactly what the server receives (resized to 320x180, BGR PNG) and
  the state, once per request, plus `states.jsonl`.
- The server's `--n-action-steps N` shortens the executed part of each chunk (untried).

## Diagnostics

### Do the images matter? (`python/probe_policy.py`)

Same joint angles with images from another demo, vs the same images with joint angles from
another demo, at three phases of 10 demos (checkpoint trained with `--trim-idle 0.3`):

| Moment | Change from image swap / change from state swap |
|---|---|
| mid-approach | 142% |
| 0.3 s before grasp | 139% |
| 2.5 s after grasp | 121% |

My first guess was that the policy ignored the images, because they were recorded at 1 fps and
held for about 20 samples. The probe disproved that.

With a demo's own state and images the model plans the right things: the claw closes by about
+36 deg before the grasp, and shoulder_lift drops about 11 deg after it. The weights can grasp
and lift, so the live failure is about the inputs it sees live, not about missing capability.

Live frames were checked by eye (orientation, colour, framing) and look the same as the
training frames.

### Does the carry find the dish? (`python/probe_carry.py`)

For each demo, at the moment just before the arm turns to the dish, the policy is given the joint
angles of one demo and the images of another:

- With its own joint angles and own images the planned shoulder_turn change correlates 0.99 with
  what the demo did.
- With another demo's images, the plan keeps the direction of the demo that owns the joint
  angles in about 85% of cases (chance is 50%) and gets smaller (about 19 deg to about 11 deg).
  Images change how far it turns, not which way.

Reading: the policy mostly looks up a similar demo by arm pose and replays that demo's carry. With
47 demos the pose alone nearly identifies a demo, so the model never had to learn where the dish
is. In run 4 the cube was grasped at a pose that matched no demo exactly, and the carry went the
wrong way. This is an interpretation of one set of numbers; the probe cannot measure performance
on unseen placements because all demos were in training.

## Learnings

1. Check whether the arm moved before trusting a log. Commanded angles are not measured angles.
2. Variable pauses in demos turn into "do nothing" with an L1 loss. Trimming still stretches fixed
   the grasp but not the pre-release hunt.
3. Drop retry demos (`--max-claw-moves 2`). They teach the policy to hesitate.
4. A policy that gets lift and carry right on its training demos can still fail live. Test the
   inputs that differ (images, pose combinations) before retraining.
5. Pose is a strong demo fingerprint. With varied cube and dish positions and about 50 demos,
   ACT mostly memorises, and images only modulate.
6. Use `--device cpu` for the server on this Mac; 60 ms is fast enough for 20 Hz with 20-step chunks.

## Ideas not yet tried

1. **More, decoupled demos.** About 100 in total, with the dish placed independently of the
   cube, recorded with images at 5 to 10 fps (background thread, 640x360).
2. **State noise at conversion time** (`--state-noise DEG`, jitter on the observed joint angles
   only), to make the pose a worse fingerprint and push the model to read the dish.
3. **Held-out evaluation.** Convert with `--exclude` for about 6 demos, retrain, and run the
   own-images check on those demos to measure generalisation to unseen placements.
4. Other checkpoints (010000, 020000), server `--n-action-steps 10`, and retraining with
   `--policy.chunk_size=20 --policy.n_action_steps=10`.
5. Re-include the retry demos (`170725`, `185019`; `--max-claw-moves 4 --exclude 185650`) if a
   missed grasp turns out to be the issue.
6. `--min-move-deg 4`, and a teleop lift under load, as a hardware check of the lift.

## Open hardware issues

- `[Errno 121] Remote I/O error` at the sleep move twice, after a "gamepad lost" stop at about
  62 s. A run that ended normally had no error. Suspects: a power or noise glitch, or the
  controller idling out after about a minute. `i2cdetect` shows the PCA9685 at 0x42.
- Place the arm at the rest pose by hand before powering the servo supply, because `wake()`
  assumes REST and writes it instantly.

## Command reference

```bash
# Convert
python -m handservos.data.convert_to_lerobot ../recordings_1227_0413 --repo-id local/arm_demos \
    --out-dir ./lerobot_data --trim-idle 0.3 --max-claw-moves 2

# Serve (Mac)
python -m handservos.policy.policy_server --checkpoint ./arm_act_trim0.3/checkpoints/030000/pretrained_model \
    --device cpu

# Run (Jetson)
python -m handservos.policy.run_policy --server http://MAC_IP:8000 --cameras csi usb \
    --pca9685-address 0x42 --gamepad-stop --save-frames ./live_frames

# Analyse demos and probe a checkpoint (Mac)
python -m handservos.data.analyze_demos ../recordings_1227_0413
python -m handservos.probes.probe_policy --checkpoint PATH --recordings ../recordings_1227_0413 --device cpu
python -m handservos.probes.probe_carry  --checkpoint PATH --recordings ../recordings_1227_0413 --device cpu
```

Adjust the folder arguments and the server port to your setup. See `python <script> --help`
for the full option lists.
