# Bouldering 3D Pose

Turn a fixed-camera video of someone bouldering into a 3D reconstruction of the climber and the holds they use.

> **Status: early prototype.** Stage 1 (2D tracking) works on real footage. The 3D stages are next.

## Plan

1. **2D pose** (done): whole-body keypoints per frame, including hands and feet.
2. **2D smoothing** (done): Kalman filter + RTS smoother. The filter predicts each joint's next position, blends it with the detector, and the backward pass uses future frames too.
3. **Contacts and holds**: hands/feet that stay still are on a hold. Clustering contact positions gives the holds.
4. **3D**: each hold gives a ray from the camera. Intersecting the rays with the wall plane places the holds in 3D. The body is then fitted in 3D by minimising reprojection error, with constant bone lengths and hands/feet pinned to holds during contacts.
5. **Verify**: reprojection error, contact slip and bone-length spread.

## Requirements

- Python 3.10 or newer
- `pip install -r requirements.txt` (NumPy, OpenCV, rtmlib, onnxruntime)

The rtmlib models are downloaded to `~/.cache/rtmlib` on first run. Everything runs on CPU.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python detect.py climb.mp4                              # -> climb_kp2d.npz
python smooth2d.py climb_kp2d.npz                       # -> climb_kp2d_smooth.npz
python overlay.py climb_kp2d_smooth.npz --side-by-side  # -> climb_kp2d_smooth_overlay.mp4
```

Detection is the slow step (about 1.5 frames/s on CPU), so it is saved separately. Smoothing and the overlay rerun in seconds while you tune. Every script's `--help` explains its settings.

## The scripts

### `detect.py`: video to 2D keypoints

Runs RTMW whole-body (via rtmlib) on every frame: 133 points, of which the body, feet and hands are used. If several people are in view, it keeps the climber. Useful options: `--mode lightweight|balanced|performance`, `--stride N`, `--max-frames N` for a quick test.

### `smooth2d.py`: clean up the tracks

1. **Left/right fix.** Detectors sometimes swap the climber's left and right limbs for a few frames. A Viterbi pass per limb pair finds short swapped runs (sudden jumps that undo each other) and swaps them back. A long-lasting disagreement is left to the detector.
2. **Kalman filter.** Constant-velocity model per joint. Each detection's weight depends on its confidence. Detections far from the prediction are rejected as outliers, and the track coasts through occlusions.
3. **RTS smoother.** A backward pass, so there is no lag and gaps get a smooth curve.

Settings are in torso lengths, so they don't depend on the climber's distance from the camera. The output also stores each joint's uncertainty per frame, for the 3D stage.

| Problem | Try |
|---|---|
| Too jittery | lower `--q` (default 200) |
| Lags behind fast moves, too many red crosses | raise `--q` |
| Real left/right swaps survive | lower `--swap-prior` (default 5) |

### `overlay.py`: check the result

Draws the track on the video. In `--side-by-side` mode, raw detections are on the left and the smoothed track on the right. Grey dots are accepted detections, red crosses are rejected ones. The skeleton fades where the smoother is unsure.

## Tests

```bash
python -m tests.test_smooth2d
```

Synthetic tracks with known truth: noise reduction, outlier rejection, gap bridging, confidence weighting and left/right swap correction.

## Data format

`.npz` files with `kpts (T, K, 2)` pixel coordinates (NaN = missing), `scores (T, K)`, `frames (T,)` video frame indices, and metadata (video, fps, size, skeleton, detector). Smoothed files also hold `std`, `used`, `swapped` and the raw detections. See [track_io.py](track_io.py).

## Known limitations

- **Fixed camera only.** Holds come from stationary points, which only works if the camera doesn't move.
- **One climber.** Others in frame are ignored, but the tracker can jump to them if the climber is hidden.
- **Occluded limbs.** When a hand is hidden behind the body, the detector still guesses a position. Low confidence and outlier gating catch most of these.

## Project layout

```
detect.py        video -> raw 2D keypoints (rtmlib)
smooth2d.py      left/right fix, Kalman filter, RTS smoother
overlay.py       draw tracks on the video
skeletons.py     keypoint layout, bones, contact joints, left/right pairs
track_io.py      .npz format
tests/
  test_smooth2d.py
```

## Privacy

These are videos of real people. If this becomes a hosted service, delete uploads after processing and be upfront about retention.
