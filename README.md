# Bouldering 3D Pose

Turn a video of someone bouldering into a 3D skeleton you can orbit, step through frame by frame, and overlay on the original footage.

For now everything runs locally: three Python scripts turn a video into JSON, and a single-page Three.js viewer plays it back. The long-term goal is a website where climbers upload a clip and get the 3D reconstruction back (see [Roadmap](#roadmap)).

> **Status: early prototype.** The pipeline has been tested on synthetic data with known ground truth, but not yet on real climbing footage. Expect to tune the settings (see [Tuning the smoothing](#tuning-the-smoothing)).

## New pipeline (`climb3d/`, in progress)

A rewrite that works in 2D first and lifts to 3D later. Stage 1 (2D) is done:

```bash
pip install -r requirements.txt
python -m climb3d.detect climb.mp4                 # whole-body 2D keypoints -> climb_kp2d.npz
python -m climb3d.smooth2d climb_kp2d.npz          # Kalman + RTS smoother -> climb_kp2d_smooth.npz
python -m climb3d.overlay climb_kp2d_smooth.npz --side-by-side   # raw vs smoothed video
python -m tests.test_smooth2d                      # synthetic checks for the smoother
```

`smooth2d` fixes left/right limb mix-ups (Viterbi per limb pair), then runs a
confidence-weighted constant-velocity Kalman filter with outlier gating, and an RTS
backward pass (zero lag, bridges occlusions). It keeps a per-joint uncertainty for the
3D stage. Each script's `--help` explains the settings. Next: contact detection, holds,
3D. The scripts below are the old pipeline.

## How it works

```
climb.mp4
   |  pose_extract.py      MediaPipe PoseLandmarker: 33 joints per frame
   v                       (3D body-centred "world" joints + 2D image landmarks)
climb_pose.json
   |  add_translation.py   solves where the body is in front of a fixed camera
   v
climb_pose_cam.json
   |  smooth.py            outlier removal, gap filling, zero-lag smoothing,
   v                       bone-length fix, depth smoothing
climb_pose_smooth.json  --->  viewer.html  (optionally with the original video)
```

## Requirements

- Python 3.9 or newer, with a version your MediaPipe release supports
- `pip install -r requirements.txt` (MediaPipe and OpenCV; NumPy comes with them)
- A modern browser with WebGL for the viewer. The viewer loads Three.js from the jsDelivr CDN, so it needs an internet connection.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python pose_extract.py climb.mp4 --preview     # -> climb_pose.json, climb_pose_preview.mp4
python add_translation.py climb_pose.json      # -> climb_pose_cam.json
python smooth.py climb_pose_cam.json           # -> climb_pose_smooth.json
```

Then open `viewer.html` (double-click it) and drop in `climb_pose_smooth.json`, plus the original video if you want the side-by-side or overlay views. If your browser blocks the CDN imports on a `file://` page, serve the folder instead:

```bash
python3 -m http.server      # then visit http://localhost:8000/viewer.html
```

Keep `smooth.py` and `add_translation.py` in the same folder, since `smooth.py` imports from it.

## The scripts

### `pose_extract.py`: video to joints

Runs MediaPipe's PoseLandmarker over every frame and saves, per frame, the 33 landmarks as both 3D world coordinates and 2D image coordinates, each with a visibility score.

| Option | Default | Meaning |
|---|---|---|
| `-o, --output` | `<video>_pose.json` | output path |
| `--model` | `heavy` | `lite`, `full` or `heavy`; heavy is the most accurate and fine for offline use |
| `--stride` | `1` | process every Nth frame |
| `--preview` | off | also write an mp4 with the 2D skeleton drawn on it (orange bones = low confidence) |
| `--model-dir` | `~/.cache/mediapipe_models` | where the model file is cached; downloaded on first run |

Watch the preview video before anything else: it shows how well the model copes with your clip.

### `add_translation.py`: put the body in camera space

MediaPipe's 3D joints are centred on the hips, so on their own the skeleton never moves across the frame. This script finds, for each frame, the translation that makes the 3D skeleton project onto the 2D landmarks of a pinhole camera. The camera is then the origin and the climber moves in front of it. **Fixed camera only.**

| Option | Default | Meaning |
|---|---|---|
| `--focal-px` | n/a | focal length in pixels (overrides `--focal-scale`) |
| `--focal-scale` | `0.75` | focal length as a multiple of the longer frame side (about right for a phone's main camera) |
| `--min-vis` | `0.5` | joints below this visibility are ignored in the fit |
| `-o, --output` | `<name>_cam.json` | output path |

The focal length matters for depth: the fitted distance scales linearly with it. Stand a measured distance from the camera, compare with the script's `depth (tz)` line, and rescale: `--focal-px` = current focal x (true distance / reported distance). Side-to-side and up-and-down motion is much less sensitive to it.

<details>
<summary>The math, briefly</summary>

A point at `(X+tx, Y+ty, Z+tz)` in camera space lands at pixel `u = f(X+tx)/(Z+tz)`, `v = f(Y+ty)/(Z+tz)`. Multiplying through by the denominator makes this linear in the unknown translation:

```
f*tx - u*tz = u*Z - f*X
f*ty - v*tz = v*Z - f*Y
```

Each confident joint gives two such equations, so ~20 joints give ~40 equations for 3 unknowns, solved by visibility-weighted least squares. Depth comes from comparing the skeleton's known size in metres with its size in pixels, which is why it is the noisiest axis. The fit assumes no rotation (MediaPipe's world axes roughly match the camera's) and no lens distortion.
</details>

### `smooth.py`: clean up the tracking

Runs offline over the whole clip, so nothing lags behind the video.

1. **Mask**: joints below `--min-vis`, and undetected frames, count as missing.
2. **Outliers**: a Hampel filter (rolling median + MAD) removes isolated jumps, such as a limb flipping for a few frames.
3. **Gaps**: gaps up to `--max-gap-sec` are linearly interpolated; longer ones stay empty.
4. **Smooth**: a One Euro filter is run forward and backward and averaged, which cancels its lag. It smooths heavily when a joint is slow and lightly when it is fast. The 3D joints and 2D landmarks are filtered separately, in units of torso lengths so the settings don't depend on distance from the camera.
5. **Bones**: every bone is rescaled to its median length for the clip, rebuilding the body outward from the hips.
6. **Translation**: re-solved from the cleaned joints. Depth is smoothed much harder than x/y, then x/y are re-solved with that depth held fixed so the overlay stays aligned with the video.

The output keeps the raw data too (`raw_*` fields), so the viewer can compare the two, and running `smooth.py` on its own output re-processes the raw data rather than stacking passes. In the output, a joint's confidence is `0.45` if it was interpolated and `0.20` if it was held from the nearest good frame; the viewer fades both.

It prints how much jitter dropped, how many samples were removed or filled, and the change in limb-length variation.

## The viewer

`viewer.html` is a single file with no build step.

- **Load** a pose JSON (`*_smooth.json`, `*_cam.json`, or plain `*_pose.json`) and optionally the original video, by buttons or drag-and-drop.
- **Playback**: Space plays/pauses, left/right arrows step one frame, the slider scrubs, and speed goes from 0.25x to 2x. With a video loaded, the video is the clock, so the skeleton stays in sync.
- **View mode**
  - *Body-centered*: the raw hip-centred skeleton. The grid is only a reference, not the real floor or wall.
  - *Camera space* (needs `*_cam.json` or later): the camera's field of view at the origin, the climber moving in front of it, and the hip path as a green line.
  - *Overlay on video* (needs camera data and a video): the video plays underneath and the skeleton is drawn over it with a matching field of view. The orbit controls are locked in this mode.
- **Source** (needs `*_smooth.json`): *Smoothed*, *Raw*, or *Both*, which draws the raw tracking as a thin red ghost over the smoothed skeleton, with a red raw hip path in camera space.
- **Colours**: left limbs blue, right orange, torso grey. Faded joints are low confidence or filled in.

## Data format

Each stage adds fields to the same JSON structure.

```jsonc
{
  "meta": {
    "video": "climb.mp4", "fps": 30, "width": 1080, "height": 1920, "frame_count": 900, "stride": 1,
    "model": "heavy", "landmark_names": [...], "connections": [...],
    "camera":    { "focal_px": 1440, ... },     // added by add_translation.py
    "smoothing": { ... }                         // added by smooth.py (settings used)
  },
  "frames": [
    {
      "i": 0, "t": 0.0, "detected": true,
      "world":  [[x, y, z, visibility], ...],    // 33 joints, metres, origin at the hip centre
      "image":  [[x, y, z, visibility], ...],    // x, y normalised 0..1 in the frame
      "cam":     [[x, y, z], ...],               // 33 joints in camera space, metres   (add_translation.py)
      "hip_cam": [x, y, z],                      // hip centre in camera space          (add_translation.py)
      "raw_world": ..., "raw_image": ..., "raw_cam": ..., "raw_hip_cam": ...   // pre-smoothing copies (smooth.py)
    }
  ]
}
```

In `smooth.py` output, `world`, `image`, `cam` and `hip_cam` are the cleaned values and `raw_*` are the originals. Frames with no usable pose have `"detected": false` and no pose fields.

### Coordinate conventions

- **`world`**: metres, origin at the hip centre, **+y down**, +z away from the camera (MediaPipe's convention).
- **`cam`**: OpenCV camera convention, with the camera at the origin looking down +z: x right, y down, z forward.
- **Three.js**: the viewer draws `(x, -y, -z)` to turn y-down/z-away into y-up.
- **Landmarks**: MediaPipe's 33 indices. 0-10 are the face, 11/12 shoulders, 13/14 elbows, 15/16 wrists, 23/24 hips, 25/26 knees, 27/28 ankles, 29/30 heels, 31/32 foot tips. Odd indices are the left side, even the right.

## Tuning the smoothing

The defaults are starting points. Judge the result by eye with the viewer's *Both* view: lower jitter is also what over-smoothing looks like.

| Symptom | Try |
|---|---|
| Still shaky when the climber is holding still | lower `--min-cutoff` (default 1.0) |
| Fast moves (dynos, lunges) look mushy or late | raise `--beta` (default 2.0) |
| Lots of joints faded for no clear reason | raise `--outlier-sigmas` (default 5.0) |
| Real glitches survive | lower `--outlier-sigmas`, or shrink `--outlier-window-sec` |
| Depth (distance from camera) wobbles | lower `--depth-cutoff` (default 0.4 Hz) |
| Longer dropouts should be bridged | raise `--max-gap-sec` (default 0.3) |

## Known limitations

- **Fixed camera only.** If the camera pans, zooms or follows the climber, camera-space positions mix the climber's motion with the camera's. Handling that needs camera-motion estimation (see the roadmap).
- **Depth is a guess.** One camera can't measure distance directly, so depth comes from the skeleton's assumed size and the focal length. Treat absolute distance and distance from the wall as approximate.
- **Hard poses.** Inverted poses, heel hooks and heavy self-occlusion are far from MediaPipe's typical training data. Limbs can flip left/right for longer than the cleanup can fix.
- **One person.** If a spotter is in frame, the tracker may lock onto the wrong person.
- **Approximate rotation.** The translation fit assumes MediaPipe's world axes line up with the camera's. If the skeleton looks tilted, a full rotation + translation solve (`cv2.solvePnP`) is the next step.
- **"Up" is not gravity.** If the phone was tilted, camera-space y isn't vertical.
- **Tested on synthetic data only so far.** Real MediaPipe noise differs from the noise used in testing.

## Roadmap

Planned next steps, in rough order:

1. **Contact-based stabilisation.** Detect hands and feet that are on a hold and stationary, and pin them in place; the rest of the body follows.
2. **Wall-plane constraint.** Fit a plane through the contact points to get wall coordinates (along, up, and distance from the wall) and snap depth to it.
3. **Better models.** Try mesh-recovery models (WHAM, GVHMR, TRAM and similar), which also estimate camera motion and global trajectory. Check each model's licence, and the SMPL body model's, before any commercial use.
4. **Web app.** Upload via presigned URLs, a job queue, a serverless GPU worker, and the viewer embedded in a site. Cap video length and resolution to control cost.

## Privacy

These are videos of real people. If this becomes a hosted service, delete uploads after processing and be upfront about retention.

## Project layout

```
pose_extract.py      video -> per-frame joints
add_translation.py   joints -> camera-space positions (fixed camera)
smooth.py            cleanup and smoothing
viewer.html          3D viewer (single file, Three.js from a CDN)
requirements.txt     mediapipe, opencv-python
```
