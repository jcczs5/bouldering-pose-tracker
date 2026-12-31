# Climb Vision: Bouldering Pose Analyzer

![Python](https://img.shields.io/badge/Python-3.9%2B-blue) ![YOLO11-pose](https://img.shields.io/badge/Ultralytics-YOLO11--pose-purple) ![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green) ![tests](https://github.com/jcczs5/bouldering-pose-tracker/actions/workflows/test.yml/badge.svg) ![License](https://img.shields.io/badge/License-AGPL--3.0-lightgrey)

Film yourself on a boulder problem, run one command, and get back:

- 🦴 **Your skeleton in neon:** 17-joint pose tracking with a glow effect
- ✋ **Hand and foot trails** that show how each limb moved
- 🔢 **Automatic move detection:** every hold you grab is marked and numbered in order
- 🌈 **Body-centre path:** a colour-coded line of where your hips went over time
- 💪 **Straight-arm meter:** live elbow angles. Straight arms save energy, bent arms burn out.
- 📊 **Live stats panel:** timer, moves, foot placements, height gained, height profile
- 🗺️ **Beta map:** one image of the whole climb, with *you removed from the wall* and every hold in sequence

<!-- DEMO: record a climb, run the analyzer, turn a few seconds of climb_overlay.mp4 into a GIF
     (e.g. ezgif.com), save it as docs/demo.gif, then replace this comment with:
     ![demo](docs/demo.gif) -->

### Example beta map

![example beta map](docs/example_beta_map.jpg)

*Generated from a synthetic test clip: a photo of a person moved up a drawn wall in steps.*

**Status:** tried on synthetic clips and two 10-second clips of real people climbing. The skeleton followed the climber in both. On the clip checked by hand, there were 5 hand placements: the first version counted 11, and the current one counts 7 (all 5, plus 2 extra). That clip was also used to tune the fix, so expect some miscounts on new videos, mostly extra moves when the camera isn't fixed.

## Quick start

```bash
git clone https://github.com/jcczs5/bouldering-pose-tracker.git
cd bouldering-pose-tracker
python3 -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt

python climb_analyzer.py --source my_climb.mp4
```

The pose model (`yolo11n-pose.pt`, 6 MB) downloads automatically on the first run. Outputs go to `runs/climb/`:

| File | What it is |
|---|---|
| `climb_overlay.mp4` | the video with skeleton, trails, holds and stats panel |
| `beta_map.png` | the whole climb in one image (great as a thumbnail) |
| `contacts.csv` | every hold contact: time, limb, move number, position |
| `stats.json` | summary stats |

### Options

```bash
# Vertical video for TikTok / Reels / Shorts: stats card on top of the video
python climb_analyzer.py --source my_climb.mp4 --layout overlay

# More accurate (slower) model
python climb_analyzer.py --source my_climb.mp4 --weights yolo11s-pose.pt

# Live webcam
python climb_analyzer.py --source 0 --show

# Your height (makes the metre estimates better)
python climb_analyzer.py --source my_climb.mp4 --climber-height 1.68
```

Speed depends on your machine. On a CPU, expect a 1-minute clip to take several minutes. A GPU is much faster.

To upload: `climb_overlay.mp4` uses a basic codec. For the best quality on YouTube or Instagram, re-encode it:
```bash
ffmpeg -i runs/climb/climb_overlay.mp4 -c:v libx264 -crf 18 -preset veryfast -pix_fmt yuv420p upload.mp4
```

## Filming tips (makes a big difference)

1. **Use a tripod or prop your phone up.** The camera must not move, since hold detection uses positions in the frame.
2. **Fit the whole problem in the shot,** from start holds to top.
3. **Make yourself big enough.** You should be at least about a third of the frame height.
4. **Use good, even lighting and clothes that contrast with the wall.**
5. Landscape → use the default `side` layout. Portrait → use `--layout overlay`.

## How it works

```
video frame ─▶ YOLO11-pose ─▶ pick + track the climber ─▶ smooth keypoints
                                                             │
     ┌───────────────────────────┬─────────────────────────┼──────────────────────┐
     ▼                           ▼                         ▼                      ▼
 hand/foot positions      body centre (60% hips,      elbow angles        draw overlay + panel
 (hand = wrist pushed     40% shoulders)              (shoulder-elbow-       ─▶ climb_overlay.mp4
  along the forearm)          │                        wrist)
     │                        ▼
     ▼                  path + height profile
 contact detector ──────────────────────────────────────────────▶ beta_map.png
```

- **Pose estimation:** YOLO11-pose finds 17 body keypoints per person. If several people are in view, the climber is locked by tracking ID (ByteTrack), falling back to the largest person.
- **Smoothing:** an exponential moving average on each joint removes jitter, and a joint is held for a few frames if it's briefly lost behind the wall or your body.
- **Left/right fix:** from behind, YOLO sometimes swaps the climber's left and right sides for a few frames. Each frame is compared with the last one and swapped back if that fits much better.
- **Hidden hands:** a hand or foot YOLO is unsure about (below 65% confidence) can't register a hold.
- **Hold detection (`pose_utils.ContactDetector`):** a hand or foot counts as *planted* when it stays within a small radius for 0.35 s. A *new hold* is recorded when a limb plants far enough from its previous hold. Distances are measured in torso lengths, so it works at any zoom level. Re-gripping the same hold isn't counted twice.
- **Body centre:** approximated as 60% hip midpoint + 40% shoulder midpoint, coloured over time (blue → red).
- **Metre estimates:** your torso is about 30% of your height, which converts pixels to metres. These are rough estimates.
- **Beta map background:** the median of frames sampled across the climb. You move but the wall doesn't, so the median is the empty wall.

## Tests

The climbing logic is unit tested without any video or model:
```bash
pip install pytest
python -m pytest tests -v
```

## Limitations

- The camera must stay still.
- Climbers facing the wall are harder for pose models, so some left/right mix-ups may still get through.
- A hand resting still (chalking up, shaking out) can register as a hold.
- Height and distance are estimates from body proportions, not measurements.

## Ideas / future work

- **Compare attempts:** overlay the body-centre paths from two attempts or two climbers on one beta map.
- **Dyno detection:** flag moves where both hands leave the wall and body-centre speed spikes.
- **Hold detection model:** train a YOLO detector on climbing-hold images so the beta map can show which holds you skipped.
- **Side-view analysis:** with a side camera, measure how close your hips stay to the wall.

## License

AGPL-3.0, the same license as [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which this project builds on. See [LICENSE](LICENSE).
