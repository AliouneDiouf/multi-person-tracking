# Multi-Person Tracking

**Give every person in a video a number, and keep it when they cross or disappear for a moment.** The tracker is written from scratch with a Kalman filter and the Hungarian algorithm, on top of YOLO detections.

![People tracked in a street scene: numbers 3 and 14 cross behind a post and keep their numbers](docs/demo.gif)

*Persons 3 and 14 cross behind the post and keep their numbers.*

**On the MOT17 training videos, it makes less than half as many identity switches as ByteTrack with its default settings (296 against 635), from the same detections.** [See the results and their limits](#results-on-mot17).

## The problem

A detector such as YOLO finds people in each image, but it does not know who is who from one image to the next. It also misses people who are partly hidden. Tracking has to answer two questions:

1. **Where is each person?** Even when the detector is noisy or blind for a moment.
2. **Who is who?** Even when two people cross.

## How it works

```mermaid
flowchart LR
    A[Video frame] --> B[YOLO11<br/>boxes and scores]
    B --> C[Associate<br/>Hungarian algorithm]
    P[Kalman filter<br/>predicted boxes] --> C
    C -->|matched| D[Correct the person]
    C -->|person not seen| E[Keep the prediction<br/>forget after 30 frames]
    C -->|unknown detection| F[New person<br/>shown after 3 detections]
    D --> P
    E --> P
    F --> P
```

| Idea | What it does |
|---|---|
| **Prediction and detection are fused** | The Kalman filter weights each one by its own doubt. If the detection is missing, the prediction goes on alone |
| **Position and appearance are fused** | The cost of a match is 70 % box overlap (IoU) and 30 % difference in clothing colors |
| **Everyone is matched at once** | The Hungarian algorithm finds the cheapest split for the whole group, instead of letting each person take the closest box |
| **The camera motion is removed** (option) | Optical flow on the background gives the shift, rotation and zoom between two images. The predictions are moved the same way. This idea comes from [BoT-SORT](https://arxiv.org/abs/2206.14651) |
| **Weak detections are used too** | They never create a new person, but they help to keep someone who is half hidden. This idea comes from [ByteTrack](https://arxiv.org/abs/2110.06864) |

## Install

Python 3.10 or later.

```bash
git clone https://github.com/AliouneDiouf/multi-person-tracking.git
cd multi-person-tracking
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run

The project is built in four steps, from the simplest to the complete tracker.

**1. One person, one dimension.** The person is hidden for 3 seconds: watch the doubt grow, then shrink.

```bash
python examples/kalman_1d.py
```

**2. Three simulated people.** Two cross, one walks behind a tree, and the sensor adds errors.

```bash
python examples/simulation.py
```

![Left: sensor points without identity. Right: one path per person](docs/simulation.png)

**3. A real video.** The YOLO weights are downloaded at the first run.

```bash
wget https://raw.githubusercontent.com/opencv/opencv/4.x/samples/data/vtest.avi
python track_video.py vtest.avi
```

The result is saved in `tracked.mp4`. Detections are cached, so later runs are fast. Use `--no-appearance` to see what the colors bring, and `--model` to try another YOLO model. If the camera moves, add `--moving-camera`.

**4. The evaluation on MOT17.** Download `MOT17.zip` (5.5 GB) from [MOTChallenge](https://motchallenge.net/data/MOT17/). The program extracts what it needs.

```bash
python evaluate.py path/to/MOT17.zip --model yolo11m.pt
```

Use `--only 09` to try a single video first. A GPU is recommended for `yolo11m`.

## Use it in your own code

```python
from tracker import Tracker

tracker = Tracker()      # Tracker(use_camera=True) if the camera moves
for image, boxes, scores in my_detections:      # boxes: x1, y1, x2, y2 in pixels
    for person in tracker.update(image, boxes, scores):
        print(person.number, person.box)
```

## Results on MOT17

Seven videos, 5,316 images, scored with [TrackEval](https://github.com/JonathonLuiten/TrackEval). Within each table, every method receives exactly the same detections. HOTA is the overall score, DetA measures the detection and AssA the identities. Higher is better, except for the switches.

**With YOLO11m**

| Method | HOTA | DetA | AssA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|---|
| **This tracker + camera motion** | **46.3** | **41.8** | **51.5** | **56.0** | **45.2** | **296** |
| This tracker | 45.8 | 41.4 | 51.2 | 55.6 | 44.7 | 326 |
| This tracker, position only | 45.0 | 41.3 | 49.4 | 54.4 | 44.5 | 392 |
| ByteTrack | 43.1 | 41.1 | 45.6 | 51.6 | 44.1 | 635 |

**With YOLO11n** (without the camera motion correction, not measured yet)

| Method | HOTA | DetA | AssA | IDF1 | MOTA | ID switches |
|---|---|---|---|---|---|---|
| This tracker | 42.3 | **38.8** | 46.7 | 51.1 | **42.6** | **341** |
| This tracker, position only | **42.4** | **38.8** | **46.8** | **51.3** | **42.6** | 363 |
| ByteTrack | 40.9 | 38.4 | 44.0 | 48.9 | 42.4 | 594 |

What they show:

- The lead over ByteTrack holds with both detectors.
- Correcting the camera motion helps where the camera moves: on videos 05, 10, 11 and 13, switches go from 208 to 166. The largest gain is on video 10, from 93 to 57. On the three videos with a fixed camera it brings nothing, and even costs 12 switches on video 02, so it is an option to turn on when needed.
- Clothing colors help with YOLO11m, but bring nothing to HOTA with YOLO11n.
- Detection is a clear limit (DetA around 40). YOLO is used as it is, without training on MOT17.

How to read them:

- These are the **training** videos, because the identities of the test videos are not public. Nothing was trained on them, and the settings of the tracker were chosen on another video. The camera correction was added after seeing the first results, and kept because it helped here.
- ByteTrack is the Ultralytics version with its **default settings**. It could do better once tuned.
- They cannot be compared with the MOTChallenge leaderboard, which uses other videos and often stronger detectors.

<details>
<summary>With YOLO11m, video by video: without and with the camera correction</summary>

| Video | Camera | HOTA | AssA | IDF1 | ID switches |
|---|---|---|---|---|---|
| MOT17-02 | fixed | 36.0 → 35.1 | 41.2 → 38.7 | 42.9 → 41.9 | 66 → 78 |
| MOT17-04 | fixed | 48.8 → 48.8 | 58.4 → 58.4 | 58.0 → 58.0 | 24 → 24 |
| MOT17-05 | moving | 43.5 → 44.9 | 42.4 → 44.7 | 58.9 → 60.8 | 73 → 67 |
| MOT17-09 | fixed | 49.0 → 48.5 | 44.4 → 43.5 | 58.2 → 57.5 | 28 → 28 |
| MOT17-10 | moving | 43.2 → 46.5 | 40.7 → 45.7 | 56.2 → 59.1 | 93 → 57 |
| MOT17-11 | moving | 52.4 → 52.0 | 55.1 → 54.0 | 59.4 → 58.2 | 17 → 16 |
| MOT17-13 | moving | 42.6 → 44.0 | 49.0 → 51.0 | 56.9 → 58.9 | 25 → 26 |

</details>

In simulation, over 200 random scenes, 178 have no identity error at all. Most of the others are swaps at the crossing.

## Limits

- The settings were chosen on one video at 10 images per second. Another frame rate may need another `MAX_MISSES`.
- People dressed alike can still be swapped when they cross.
- The camera correction assumes that the background moves as one flat image. A nearby wall and a distant building do not move alike, so it stays approximate.
- Someone who leaves for more than 30 frames gets a new number.

## Next steps

- [x] Evaluation on MOT17: HOTA, IDF1, comparison with ByteTrack on the same detections
- [x] Compensation for a moving camera
- [ ] Stronger appearance features than color histograms

## Credits and license

The demo video is `vtest.avi`, from the [OpenCV samples](https://github.com/opencv/opencv/tree/4.x/samples/data). The evaluation uses the [MOT17](https://motchallenge.net/data/MOT17/) dataset, which is not included here. Detection uses [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), so this project is released under [AGPL-3.0](LICENSE).

## Author

**Alioune Badara Diouf**, R&D engineer in robotics, computer vision and AI agents. [Website](https://aliounediouf.github.io) · [GitHub](https://github.com/AliouneDiouf)
