# Multi-Person Tracking

**Give every person in a video a number, and keep it when they cross or disappear for a moment.** The tracker is written from scratch with a Kalman filter and the Hungarian algorithm, on top of YOLO detections.

![People tracked in a street scene: numbers 3 and 14 cross behind a post and keep their numbers](docs/demo.gif)

*Persons 3 and 14 cross behind the post and keep their numbers.*

> **Work in progress.** The tracker runs on real videos. Its evaluation on the MOT17 benchmark (HOTA, IDF1) is the next step, so there is no accuracy claim here yet.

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

The project is built in three steps, from the simplest to the complete tracker.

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

The result is saved in `tracked.mp4`. Detections are cached, so later runs are fast. Use `--no-appearance` to see what the colors bring, and `--model` to try another YOLO model.

## Use it in your own code

```python
from tracker import Tracker

tracker = Tracker()
for image, boxes, scores in my_detections:      # boxes: x1, y1, x2, y2 in pixels
    for person in tracker.update(image, boxes, scores):
        print(person.number, person.box)
```

## Results so far

In simulation, over 200 random scenes, 178 have no identity error at all. Most of the others are swaps at the crossing: when two people are at the same place, the position alone cannot tell them apart. This is why the video version also uses clothing colors.

On real videos, nothing has been measured against a ground truth yet.

## Limits

- The settings were chosen on one video at 10 images per second. Another frame rate may need another `MAX_MISSES`.
- People dressed alike can still be swapped when they cross.
- The camera must not move: there is no compensation for its motion.
- Someone who leaves for more than 30 frames gets a new number.

## Next steps

- [ ] Evaluation on MOT17: HOTA, IDF1, comparison with ByteTrack on the same detections
- [ ] Compensation for a moving camera
- [ ] Stronger appearance features than color histograms

## Credits and license

The demo video is `vtest.avi`, from the [OpenCV samples](https://github.com/opencv/opencv/tree/4.x/samples/data). Detection uses [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), so this project is released under [AGPL-3.0](LICENSE).

## Author

**Alioune Badara Diouf**, R&D engineer in robotics, computer vision and AI agents. [Website](https://aliounediouf.github.io) · [GitHub](https://github.com/AliouneDiouf)
