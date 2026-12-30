"""Step 3: tracks the people of a real video. YOLO detects, tracker.py follows.

Run: python track_video.py vtest.avi
A folder of numbered images (000001.jpg, 000002.jpg...) works too. Add --moving-camera if the camera moves.
"""
import argparse
import os
from collections import defaultdict

import cv2
import numpy as np

from tracker import WEAK, Tracker


def detect(path, model):
    """YOLO on the whole video. The result is kept in a file, so that later runs are fast."""
    cache = f"{path}.{os.path.splitext(os.path.basename(model))[0]}.npz"
    if os.path.exists(cache):
        return np.load(cache)["d"]
    from ultralytics import YOLO
    rows = []
    for k, r in enumerate(YOLO(model)(path, stream=True, classes=[0], conf=WEAK, imgsz=960, verbose=False)):
        rows += [[k, *b] for b in r.boxes.data.cpu().numpy()[:, :5]]
        if k % 100 == 0:
            print(f"Detection: frame {k}", flush=True)
    rows = np.array(rows).reshape(-1, 6)
    np.savez_compressed(cache, d=rows)
    return rows


def color(n):
    return tuple(int(v) for v in cv2.cvtColor(np.uint8([[[n * 47 % 180, 220, 235]]]), cv2.COLOR_HSV2BGR)[0, 0])


def draw(image, people, paths):
    for p in people:
        x1, y1, x2, y2 = p.box.astype(int)
        c = color(p.number)
        cv2.polylines(image, [np.int32(paths[p.number][-40:])], False, c, 2, cv2.LINE_AA)
        cv2.rectangle(image, (x1, y1), (x2, y2), c, 2)
        cv2.rectangle(image, (x1, y1 - 20), (x1 + 14 + 11 * len(str(p.number)), y1), c, -1)
        cv2.putText(image, str(p.number), (x1 + 5, y1 - 5), 0, 0.55, (0, 0, 0), 2, cv2.LINE_AA)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("video", help="a video, or a folder of numbered images")
    a.add_argument("--output", default="tracked.mp4")
    a.add_argument("--model", default="yolo11n.pt")
    a.add_argument("--no-appearance", action="store_true", help="use the position only")
    a.add_argument("--moving-camera", action="store_true", help="measure and correct the motion of the camera")
    a = a.parse_args()
    a.video = a.video.rstrip("/\\")
    video = cv2.VideoCapture(os.path.join(a.video, "%06d.jpg") if os.path.isdir(a.video) else a.video)
    if not video.isOpened():
        raise SystemExit(f"Cannot open {a.video}")
    detections = detect(a.video, a.model)
    tracker, paths, writer, k = Tracker(not a.no_appearance, a.moving_camera), defaultdict(list), None, 0
    while True:
        ok, image = video.read()
        if not ok:
            break
        d = detections[detections[:, 0] == k]
        people = tracker.update(image, d[:, 1:5], d[:, 5])
        if a.moving_camera:      # the paths already drawn follow the background
            A = tracker.motion
            paths.update({n: [tuple(A[:, :2] @ q + A[:, 2]) for q in path[-40:]] for n, path in paths.items()})
        for p in people:
            paths[p.number].append((p.x[0], p.box[3]))
        draw(image, people, paths)
        if writer is None:
            writer = cv2.VideoWriter(a.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                     video.get(cv2.CAP_PROP_FPS) or 25, image.shape[1::-1])
        writer.write(image)
        k += 1
    if writer:
        writer.release()
    print(f"{k} frames, {len(paths)} numbers given. Video saved: {a.output}")


if __name__ == "__main__":
    main()
