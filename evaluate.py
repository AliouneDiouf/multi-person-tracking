"""Step 4: measures the tracker on MOT17 with TrackEval, the tool used by the MOTChallenge.

Only the training videos are used, because the real identities of the test videos are not public.
Every method receives exactly the same YOLO detections.

Run: python evaluate.py path/to/MOT17.zip   (or the unzipped folder)
"""
import argparse
import configparser
import shutil
import zipfile
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from tracker import WEAK, Tracker


def unzip(path):
    """Extracts only what is needed: one copy of each training video."""
    folder = Path("MOT17_data")
    with zipfile.ZipFile(path) as z:
        wanted = [m for m in z.infolist() if "train/" in m.filename and "-FRCNN/" in m.filename and not m.is_dir()]
        for k, m in enumerate(wanted, 1):
            target = folder / m.filename
            if not target.exists() or target.stat().st_size != m.file_size:
                z.extract(m, folder)
            if k % 200 == 0 or k == len(wanted):
                print(f"\rUnzipping {k}/{len(wanted)}", end="", flush=True)
    print()
    return folder


def find_sequences(folder, only):
    """MOT17 stores each video three times, with different detections. The images are the same: keep one copy."""
    found = sorted(p.parent.parent for p in Path(folder).rglob("gt/gt.txt") if p.parent.parent.name.endswith("-FRCNN"))
    found = [s for s in found if (s / "img1").is_dir() and (not only or any(o in s.name for o in only))]
    if not found:
        raise SystemExit(f"No MOT17 training video found in {folder}. "
                         "Expected folders such as MOT17-02-FRCNN with img1/ and gt/gt.txt inside.")
    return found


def info(sequence):
    c = configparser.ConfigParser()
    c.read(sequence / "seqinfo.ini")
    return c["Sequence"]


def detect(sequence, model_name, size, cache):
    """YOLO on every image of a video, kept in a file so that later runs are fast."""
    path = cache / f"{sequence.name}_{Path(model_name).stem}_{size}.npz"
    if path.exists():
        return np.load(path)["d"]
    from ultralytics import YOLO
    model, rows = YOLO(model_name), []
    images = sorted((sequence / "img1").glob("*.jpg"))
    for k, image in enumerate(images, 1):
        r = model(str(image), classes=[0], conf=WEAK, imgsz=size, verbose=False)[0]
        rows += [[int(image.stem), *b] for b in r.boxes.data.cpu().numpy()[:, :5]]
        if k % 50 == 0 or k == len(images):
            print(f"\r  detection {k}/{len(images)}", end="", flush=True)
    print()
    cache.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, d=np.array(rows).reshape(-1, 6))
    return np.load(path)["d"]


def run_ours(sequence, detections, length, use_appearance, use_camera=False):
    tracker, rows = Tracker(use_appearance, use_camera), []
    for k in range(1, length + 1):
        d = detections[detections[:, 0] == k]
        image = cv2.imread(str(sequence / "img1" / f"{k:06d}.jpg"))
        rows += [(k, p.number, *p.box) for p in tracker.update(image, d[:, 1:5], d[:, 5])]
    return rows


def run_bytetrack(sequence, detections, length):
    """The reference, with the default settings of Ultralytics."""
    import ultralytics
    import yaml
    from ultralytics.engine.results import Boxes
    from ultralytics.trackers.byte_tracker import BYTETracker
    settings = Path(ultralytics.__file__).parent / "cfg/trackers/bytetrack.yaml"
    tracker = BYTETracker(SimpleNamespace(**yaml.safe_load(settings.read_text(encoding="utf-8"))))
    size, rows = (int(info(sequence)["imHeight"]), int(info(sequence)["imWidth"])), []
    for k in range(1, length + 1):
        d = detections[detections[:, 0] == k]
        boxes = Boxes(np.c_[d[:, 1:6], np.zeros(len(d))].astype(np.float32), size)
        rows += [(k, int(t[4]), *t[:4]) for t in tracker.update(boxes)]
    return rows


def score(sequences, lengths, work, methods):
    """HOTA, IDF1 and the others, computed by TrackEval."""
    import trackeval
    quiet = {"PRINT_CONFIG": False, "PRINT_RESULTS": False, "TIME_PROGRESS": False, "OUTPUT_SUMMARY": False,
             "OUTPUT_DETAILED": False, "PLOT_CURVES": False, "OUTPUT_EMPTY_CLASSES": False,
             "BREAK_ON_ERROR": True, "LOG_ON_ERROR": None}
    dataset = trackeval.datasets.MotChallenge2DBox({
        "PRINT_CONFIG": False, "GT_FOLDER": str(sequences[0].parent), "TRACKERS_FOLDER": str(work),
        "TRACKERS_TO_EVAL": methods, "SKIP_SPLIT_FOL": True,
        "SEQ_INFO": {s.name: n for s, n in zip(sequences, lengths)}})
    metrics = [trackeval.metrics.HOTA(), trackeval.metrics.CLEAR({"PRINT_CONFIG": False}),
               trackeval.metrics.Identity({"PRINT_CONFIG": False})]
    results, _ = trackeval.Evaluator(quiet).evaluate([dataset], metrics)
    results = results["MotChallenge2DBox"]

    def numbers(r):
        return [100 * np.mean(r["HOTA"]["HOTA"]), 100 * np.mean(r["HOTA"]["DetA"]), 100 * np.mean(r["HOTA"]["AssA"]),
                100 * r["Identity"]["IDF1"], 100 * r["CLEAR"]["MOTA"], int(r["CLEAR"]["IDSW"])]
    return {m: {s: numbers(r["pedestrian"]) for s, r in results[m].items()} for m in methods}


def table(first, rows):
    head = [first, "HOTA", "DetA", "AssA", "IDF1", "MOTA", "ID switches"]
    lines = ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"]
    return "\n".join(lines + ["| " + " | ".join([n] + [f"{x:.1f}" for x in v[:5]] + [str(v[5])]) + " |" for n, v in rows])


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("mot17", help="MOT17.zip, or the unzipped folder")
    a.add_argument("--model", default="yolo11n.pt", help="YOLO model, for example yolo11m.pt with a GPU")
    a.add_argument("--size", type=int, default=960, help="image size given to YOLO")
    a.add_argument("--only", nargs="*", help="only some videos, for example: --only 02 09")
    a = a.parse_args()
    folder = unzip(a.mot17) if a.mot17.lower().endswith(".zip") else a.mot17
    sequences = find_sequences(folder, a.only)
    lengths = [int(info(s)["seqLength"]) for s in sequences]
    work, cache = Path("mot17_results"), Path("mot17_detections")
    methods = {"ours": lambda *x: run_ours(*x, True), "ours + camera": lambda *x: run_ours(*x, True, True),
               "ours, position only": lambda *x: run_ours(*x, False),
               "ByteTrack": run_bytetrack}
    shutil.rmtree(work, ignore_errors=True)
    for s, n in zip(sequences, lengths):
        print(f"{s.name}, {n} images", flush=True)
        detections = detect(s, a.model, a.size, cache)
        for name, run in methods.items():
            path = work / name / "data" / f"{s.name}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w") as f:
                for k, i, x1, y1, x2, y2 in run(s, detections, n):
                    f.write(f"{k},{i},{x1 + 1:.2f},{y1 + 1:.2f},{x2 - x1:.2f},{y2 - y1:.2f},1,-1,-1,-1\n")
    print("Computing the scores...", flush=True)
    r = score(sequences, lengths, work, list(methods))
    videos = []
    for s in sequences:
        videos += [(f"{s.name.removesuffix('-FRCNN')}, {m}", r[m][s.name]) for m in ("ours", "ours + camera")]
    text = [f"# MOT17 training videos, {Path(a.model).stem} at {a.size} pixels", "",
            table("Method", [(m, r[m]["COMBINED_SEQ"]) for m in methods]), "", "## Video by video", "",
            table("Video", videos), "",
            "All methods receive the same detections. For all columns but the last, higher is better."]
    (work / "results.md").write_text("\n".join(text) + "\n", encoding="utf-8")
    print("\n" + "\n".join(text) + f"\n\nSaved in {work / 'results.md'}")


if __name__ == "__main__":
    main()
