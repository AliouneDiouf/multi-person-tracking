"""Multi-person tracking in a video: a Kalman filter per person, position and appearance to tell them apart.

    tracker = Tracker()
    for each frame:
        people = tracker.update(image, boxes, scores)     # boxes: x1, y1, x2, y2 in pixels
        for p in people: p.number, p.box
"""
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

SURE = 0.4         # sure detection: it can create a new person
WEAK = 0.1         # weak detection: only used to avoid losing someone already tracked
MAX_COST = 0.75    # above this, the detection is not this person
MIN_HITS = 3       # detections needed before showing a number
MAX_MISSES = 30    # frames without seeing someone before forgetting them

# State: [center x, center y, width, height, speed x, speed y], in pixels and pixels per frame
F = np.eye(6)
F[0, 4] = F[1, 5] = 1
H = np.eye(4, 6)


def to_center(b):
    return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]])


def iou(a, b):
    """Shared area of two boxes divided by their total area. 1 = identical, 0 = apart."""
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    shared = max(0, x2 - x1) * max(0, y2 - y1)
    return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared)


def appearance(image, b):
    """Colors of the upper body, summed up as a histogram."""
    x1, y1, x2, y2 = (int(max(0, v)) for v in b)
    w, h = x2 - x1, y2 - y1
    top = image[y1 + h // 6:y1 + h // 2 + 1, x1 + w // 4:x2 - w // 4 + 1]
    if top.size == 0:
        return np.zeros((12, 6), np.float32)
    hist = cv2.calcHist([cv2.cvtColor(top, cv2.COLOR_BGR2HSV)], [0, 2], None, [12, 6], [0, 180, 0, 256])
    return cv2.normalize(hist, None, 1, 0, cv2.NORM_L1)


class CameraMotion:
    """Measures how the background moved between two images: shift, rotation and zoom."""

    def __init__(self):
        self.previous = None

    def measure(self, image, boxes):
        scale = 640 / image.shape[1]
        gray = cv2.cvtColor(cv2.resize(image, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
        previous, self.previous = self.previous, (gray, boxes)
        still = np.eye(2, 3)
        if previous is None:
            return still
        # Points of the background only: people move by themselves
        mask = np.full(previous[0].shape, 255, np.uint8)
        for x1, y1, x2, y2 in (np.asarray(previous[1]).reshape(-1, 4) * scale).astype(int):
            mask[max(0, y1):max(0, y2), max(0, x1):max(0, x2)] = 0
        points = cv2.goodFeaturesToTrack(previous[0], 400, 0.01, 8, mask=mask)
        if points is None:
            return still
        moved, ok, _ = cv2.calcOpticalFlowPyrLK(previous[0], gray, points, None)
        ok = ok.ravel() == 1
        if ok.sum() < 20:
            return still
        # RANSAC keeps the motion shared by most points and ignores the others
        A, agree = cv2.estimateAffinePartial2D(points[ok], moved[ok], ransacReprojThreshold=1.5)
        if A is None or agree.mean() < 0.3:
            return still
        A[:, 2] /= scale
        return A


class Person:
    def __init__(self, number, box, colors):
        self.number, self.colors = number, colors
        self.x = np.r_[to_center(box), 0, 0]
        h = self.x[3]
        self.P = np.diag([h / 10, h / 10, h / 10, h / 10, h / 15, h / 15]) ** 2
        self.hits, self.misses = 1, 0

    @property
    def box(self):
        x, y, w, h = self.x[:4]
        return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])

    def predict(self):
        h = self.x[3]      # doubts follow the size: someone close to the camera moves more on screen
        Q = np.diag([h / 40, h / 40, h / 40, h / 40, h / 120, h / 120]) ** 2
        self.x, self.P = F @ self.x, F @ self.P @ F.T + Q

    def follow_camera(self, A):
        """Moves the prediction and its doubt the way the background moved."""
        zoom = np.sqrt(np.linalg.det(A[:, :2]))
        M = np.zeros((6, 6))
        M[:2, :2] = M[4:, 4:] = A[:, :2]
        M[2, 2] = M[3, 3] = zoom
        self.x, self.P = M @ self.x, M @ self.P @ M.T
        self.x[:2] += A[:, 2]

    def correct(self, box, colors=None):
        """Fuses the prediction and the detection, each weighted by its own doubt."""
        R = np.eye(4) * (self.x[3] / 20) ** 2
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)
        self.x = self.x + K @ (to_center(box) - H @ self.x)
        self.P = (np.eye(6) - K @ H) @ self.P
        if colors is not None:
            self.colors = 0.9 * self.colors + 0.1 * colors
        self.hits, self.misses = self.hits + 1, 0


class Tracker:
    def __init__(self, use_appearance=True, use_camera=False):
        self.people, self.next_number, self.use_appearance = [], 1, use_appearance
        self.camera = CameraMotion() if use_camera else None      # worth using when the camera moves
        self.motion = np.eye(2, 3)      # last motion of the background

    def cost(self, p, box, colors):
        """How unlikely it is that this detection is this person: position, then colors."""
        overlap = iou(p.box, box)
        # After an absence the prediction is less precise: a box that is only close is accepted too
        gap = np.linalg.norm(p.x[:2] - to_center(box)[:2]) / p.x[3]
        position = min(1 - overlap, 0.4 + gap) if p.misses > 1 else 1 - overlap
        if colors is None or not self.use_appearance:
            return position
        color = cv2.compareHist(p.colors.astype(np.float32), colors, cv2.HISTCMP_BHATTACHARYYA)
        return 0.7 * position + 0.3 * color if position < 0.95 else 1.0

    def associate(self, group, detections):
        """detections: list of (box, colors). Returns the pairs, then the people and detections left over."""
        if not group or not detections:
            return [], group, detections
        c = np.array([[self.cost(p, *d) for d in detections] for p in group])
        pairs = [(i, j) for i, j in zip(*linear_sum_assignment(c)) if c[i, j] < MAX_COST]
        used_p, used_d = {i for i, _ in pairs}, {j for _, j in pairs}
        return ([(group[i], detections[j]) for i, j in pairs],
                [p for i, p in enumerate(group) if i not in used_p],
                [d for j, d in enumerate(detections) if j not in used_d])

    def update(self, image, boxes, scores):
        """Processes one frame and returns the people visible in it."""
        for p in self.people:
            p.predict()
        if self.camera:
            self.motion = self.camera.measure(image, boxes)
            for p in self.people:
                p.follow_camera(self.motion)
        sure = [(b, appearance(image, b)) for b, s in zip(boxes, scores) if s >= SURE]
        weak = [(b, None) for b, s in zip(boxes, scores) if WEAK <= s < SURE]
        known = [p for p in self.people if p.hits >= MIN_HITS]
        new = [p for p in self.people if p.hits < MIN_HITS]

        # 1. Known people take the sure detections
        a, lost, sure = self.associate(known, sure)
        # 2. Those left over try the weak detections (someone half hidden)
        b, lost, _ = self.associate(lost, weak)
        # 3. People not confirmed yet come last
        c, missed, sure = self.associate(new, sure)
        for p, (box, colors) in a + b + c:
            p.correct(box, colors)
        for p in lost + missed:
            p.misses += 1
        self.people = [p for p in self.people if p.misses <= (MAX_MISSES if p.hits >= MIN_HITS else 1)]
        for box, colors in sure:
            self.people.append(Person(self.next_number, box, colors))
            self.next_number += 1
        return [p for p in self.people if p.hits >= MIN_HITS and p.misses == 0]
