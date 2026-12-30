"""Step 2: several people, one Kalman filter each, and the Hungarian algorithm to tell them apart.

Two people cross and one walks behind a tree. The sensor misses some people,
adds false detections and never says who is who.
Run: python examples/simulation.py
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

DT = 0.2             # time between two frames (s)
SENSOR_NOISE = 0.3   # R: doubt about one measurement (m)
ACCELERATION = 0.6   # Q: people can speed up or turn (m/s^2)
GATE = 9.21          # squared Mahalanobis distance: keeps 99 % of the correct measurements
MIN_HITS = 3         # measurements needed before believing in a person
MAX_MISSES = 15      # frames without seeing someone before forgetting them (3 s)

F = np.array([[1, 0, DT, 0], [0, 1, 0, DT], [0, 0, 1, 0], [0, 0, 0, 1]])
H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
G = np.array([[DT**2 / 2, 0], [0, DT**2 / 2], [DT, 0], [0, DT]])
Q = G @ G.T * ACCELERATION**2
R = np.eye(2) * SENSOR_NOISE**2


class Person:
    """One person. State x = [east, north, east speed, north speed]."""

    def __init__(self, number, z):
        self.number = number
        self.x = np.array([z[0], z[1], 0.0, 0.0])
        self.P = np.diag([SENSOR_NOISE**2, SENSOR_NOISE**2, 1.5**2, 1.5**2])
        self.hits, self.misses = 1, 0

    def predict(self):
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def distance(self, z):
        """Gap between the measurement and the prediction, counted in doubts instead of meters."""
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        return y @ np.linalg.inv(S) @ y

    def correct(self, z):
        K = self.P @ H.T @ np.linalg.inv(H @ self.P @ H.T + R)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P
        self.hits, self.misses = self.hits + 1, 0


class Tracker:
    def __init__(self):
        self.people, self.next_number = [], 1

    @staticmethod
    def associate(group, measurements, free):
        """Which measurement belongs to whom? Finds the best split for everyone at once."""
        if not group or not free:
            return []
        cost = np.array([[p.distance(measurements[j]) for j in free] for p in group])
        rows, cols = linear_sum_assignment(np.minimum(cost, GATE * 10))
        return [(group[i], free[j]) for i, j in zip(rows, cols) if cost[i, j] < GATE]

    def update(self, measurements):
        """Processes one frame and returns the confirmed people."""
        for p in self.people:
            p.predict()
        # Confirmed people choose first, so that a false detection cannot steal a measurement
        free, seen = list(range(len(measurements))), set()
        for confirmed in (True, False):
            group = [p for p in self.people if (p.hits >= MIN_HITS) == confirmed]
            for p, j in self.associate(group, measurements, free):
                p.correct(measurements[j])
                free.remove(j)
                seen.add(p.number)
        for p in self.people:
            if p.number not in seen:
                p.misses += 1
        self.people = [p for p in self.people if p.misses <= (MAX_MISSES if p.hits >= MIN_HITS else 1)]
        for j in free:
            self.people.append(Person(self.next_number, measurements[j]))
            self.next_number += 1
        return [p for p in self.people if p.hits >= MIN_HITS]


def scene(seed=3, duration=24):
    rng = np.random.default_rng(seed)
    t = np.arange(0, duration, DT)
    truth = np.stack([np.c_[2 + 1.0 * t, 5 + 0.6 * t],
                      np.c_[2 + 1.0 * t, 19 - 0.6 * t],
                      np.c_[28 - 0.9 * t, 23 + 1.2 * np.sin(t / 4)]], axis=1)
    frames = []
    for k in range(len(t)):
        z = []
        for i in range(3):
            behind_tree = i == 2 and 9 < t[k] < 11
            if not behind_tree and rng.random() > 0.1:             # 10 % missed detections
                z.append(truth[k, i] + rng.normal(0, SENSOR_NOISE, 2))
        if rng.random() < 0.1:                                     # false detection
            z.append(rng.uniform([0, 0], [30, 26]))
        rng.shuffle(z)                                             # a detector gives no identity
        frames.append(np.array(z).reshape(-1, 2))
    return t, truth, frames


def evaluate(truth, frames):
    """Runs the tracker and records which number each real person carries."""
    tracker, paths, numbers, errors = Tracker(), {}, [[] for _ in range(truth.shape[1])], []
    for k, measurements in enumerate(frames):
        positions = {p.number: p.x[:2].copy() for p in tracker.update(measurements)}
        for n, xy in positions.items():
            paths.setdefault(n, []).append(xy)

        def gap(i, n):
            return np.linalg.norm(positions[n] - truth[k, i])
        taken = set()
        # Keep the previous number while it is still close, otherwise take the closest one
        for i, history in enumerate(numbers):
            if history and history[-1] in positions and gap(i, history[-1]) < 1.5:
                n = history[-1]
            else:
                close = [n for n in positions if n not in taken and gap(i, n) < 1.5]
                if not close:
                    continue
                n = min(close, key=lambda n: gap(i, n))
            taken.add(n)
            errors.append(gap(i, n))
            history.append(n)
    return paths, numbers, np.mean(errors)


def main():
    t, truth, frames = scene()
    paths, numbers, error = evaluate(truth, frames)
    for i, n in enumerate(numbers):
        switches = sum(a != b for a, b in zip(n, n[1:]))
        print(f"Person {i + 1}: number(s) {sorted(set(n))}, {switches} switch(es), "
              f"tracked {100 * len(n) / len(t):.0f} % of the time")
    print(f"Mean position error: {error:.2f} m")
    perfect = sum(all(len(set(n)) == 1 for n in evaluate(*scene(s)[1:])[1]) for s in range(200))
    print(f"Random scenes without any identity error: {perfect} / 200")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), sharex=True, sharey=True)
    axes[0].scatter(*np.concatenate(frames).T, s=9, color="#555")
    axes[0].set_title("What the sensor gives: points without identity")
    for (n, path), c in zip(paths.items(), ["#1f4fff", "#e3272d", "#12a150", "#b36b00", "#7a3cff"]):
        path = np.array(path)
        axes[1].plot(*path.T, color=c, lw=2.5)
        axes[1].annotate(f"no. {n}", path[-1], color=c, weight="bold", xytext=(6, 4), textcoords="offset points")
    axes[1].set_title("What the tracker gives: one path per person")
    for a in axes:
        a.set_xlabel("east (m)")
        a.set_aspect("equal")
        a.grid(alpha=.25)
    axes[0].set_ylabel("north (m)")
    fig.tight_layout()
    fig.savefig("simulation.png", dpi=110)
    print("Image saved: simulation.png")


if __name__ == "__main__":
    main()
