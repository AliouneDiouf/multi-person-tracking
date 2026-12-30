"""Step 1: a Kalman filter on one person walking along a line.

The sensor is noisy and the person is hidden for 3 seconds.
Run: python examples/kalman_1d.py
"""
import numpy as np

rng = np.random.default_rng(0)
dt = 0.2
t = np.arange(0, 20, dt)
truth = 1.0 * t                                      # the person walks at 1 m/s
measurements = truth + rng.normal(0, 0.5, len(t))    # noisy sensor
measurements[50:65] = np.nan                         # hidden for 3 s

F = np.array([[1, dt], [0, 1]])                      # position = position + speed * dt
H = np.array([[1, 0]])                               # the sensor sees the position, not the speed
Q = 0.3**2 * np.array([[dt**4 / 4, dt**3 / 2], [dt**3 / 2, dt**2]])   # doubt about the motion model
R = np.array([[0.5**2]])                             # doubt about the sensor
x = np.array([0.0, 0.0])                             # position, speed
P = np.diag([1.0, 1.0])                              # initial doubt

estimates = []
for k, z in enumerate(measurements):
    # Predict: always
    x = F @ x
    P = F @ P @ F.T + Q

    # Correct: only when there is a measurement
    if not np.isnan(z):
        K = P @ H.T @ np.linalg.inv(H @ P @ H.T + R)
        x = x + K @ (z - H @ x)
        P = (np.eye(2) - K @ H) @ P

    estimates.append(x.copy())
    if k in (49, 57, 64, 65, 68):
        print(f"t = {t[k]:4.1f} s  doubt = {np.sqrt(P[0, 0]):.2f} m  {'hidden' if np.isnan(z) else 'visible'}")

estimates = np.array(estimates)
seen = ~np.isnan(measurements)
print(f"Sensor error    : {np.abs(measurements - truth)[seen].mean():.2f} m")
print(f"Filter error    : {np.abs(estimates[:, 0] - truth)[seen].mean():.2f} m")
print(f"Estimated speed : {estimates[-1, 1]:.2f} m/s (never measured)")
