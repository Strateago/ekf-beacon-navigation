# EKF localization and waypoint navigation with range beacons

Extended Kalman Filter written from scratch in Python/NumPy for a 2D mobile robot that measures its speed (10 Hz) and its distances to three known beacons (1 Hz), then uses the estimate to drive through a waypoint mission in closed loop. Done as an individual graded lab (TP) for the Kalman filtering course at ENSTA (Brest), November 2026.

![EKF vs dead reckoning on the same run](docs/ekf_vs_dead_reckoning.png)

*Black: true path. Blue: EKF with 95 % position ellipses. Orange: dead reckoning. Purple dots: instantaneous trilateration.*

## What is implemented

- **Model and simulator.** Variable-speed unicycle, state `(px, py, v, θ)`, input `(a, ω)`, Euler step of 0.1 s; Gaussian process and sensor noise drawn once per seed so that experiments share the same noise.
- **Observation model.** Speed plus any subset of beacon ranges, so the filter works with whatever measurements arrive at each step.
- **Jacobians.** Analytical `A` and `C` checked against central finite differences on 20 states (max error below 3e-9), plus a Taylor-residual check that matches the expected quadratic term.
- **EKF.** Correction with `numpy.linalg.solve` and the Joseph-form covariance update; covariances stay symmetric and positive definite on the whole run.
- **Closed-loop navigation.** The controller only sees the estimate (EKF or dead reckoning); the mission succeeds only if the *real* robot passes both waypoints within 0.9 m and stops within 0.6 m of the goal.
- **Measurement dropout.** Range measurements removed over a time window, both by replaying the same trajectory and by flying new missions, plus a 10-seed campaign.

## Results

Same seed, same noise, closed loop:

| Method | Position RMSE on [0, 30] s | Final distance to goal | Mission |
|---|---|---|---|
| Dead reckoning | 1.48 m | 3.70 m | failed |
| EKF | 0.20 m | 0.13 m | success |

On the same recorded run, the EKF position error is 0.17 m at the beacon dates, against 0.30 m for instantaneous trilateration.

Campaign over 10 seeds:

| Range measurements | Successful missions | Median RMSE |
|---|---|---|
| Always available | 10 / 10 | 0.17 m |
| Lost during [25, 32[ s | 10 / 10 | 0.20 m |
| Lost during [18, 32[ s | 9 / 10 | 0.32 m |

![Dropout from 25 s to 32 s](docs/dropout_25_32s.png)

During a dropout the position uncertainty grows (√trace(Γp) goes from 0.18 m to 0.55 m) and falls back as soon as the first range measurements return.

## Run

Requires Python 3 with NumPy and Matplotlib.

```bash
python3 tp_ekf.py --partie 4       # EKF on a recorded run
python3 tp_ekf.py --partie 5       # closed-loop missions, dead reckoning vs EKF
python3 tp_ekf.py --partie 6       # dropout experiments and 10-seed campaign
python3 tp_ekf.py --partie 6 --sans-affichage   # save figures to ./resultats without opening windows
```

The controller, reference trajectory generator, trilateration helper and plotting functions were provided with the assignment; the estimation, simulation, navigation and evaluation functions are my own work. Theory follows L. Jaulin's *Mobile robotics: Kalman filter* course.

## Stack

Python · NumPy · Matplotlib · state estimation
