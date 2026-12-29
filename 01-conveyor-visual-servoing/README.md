# 01 · Visual servoing onto dough on a conveyor

A gripper with a wrist camera (eye-in-hand) has to line up with a dough piece on a moving belt before
it descends. The belt's real speed is unknown to within ±25 %, pieces drift sideways and rotate, and
the camera image arrives late. The dough is modelled as rigid ellipsoids and the arm as a
kinematic Cartesian tool, which keeps the study on the estimation and latency question.

![Conveyor visual servoing](../media/conveyor_servo.gif)

## Setup

- **Scene (MuJoCo):** RGB-D wrist camera at 128×128, 15 Hz. Dough = ellipsoids with random size
  (45–75 mm half-length, 24–60 mm thick), orientation and colour, with neighbouring pieces in view.
  Belt speed 0.10 m/s nominal, true speed ±25 % unknown; lateral drift ±10 mm/s; spin ±0.1 rad/s.
- **Arm:** task-space tool with a 50 ms first-order lag, 0.4 m/s and 2 m/s² limits, as a cobot under
  Cartesian control.
- **Perception:** HSV segmentation → connected components → image moments for centroid and major axis →
  depth for the top surface and thickness (sets the grasp height). A blob cut by the image border is
  treated as lost.
- **Injected errors:** hand-eye calibration ±2 mm / ±1°, focal length ±3 %, timestamp error ±10 ms,
  latency jitter 0–20 ms, pixel noise, 2 mm depth noise.
- **Controllers:**
  1. look once, then move at nominal belt speed (open loop);
  2. image-based visual servoing (IBVS), proportional only;
  3. IBVS + Kalman filter estimating belt velocity, used as feed-forward;
  4. as 3, plus **timestamped latency compensation**: each image is fused at the time it was taken and
     the state is predicted forward to now.
- **Scale:** 40 pieces per point; 5 latencies × 4 controllers, 4 speed-error levels, and a no-calibration-error
  control: 1,280 grasps.

## Results

![Grasp error and success versus camera latency](fig_latency.png)

- **Latency compensation is the key.** At 100 ms latency, feed-forward without compensation has a median
  error of 13.8 mm (0 % success); with compensation, 1.6 mm (100 %). The uncompensated error starts at
  2 mm without latency and grows by about 11 mm per 100 ms, close to belt speed × latency (0.1 m/s × 100 ms = 10 mm).
- **Proportional IBVS cannot follow a moving target:** about 100 mm median error. A type-0 loop has a
  steady-state error on a ramp, and during the descent the piece leaves the image with nothing to predict it.
- **Look once, then move:** 35–50 mm median error, 61 mm at ±40 % speed error.
- Thickness error from depth < 0.5 mm median; median orientation error < 1° with latency compensation, 2–10° for the
  other controllers.

![Wrist camera view high and low](fig_wrist_cam.png)

## Run

```bash
MUJOCO_GL=egl python sweep.py      # all 1,280 grasps, ~15 min on 4 CPU cores -> results.json
MUJOCO_GL=egl python animate.py    # GIF above
```

`sim.py` scene, rendering and perception · `run.py` controllers and one grasp episode · `sweep.py` parameter sweep.
