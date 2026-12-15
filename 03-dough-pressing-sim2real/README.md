# 03 · Pressing elasto-plastic dough: PPO, domain randomisation and system identification

A flat tool on a robot's vertical axis presses a block of dough to a target thickness. The dough springs
back after release by an amount that depends on its stiffness and yield point, which the robot cannot
see: it has to infer them from the force–depth curve during the press. This study runs the whole
sim-to-real loop: train in a fast simulator, test on a more accurate "real" plant, identify, retrain.

![Two PPO policies on the same piece](../media/press_sim2real.gif)

## Model

- **Dough:** 60×60×36 mm block, MuJoCo 4.1 3-D flex FEM with the new **elasto-plastic** material
  (St. Venant–Kirchhoff elasticity + J2 / von Mises plasticity), Poisson ratio 0.45. Pressing leaves a
  permanent set; releasing gives springback.
- **Two fidelities, same material parameters:**
  - training sim: trilinear interpolated element, 2×2×1 cells (55 DOF), about 4,500 steps/s on one core;
  - "real plant": per-tetrahedron FEM on 144 vertices (433 DOF), about 450 steps/s, plus latency and sensor noise.
  For the same press the "real" dough is softer (peak force about 12.7 N vs 17.9 N) and springs back more.
- **Robot:** PD/impedance servo on the tool axis (K = 30 kN/m); the policy sends a speed command
  (≤ 30 mm/s) and a release signal at 50 Hz.
- **Observation (only what a cell has):** tool position, wrist force (noisy, biased), initial height from a
  camera/laser (noisy), target, time, and the last 3 samples. Material parameters are *not* observed.
- **Reward:** −0.5 per second; after release and 0.4 s settling, −2 × |thickness error in mm|, +4 if within
  ±0.4 mm; −10 and abort above 80 N.
- **Domain randomisation:** stiffness 30–120 kPa, yield strain 0.02–0.06, damping, friction, servo gain ±20 %,
  latency 0–40 ms, force noise 0.3 N and bias ±0.5 N, height noise 0.2 mm.

## PPO

Own PyTorch implementation: actor-critic 128×128, GAE λ = 0.95, clip 0.2, four CPU processes running MuJoCo,
64 pieces per iteration. 500 iterations in about 25 minutes on 4 cores; then 200 iterations of fine-tuning on the
identified ranges (about 14 minutes). The learned behaviour: press fast, read the force curve after contact,
over-press by the expected springback, release. Cycle time about 0.6 s.

![PPO training curves](fig_training.png)

## Results

Success = thickness after springback within ±0.4 mm of target; targets are 8–20 % compression.
Same test pieces for every method.

| Method | Training sim, randomised (200) | "Real" plant (100) | "Real" + run-to-run correction |
|---|---|---|---|
| Press straight to target | 30.5 % | 11 % | 35 % |
| Fixed over-press (re-tuned on 16 "real" pieces) | 40 % (tuned in sim) | 41 % | 35 % |
| Two-stroke (press, back off to zero force to measure springback, re-press) | 44 % | 24 % | 42 % (1.0 s cycle) |
| PPO, no randomisation | 37.5 % | 24 % | 35 % |
| PPO, randomised over guessed ranges | **69.5 %** | **8 %** | 46 % |
| PPO, randomised over identified ranges, seed 0 / 1 | | 39 % / 20 % | **60 % / 53 %** (0.6 s cycle) |

![Sim-to-real results](fig_sim2real.png)

1. **The best policy in simulation was the worst on the plant.** Randomised PPO dropped from 69.5 % to 8 %
   with a systematic +1.0 mm bias: it had learned "this force curve means this much springback", and the plant
   springs back more for the same force. Randomisation does not help if the ranges miss the real system.
2. **System identification (real-to-sim).** One standard probe press on each of 16 plant pieces (press 15 %,
   release, measure height); a grid search over the training sim's stiffness and yield to reproduce the forces at
   5/10/15 % and the springback. Result: the training sim needs about **0.53 × stiffness and 1.44 × yield strain**
   to match the plant. Retraining on those ranges (widened about 20 %) lifted single-piece success to 20–39 %.
   ![Identification](fig_calib.png)
3. **Run-to-run correction** (integral gain 0.3 on the thickness measured after each piece) removes most of the
   remaining bias, and is cheap on a line that already gauges thickness. Only the policy with identification,
   randomisation *and* correction reached **53–60 %**; the best scripted method with the same correction got 42 %
   with a 0.4 s longer cycle.
4. **Seeds matter.** Two seeds of the same setting give 39 % and 20 % single-piece, almost all bias
   (+0.46 vs +0.77 mm); with correction they converge to 60 % and 53 %. I trust the corrected numbers.

![Press frames and the force trace the policy sees](fig_press_frames.png)

## Limits

The "real plant" is a finer simulation, so this is a sim-to-sim transfer test of model error only: no
stickiness, no time-dependent relaxation, no real contact. MuJoCo's interpolated elements saturate around 27 %
permanent compression, hence the 8–20 % targets; larger deformation (sheeting, rolling) needs MPM (study 04).
One geometry, one axis, 1–2 seeds per configuration.

## Run

Needs `mujoco==4.1.0`.

```bash
DR=full SEED=0 ITERS=500 python ppo.py                                   # train with guessed ranges
python calib.py                                                          # identify from 16 probe presses
INIT=policies/ppo_full_s0.pt DR=calib TAG=calib_s0 ITERS=200 python ppo.py  # retrain on identified ranges
python evaluate.py real calib_s0+r2r naive twostroke                     # evaluate on the "real" plant
python figs.py && python fig_training.py && MUJOCO_GL=egl python animate.py
```

`dough.py` plant at each fidelity · `env.py` task and randomisation · `baselines.py` scripted controllers ·
`evaluate.py` fixed test sets and run-to-run correction · `policies/` trained PPO weights · `evals/` raw results.
Keep `OMP_NUM_THREADS=1`.
