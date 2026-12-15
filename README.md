# Dough manipulation in simulation

**Robot control, reinforcement learning and imitation learning for handling soft, variable food material.**

Dough is a hard material for robots: it is soft, it flows, it springs back by an amount you can't see,
and every batch is a bit different. This repository is a set of small, self-contained simulation
studies that each take one piece of that problem, compare learned policies against classical
controllers on the same test set, and report what worked and what did not.

![Two PPO policies press the same dough piece on the high-fidelity plant](media/press_sim2real.gif)

*PPO pressing elasto-plastic FEM dough to a target thickness in MuJoCo 4.1. Left: trained with domain
randomisation over guessed material ranges. Right: retrained after system identification from 16 probe presses.*

## Studies

| | Study | Methods | Headline result |
|---|---|---|---|
| 01 | [Conveyor visual servoing](01-conveyor-visual-servoing/) | eye-in-hand IBVS, Kalman filter, latency compensation, MuJoCo RGB-D | timestamped latency compensation: **1.7 mm** median grasp error, 100 % success for 0–300 ms camera latency; 14 mm without it at 100 ms |
| 02 | [Two-arm stretching](02-dough-stretching-rl-imitation/) | viscoplastic necking model, stress feedback, online identification, **PPO**, **behaviour cloning**, **flow matching** | stress loop is **40 % faster** than a fixed program at the same tear rate; PPO cuts tearing from 9.6 % to 1.6 % at the same cycle time |
| 03 | [Pressing, sim-to-real](03-dough-pressing-sim2real/) | MuJoCo 4.1 elasto-plastic FEM, **PPO + domain randomisation**, **system identification**, run-to-run correction | sim 70 % → "real" 8 % → **53–60 %** after identification and run-to-run correction (best scripted: 42 %) |
| 04 | [GPU MPM dough handling](04-gpu-mpm-dough-handling/) | Genesis MPM on GPU / Google Colab, ILC, multi-fidelity Bayesian optimisation, Gaussian-process identification | iterative learning control matched CMA-ES grasp quality with **40 instead of 192** high-fidelity trials |

<table>
<tr>
<td width="50%"><img src="media/stretch_necking.gif" alt="Necking and tearing under a fixed program versus a stress loop"><br><sub>02: a fixed-speed program tears the piece at its thin spot; the stress loop reaches 2.5x.</sub></td>
<td width="50%"><img src="media/conveyor_servo.gif" alt="Wrist-camera gripper aligning with dough on a conveyor"><br><sub>01: same belt, same 100 ms latency, with and without timestamped latency compensation.</sub></td>
</tr>
<tr>
<td width="50%"><img src="media/mpm_dualarm.gif" alt="Dual-arm scoop in Genesis MPM"><br><sub>04: GPU MPM. Best single scoop of 384 tries drops medium-soft dough; spatula plus backstop lifts it 16/16.</sub></td>
<td width="50%"><img src="media/mpm_probe.gif" alt="Press and push probe"><br><sub>04: press-and-push probe before grasping, used to identify stiffness, yield and friction.</sub></td>
</tr>
</table>

## What I took away

1. **Identify first, then randomise around what you identified.** A PPO policy that scored 70 % in its
   training simulator dropped to 8 % on a ten-times finer FEM plant, because its randomisation ranges did
   not contain the real springback. Sixteen probe presses fixed the ranges (study 03).
2. **Latency is often the whole error.** Without timestamps, the grasp error on a moving belt was almost
   exactly belt speed × camera latency (study 01).
3. **Learning has to beat a good baseline, not a bad one.** PPO clearly beat a fixed program, but a
   simple stress-feedback loop was as good or better on stretching (study 02), and several learned
   methods lost to a robust fixed program in the MPM study (04). Those results are reported as they are.
4. **A demonstrator who feels something the robot can't measure is hard to imitate.** Behaviour cloning
   and flow matching stayed 4–12 % below a demonstrator with access to the true dough strength (study 02).

## Scope

Everything here is simulation. In study 03 the "real plant" is a finer finite-element model with
latency and sensor noise, so the transfer is sim-to-sim and models only the *model-error* part of the
gap. Dough parameters are set to plausible orders of magnitude and literature data, not measured on a
production line. Each study's README lists its own limits.

## Running

Python 3.10+. Each study folder runs on its own; see its README for the exact commands.

```bash
pip install -r requirements.txt
cd 03-dough-pressing-sim2real
MUJOCO_GL=egl python evaluate.py real calib_s0+r2r     # evaluate a trained policy on the "real" plant
MUJOCO_GL=egl python animate.py                         # re-create the GIF above
```

Studies 01–03 were run on a 4-core CPU without a GPU (PPO training 25 min or less). Study 04 used a
laptop GPU and Google Colab.

## Layout

- `01-conveyor-visual-servoing/`: MuJoCo scene, perception, four controllers, latency sweep
- `02-dough-stretching-rl-imitation/`: 1-D viscoplastic rod, stress loop, PPO, behaviour cloning, flow matching
- `03-dough-pressing-sim2real/`: MuJoCo 4.1 FEM dough, PPO, system identification, evaluation, trained policies
- `04-gpu-mpm-dough-handling/`: Genesis MPM study, results and figures
- `media/`: animations and headline figures

MIT licence.
