# Dough manipulation in simulation

**Allen Li** · MSc Systems and Control, TU Delft · more projects: [robotics-control-portfolio](https://github.com/chorched/robotics-control-portfolio)

![The same dough piece twisted by a fixed program and with camera feedback, in simulation](media/twist_fixed_vs_feedback.gif)

*Newest study ([05](05-closed-loop-twisting/)), in simulation: two strands have to keep 2.8 ± 0.15 turns after release. On this piece the
fixed program ends at 2.59, camera feedback with springback prediction at 2.76. Over 64 random pieces: 35 against 58
successes. The piece is the median miss of the fixed program.*

Dough is soft, flows, springs back by an amount you can't see, and changes from batch to batch. The
studies below, all in simulation, isolate one problem each, with raw results and, except for study 04, runnable
code: camera feedback and learned policies for twisting, identification and PPO for pressing, feedback versus learned policies for
stretching, and latency-compensated visual servoing on a conveyor.

![Twisting, soft-finger grasping, dual-arm scooping and rolling dough in GPU MPM simulation](media/hero_dough_skills.gif)

*Study 04: 3-D material-point-method (MPM) simulations in Genesis, run on a laptop GPU and Google Colab.*

## Same motion, different dough

![The same rolling-pin pass on soft, medium and stiff dough](media/mpm_rolling_three_doughs.gif)

One fixed rolling-pin pass sheets the soft dough, half-flattens the medium one and pushes the stiff one
away. A fixed program cannot serve all three; the robot has to measure the dough and adapt. That is the
thread through every study here.

## Studies

| | Study | Methods | Headline result |
|---|---|---|---|
| 05 | [Closed-loop twisting](05-closed-loop-twisting/) | own differentiable MPM in Warp, dough model fitted to published data, turn counting from depth images, **5 Hz feedback with springback prediction**, **PPO**, **behaviour cloning**, **diffusion policy** | on the same 64 random pieces the feedback succeeded on **58**, a tuned fixed program on **35** (p = 2 × 10⁻⁶); one well-timed image already gave 53. Second batch: 52 against 25. Idealised grip; with grippers in real contact the dough often stuck and only 10 of 32 succeeded. Under added disturbances PPO reached **159** of 192 and that feedback rule 97; a better hand-written rule reached 156 |
| 04 | [GPU MPM dough handling](04-gpu-mpm-dough-handling/) | Genesis MPM, ILC, multi-fidelity Bayesian optimisation, Gaussian-process identification, dual-arm manipulation | iterative learning control matched CMA-ES grasp quality with **40 instead of 192** high-fidelity trials; spatula + backstop lifted medium-soft dough **16/16** where 384 single-scoop settings failed |
| 03 | [Pressing, cross-fidelity transfer](03-dough-pressing-sim2real/) | MuJoCo 4.1 elasto-plastic FEM, **PPO + domain randomisation**, **system identification**, run-to-run correction | trained on a fast FEM model, tested on a 10× finer one (sim-to-sim): 70 % → 8 % → **53–60 %** after identification and run-to-run correction (best scripted: 42 %) |
| 02 | [Two-arm stretching](02-dough-stretching-rl-imitation/) | viscoplastic necking model, stress feedback, online identification, **PPO**, **behaviour cloning**, **flow matching** | stress loop **40 % faster** than a fixed program at the same tear rate; PPO cut tearing from 9.6 % to 1.6 % at the same cycle time |
| 01 | [Conveyor visual servoing](01-conveyor-visual-servoing/) | eye-in-hand IBVS, Kalman filter, latency compensation, MuJoCo RGB-D | timestamped latency compensation: **1.7 mm** median grasp error for 0–300 ms camera latency; 14 mm without it at 100 ms |

## Identify, then learn

<table>
<tr>
<td width="50%"><img src="media/mpm_probe.gif" alt="Press-and-push probe before grasping"><br><sub>04: a short press-and-push probe before the grasp. From the force curves, a Gaussian process estimates stiffness and yield within a factor 1.1 on known dough types.</sub></td>
<td width="50%"><img src="media/fig_sim2real.png" alt="PPO transfer to a finer FEM plant"><br><sub>03: a PPO policy that scored 70 % on its training model fell to 8 % on a 10× finer FEM plant. Sixteen probe presses identified the gap; retraining plus run-to-run correction reached 53–60 %.</sub></td>
</tr>
<tr>
<td width="50%"><img src="media/mpm_dualarm.gif" alt="Dual-arm scoop with backstop"><br><sub>04: the best single scoop of 384 tried settings drops medium-soft dough; a second arm holding a backstop lifts it every time.</sub></td>
<td width="50%"><img src="media/press_sim2real.gif" alt="Two PPO policies press the same dough piece"><br><sub>03: the same piece on the finer plant, pressed by the policy trained on guessed ranges (left) and on identified ranges (right).</sub></td>
</tr>
</table>

## What I took away

1. **Identify first, then randomise around what you identified.** Domain randomisation did not help when
   its ranges missed the plant's springback; sixteen probe presses fixed the ranges (study 03).
2. **Changing the hardware can beat tuning.** No scoop setting lifted medium-soft dough; a second arm did (study 04).
3. **Learning has to beat a good baseline, not a bad one.** PPO clearly beat a fixed program, but a simple
   stress-feedback loop was as good or better on stretching (02), and several learned methods lost to a
   robust fixed program in the MPM study (04). On twisting (05) PPO, cloning and a diffusion policy beat my first
   feedback rule, but not a better one. Those results are reported as they are.
4. **Latency is often the whole error.** Without timestamps, grasp error on a moving belt was almost exactly
   belt speed × camera latency (01).

## Smaller models, one principle each

<table>
<tr>
<td width="50%"><img src="media/stretch_necking.gif" alt="Necking and tearing under a fixed program versus a stress loop"><br><sub>02: 1-D viscoplastic dough. A fixed-speed program tears the piece at its thin spot; the stress loop reaches 2.5×.</sub></td>
<td width="50%"><img src="media/conveyor_servo.gif" alt="Wrist-camera gripper aligning with dough on a conveyor"><br><sub>01: same belt, same 100 ms camera latency, with and without timestamped latency compensation.</sub></td>
</tr>
</table>

## Running

Python 3.10+. Studies 01–03 run on a 4-core CPU without a GPU (PPO training 25 min or less); each folder
runs on its own and its README gives the commands. Study 05 needs an NVIDIA GPU and has its own `requirements.txt`. Study 04 used
a laptop GPU and Google Colab.

```bash
pip install -r requirements.txt
cd 03-dough-pressing-sim2real
MUJOCO_GL=egl python evaluate.py real calib_s0+r2r     # evaluate a trained policy on the finer FEM plant
MUJOCO_GL=egl python animate.py                         # re-create the pressing GIF
```

## Layout

- `05-closed-loop-twisting/`: MPM simulator in Warp, twisting task, depth-image turn counter, four controllers, all raw results
- `04-gpu-mpm-dough-handling/`: Genesis MPM study, results and figures
- `03-dough-pressing-sim2real/`: MuJoCo 4.1 FEM dough, PPO, system identification, evaluation, trained policies
- `02-dough-stretching-rl-imitation/`: 1-D viscoplastic rod, stress loop, PPO, behaviour cloning, flow matching
- `01-conveyor-visual-servoing/`: MuJoCo scene, perception, four controllers, latency sweep
- `media/`: animations and headline figures

MIT licence.
