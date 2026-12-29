# Dough manipulation in simulation

**Allen Li** · MSc Systems and Control, TU Delft · more projects: [robotics-control-portfolio](https://github.com/chorched/robotics-control-portfolio)

**Dough springs back, slips in the grip and changes from piece to piece, so a robot that repeats a fixed motion often misses. I
build the simulators and the controllers that measure the dough and correct.** Everything here is simulation; no real robot or
dough was involved.

<img src="media/twist_fixed_vs_feedback.gif" width="620" alt="The same dough piece twisted by a fixed program and with camera feedback, with the depth image the controller sees">

*Goal: 2.8 ± 0.15 turns left after release. On this piece the fixed program ends at 2.59, camera feedback at 2.76
([smoother video](media/twist_fixed_vs_feedback.mp4)). The piece is the median miss of the fixed program, not the best case.*

| | |
|---|---|
| **58 vs 35 of 64** | random pieces twisted correctly with 5 Hz depth-camera feedback, against a tuned fixed program (p = 2 × 10⁻⁶) |
| **82 vs 51 %** | with added slips, delays and lost images, on 192 pieces: PPO (mean of 3 training seeds) against that feedback rule. Behaviour cloning reached 80 %, a diffusion policy 77 %; none is shown to beat a better hand-written rule (81 %) |
| **Depth images to actions** | a diffusion policy that gets the depth images themselves succeeded on 87 % of the same pieces (3 training seeds), not worse than strong hand-written rules (81 %). Convolutions pre-trained to count turns; its teacher knew the true turns |
| **Own GPU simulator** | differentiable material-point method in NVIDIA Warp, with a dough model fitted to published measurements |
| **Not solved** | letting go: the grip above is idealised. With grippers that hold the dough only by simulated contact it often stuck, and 10 of 32 pieces succeeded |

Details, raw results and code: **[05 · Closed-loop twisting](05-closed-loop-twisting/)**

## Studies

| | Study | Methods | Main result |
|---|---|---|---|
| 05 | [Closed-loop twisting](05-closed-loop-twisting/) | MPM in Warp, turn counting from depth images, PPO, behaviour cloning, diffusion policy on depth images | see above |
| 04 | [GPU MPM dough handling](04-gpu-mpm-dough-handling/) | Genesis MPM, iterative learning control, Bayesian optimisation, dual-arm scooping | close to the grasp cost of CMA-ES (1.4–1.5 against 1.24, down from 2.72) with **40 instead of 192** high-fidelity trials; a second arm lifted medium-soft dough **16/16** where 384 single-scoop settings failed |
| 03 | [Pressing, cross-fidelity transfer](03-dough-pressing-sim2real/) | MuJoCo FEM, PPO, domain randomisation, system identification | moved to a finer model (8× the degrees of freedom), success fell from 70 % to 8 %; identification and run-to-run correction brought back **53–60 %** (best scripted: 42 %) |
| 02 | [Two-arm stretching](02-dough-stretching-rl-imitation/) | necking model, stress feedback, PPO, behaviour cloning, flow matching | stress loop **40 % faster** than a fixed program at the same tear rate |
| 01 | [Conveyor visual servoing](01-conveyor-visual-servoing/) | wrist camera, Kalman filter, latency compensation | **1.7 mm** median grasp error for 0–300 ms camera latency; 14 mm without compensation at 100 ms |

## Gallery

![Twisting, soft-finger grasping, dual-arm scooping and rolling dough](media/hero_dough_skills.gif)

*04: twisting, grasping, scooping and rolling, simulated in Genesis.*

<table>
<tr>
<td width="50%"><img src="media/two_fields.gif" alt="One strand pulled along another, with one grid per strand and with one shared grid"><br><sub>05: why the simulator keeps one grid per strand. With a shared grid the two strands stick together and the pulled one tears.</sub></td>
<td width="50%"><img src="media/mpm_rolling_three_doughs.gif" alt="The same rolling-pin pass on soft, medium and stiff dough"><br><sub>04: the same rolling-pin pass sheets soft dough, half-flattens medium dough and pushes stiff dough away.</sub></td>
</tr>
<tr>
<td width="50%"><img src="media/mpm_dualarm.gif" alt="Dual-arm scoop with backstop"><br><sub>04: the best of 384 single scoops drops medium-soft dough; a second arm with a backstop lifts it every time.</sub></td>
<td width="50%"><img src="media/press_sim2real.gif" alt="Two PPO policies press the same dough piece"><br><sub>03: the same piece pressed by a policy trained on guessed ranges (left) and on identified ranges (right).</sub></td>
</tr>
<tr>
<td width="50%"><img src="media/stretch_necking.gif" alt="Necking and tearing under a fixed program versus a stress loop"><br><sub>02: a fixed-speed program tears the piece at its thin spot; the stress loop reaches 2.5×.</sub></td>
<td width="50%"><img src="media/conveyor_servo.gif" alt="Wrist-camera gripper aligning with dough on a conveyor"><br><sub>01: same belt, same 100 ms camera latency, with and without latency compensation.</sub></td>
</tr>
</table>

## What I took away

1. **Identify first, then randomise around what you identified.** Randomisation did not help when its ranges missed the
   springback; sixteen probe presses fixed the ranges (03).
2. **Changing the hardware can beat tuning.** No scoop setting lifted medium-soft dough; a second arm did (04).
3. **Learning has to beat a good baseline, not a bad one.** PPO clearly beat a fixed program, but a simple stress loop was
   as good or better (02); several learned methods lost to a robust fixed program (04); on twisting they beat my first
   feedback rule, but not a better one (05).
4. **Latency is often most of the error.** Without timestamps, most of the grasp error on a moving belt was belt speed ×
   camera latency (01).

## Running

Python 3.10+. Each folder runs on its own and its README gives the commands. Studies 01–03 run on a 4-core CPU
(`pip install -r requirements.txt`; PPO training 25 min or less). Study 05 needs an NVIDIA GPU and has its own `requirements.txt`.
Study 04 used a laptop GPU and Google Colab; it has results and figures, but no code.

MIT licence.
