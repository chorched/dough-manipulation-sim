# 04 · GPU MPM dough handling (Genesis, laptop GPU and Google Colab)

Studies 01–03 are small and fast so each one isolates a single question. This one is the full 3-D
version: dough as a **material point method (MPM)** continuum in [Genesis](https://genesis-embodied-ai.github.io/),
run on a laptop GPU and on Google Colab, with robot tools that scoop, lift, press and stretch it.
The aim was to find out which tuning and learning methods are worth their cost when every
high-fidelity trial is expensive. Material models are fitted to literature dough data, and since MPM forces
shift with resolution, results are compared as rankings and ratios.

![Dual-arm scoop with backstop versus the best single scoop](../media/mpm_dualarm.gif)

*Medium-soft dough. Left: the best of 384 single-scoop settings found by CMA-ES and CEM drops it. Right: a
second arm holds a backstop while the first slides a spatula under: lifted in 16 of 16 high-fidelity trials.*

| | |
|---|---|
| ![Probe then grasp](../media/mpm_probe.gif) | ![Cut sheet, plan grasp from depth](../media/mpm_cut_and_grasp.gif) |
| Press-and-push probe on three doughs before the scoop; the lateral/normal force ratio separates soft from medium dough. | A round sheet cut into nine pieces; grasps planned from the depth contour (parallel-jaw search, corner pieces handled separately). |
| ![Twisting a strand](../media/mpm_twist.gif) | ![Stretching to length: fixed, adaptive, PPO](../media/mpm_stretch_ppo.gif) |
| Twisting a two-colour dough strand with a scripted rotation, held at the two ends or at five points by idealised chucks (particles tied to each chuck by spring constraints, no gripper contact model). | Stretching to a target length on unseen pieces: fixed program, identify-then-compensate, PPO. PPO did not win (see 5 below). |

![Scan, then pick](fig_scan_then_pick.png)

## Results

1. **Measure fidelity before trusting numbers.** A 384-grid, 40-substep simulation served as the
   "plant" and a 192-grid one as the model. The lifted fraction for the same scoop rose from 0.916 to
   0.976 with fidelity and had not fully converged, but **the ranking of grasp tools never changed**.
   So only relative comparisons are trusted, not absolute forces.
2. **Five times fewer plant trials.** CMA-ES needed 192 plant trials to lower the grasp cost from 2.72 to
   1.24; a task-level **iterative learning control (ILC)** with fallback reached 1.4–1.5 in **40**.
   **Multi-fidelity Bayesian optimisation** beat single-fidelity BO at the same 32-trial budget (cost 1.99 vs
   2.64), and its predictions were calibrated (predicted 2.10, measured 1.99), where single-fidelity BO was badly
   over-optimistic (predicted 0.65, measured 2.64).
   ![Tuning methods](fig_tuning_methods.png)
3. **Look, touch, estimate.** A press-then-push probe plus the scanned shape, fed to a **Gaussian process**,
   identifies dough stiffness within ×/÷1.11 and yield stress within ×/÷1.07 on dough types it was trained on
   (leave-one-out over 48 types), and ×/÷1.5–1.6 on unseen dough. Friction is only identifiable on soft dough,
   where it matters.
   ![Probe signals](fig_probe_identification.png)
4. **Changing the hardware beat tuning.** On medium-soft dough, 384 CMA-ES + CEM samples with a single scoop
   never lifted the piece. A **dual-arm** strategy (one arm slides in a thin scoop, the other holds a backstop)
   lifted it in **16 of 16** high-fidelity trials.
5. **Learning, compared honestly.**
   - Drop warning: logistic regression missed 36 % of drops at a 5 % false-alarm rate, against 90 % for a
     hand-written rule, with about 0.9 s warning; a GRU did not beat logistic regression.
   - Dual-arm program: a robust fixed program succeeded 99.5 %, nearest-neighbour lookup 96.4 %,
     flow matching 89.9 %, an MLP 83.2 %.
   - Stretching to a target length: PPO 13.8 %, a fixed CMA-ES-tuned program 22.5 %; the pulling force explains
     only about 37 % of the variation in recoil, so the policy lacked the information it needed.
   - Residual PPO distilled with DAgger: the student matched the teacher (16.82 vs 16.89) but the teacher did not
     beat open loop. An environment mismatch bug was found along the way and the affected numbers discarded.
6. **Constitutive model** (a separate study in my own Warp MPM code; Genesis's built-in
   elasto-plastic material has no viscous relaxation). One model (several Maxwell branches, strain-dependent relaxation, plasticity with
   hardening, damage) fitted literature dough data for biaxial compression, uniaxial tension and small-amplitude
   oscillatory shear with 13.5 % mean error (18.7 % held out). Hardening has to follow the maximum principal plastic
   strain, not von Mises; and **at least two deformation modes must be measured**: fitting one alone mispredicts
   the other by more than 150 %.

## Code

This folder holds results only. The study ran from a larger research workspace (Genesis 0.3, PyTorch,
job queues shared between a laptop RTX GPU and Colab); the core MPM environment and controllers can be
shared on request.
