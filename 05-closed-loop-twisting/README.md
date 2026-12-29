# 05 · Closed-loop twisting of two dough strands (MPM in Warp, simulation)

Two grippers twist two dough strands around each other. The piece has to keep **2.8 ± 0.15 turns after it is
released**. Dough springs back when it is let go, every piece springs back by a different amount, and the grippers
pass on only part of their rotation. This study asks what a camera in the loop buys over a tuned fixed program, and whether
PPO, behaviour cloning or a diffusion policy do better than a hand-written rule. One diffusion policy gets the depth images themselves.

Everything here is simulation. No robot and no real dough were involved.

**What the controllers see.** For all controllers but the depth policy, classical image processing ([camera.py](camera.py)) turns each depth image into five numbers:
the turns counted, the narrowest width, the highest and the lowest mean height, and the largest sideways offset. The learned policies get these five, the gripper readings
(distance, turns commanded, lift), the decision number, their own last action and whether there was an image, now and at all earlier decisions.
The [depth policy](#from-depth-images-to-actions) gets the depth image itself instead of the five numbers.

![The same piece twisted by the fixed program and with camera feedback](../media/twist_fixed_vs_feedback.gif)

[Smoother video, real time](../media/twist_fixed_vs_feedback.mp4)

*Simulation, one of the 64 test pieces, strands coloured for the viewer only. It was picked by a rule set before
recording: among the pieces where the fixed program missed the turn tolerance, the one with the median error. The bar shows the
turns put into the dough while it is gripped, and the turns left after release. Below: what the camera sees, one depth image
per decision, and the turns the controller counted in it. The image is drawn again from the recording with the same noise model. The
jaws are drawn in for the viewer; in this test they do not hide any dough from the camera.*

## Result

64 random pieces that no setting was tuned on, the same 64 for every row. Stiffness varies by a factor of 4, yield
stress by a factor of 3, and the share of the gripper rotation that reaches the dough from 75 to 100 %. A piece counts
only if it meets all seven criteria: no tear, no arch, even diameter, even pitch, strands not passed through each
other, closed seam, and turns in tolerance.

| Controller | Success | 95 % interval | Turns after release | Against the last row, same pieces |
|---|---|---|---|---|
| Fixed program, no camera | 35 / 64 | 43–66 % | 2.78 ± 0.18 | 1 piece better, 24 worse, p = 2 × 10⁻⁶ |
| Fixed program, same motion as the feedback | 34 / 64 | 41–65 % | 2.81 ± 0.18 | 0 better, 24 worse, p = 1 × 10⁻⁷ |
| One image half way, one correction | 47 / 64 | 62–83 % | 2.80 ± 0.11 | 1 better, 12 worse, p = 0.003 |
| One image, same motion as the feedback | 53 / 64 | 72–90 % | 2.81 ± 0.12 | 1 better, 6 worse, p = 0.12 |
| 5 Hz feedback | 54 / 64 | 74–91 % | 2.80 ± 0.12 | 1 better, 5 worse, p = 0.22 |
| **5 Hz feedback + springback prediction** | **58 / 64** | 81–96 % | **2.80 ± 0.08** | |

p is McNemar's exact test on the paired pieces. "Same motion" uses the closing, lifting and turn-rate settings of the feedback
controller, with the number of turns calibrated on a separate batch, so that only the camera differs. I set the line before the
run: the feedback had to win by at least 10 pieces against both fixed programs, with p < 0.05. It did, by 23 and 24. On a second new batch
the lead was 52 against 25 ([turn rates](#how-fast-can-it-turn)).

- **One well-timed image gives most of the gain.** With the same motion, a single correction reached 53 of 64. This test cannot
  tell that apart from continuous feedback, with or without prediction.

- **Springback prediction makes the twist more exact; it is not shown to raise the success rate.** 58 against 54
  successes is within chance (5 pieces against 1, p = 0.22). The spread of the final turns fell from 0.12 to 0.08.
- **An earlier version of the prediction did not help**: 49 of 64 on an earlier batch, against 50 for plain feedback.
- On that earlier batch (seed 200, different pieces, first settings) the ranking was: fixed program 30, one
  correction from one image 45, feedback 50 of 64. Feedback beat the fixed program (20 pieces against 0,
  p = 2 × 10⁻⁶). Against the single correction the lead was 5 pieces against 0, p = 0.06.

**What limits these numbers.** The grip is idealised: dough inside a jaw is carried along, and slip is modelled only as
a lost share of the rotation. The random ranges are assumptions, not measurements. Opening the gripper is not
part of this test. With grippers in real contact, feedback succeeded on only 10 of 32 pieces, mostly because the dough stuck
([below](#can-a-real-gripper-let-go-not-yet)). More under [Limits](#limits).

## Why the fixed program fails

![Final turns against the share of the gripper rotation that reaches the dough](figures/fig_slip.png)

The fixed program fails mainly because of **grip slip, not because of dough stiffness**. Its final turns follow the share of the
rotation that reaches the dough (r = 0.75) and hardly the stiffness (r = −0.20). Of its 29 failures, 24 are pieces with
too few or too many turns. With feedback and prediction, the link to slip is weak (r = 0.21), and what is left depends mostly on the yield
stress (r = −0.62), which the controller cannot see.

## How it works

1. **Count turns from a depth image.** The estimator sees a noisy top-down height image with missing pixels, without colours or
   strand labels. Across the axis, two touching strands look like the upper envelope of two circles, which gives the
   twist angle only up to half a turn. The slant of the grooves gives the local twist rate; dynamic programming along the strand finds
   the path on which angle and rate agree ([camera.py](camera.py)).
2. **Resolve the half turns with the encoders.** The reading nearest to the last count plus the newly commanded
   rotation is taken ([env.py](env.py), `observe`).
3. **Predict springback once.** At about 2 turns, a ridge regression on eight camera and encoder values estimates how
   far this piece will unwind, and the goal is set to the target plus that. It was fitted on 1459 readings from 295 other
   pieces; its cross-validated error is 0.105 turns, where always guessing the mean gives 0.129
   ([fit_springback.py](fit_springback.py)).
4. **Brake in two steps.** Commands arrive 20–80 ms late. The last part of the rotation is spread over two decisions
   so that the delay does not cause overshoot ([controllers.py](controllers.py)).

The controller runs at 5 Hz. It never sees the dough parameters, the slip or the delay.

## How fast can it turn?

![Success against the turn rate](figures/fig_turn_rate.png)

Another 64 new pieces, the same at every rate; nothing was retuned for the rate.

| Turn rate | Winding time, fixed / feedback | Fixed program | Feedback + prediction | Paired p |
|---|---|---|---|---|
| 1.0 turns/s | 4.2 / 4.8 s | 17 / 64 | 38 / 64 | 5 × 10⁻⁵ |
| 1.5 turns/s | 3.0 / 3.2 s | 24 / 64 | 42 / 64 | 0.002 |
| 2.0 turns/s | 2.4 / 2.6 s | 25 / 64 | 52 / 64 | 5 × 10⁻⁷ |
| 2.4 turns/s | 2.0 / 2.3 s | 23 / 64 | 54 / 64 | 8 × 10⁻⁹ |

- Feedback led at every rate, but **it missed the line I had set for 2 turns/s: 52 pieces, not the required 55.** The batch also
  gave the fixed program fewer successes than the main test did (25 against 35).
- Slower was not safer. At 1 turn/s more pieces tore or came out uneven under feedback. I did not
  look into the cause. The springback model was fitted at 1.4–2.5 turns/s, so 1 turn/s is also outside its data.
- The time is winding only (median until the last commanded turn). Gripping and releasing are not included, so this is not a
  cycle time. The arms' speed limits are not modelled. Pieces get 27, 19, 14 and 12 decisions at the four rates; the main test used 12 at 2 turns/s.

## Can a real gripper let go? Not yet

The tests above use an idealised grip. Here two curved grippers hold the dough only by contact, friction and tack, still in
simulation. More tack turns the dough better but keeps it stuck when the gripper opens:

![Turning and letting go against the tack of the gripper](figures/fig_gripper_tack.png)

*The same 8 pieces at every point ([data](results/gripper_tack.json)).*

By a rule set beforehand I froze the tack with the best turning among those that let go of at least 6 of 8 pieces on the 2 mm
grid: 750 Pa. Then came 32 new pieces from each of two ranges, on the 2 mm grid. Success here means all seven criteria **and**
both ends free.

| Pieces | Fixed program | 5 Hz feedback | Paired p |
|---|---|---|---|
| Narrow range, same as in the figure | 16 / 32 (16 free) | **10 / 32** (11 free) | 0.03 |
| Wide range, as in the main test | 19 / 32 (20 free) | 8 / 32 (10 free) | 0.001 |

- **It failed.** The line was 28 of 32 for feedback on the narrow range.
- **Letting go is the problem, not turning.** Almost every piece that came free also had the right turns. Softer dough stuck
  more often.
- **Feedback was worse than the fixed program here.** This gripper loses only 3–5 % of its turn, so there was little slip to
  correct, and more pieces stayed stuck under feedback. I did not find out why. This feedback had no springback prediction,
  because the model was fitted with the idealised grip.
- 750 Pa sits close to the edge. 500 Pa let go of all 8 pieces and still passed on 94 % of the turn, but I have not tested it
  on new pieces.

The contact-gripper scripts are not in this folder; the raw results are (`results/gripper_*.json`).

## Simulator

**Material.** A viscoelastic-plastic model with six relaxation times, strain-dependent relaxation, hardening and
damage, fitted to published measurements of wheat dough (Sliwinski et al. 2003: biaxial compression, uniaxial tension,
small oscillation). Mean error 13.5 % on the fitted curves and 18.7 % on curves held out. Hardening has to follow the
largest principal strain; with von Mises strain the held-out error stays at 77 %.

![Error of the dough model as terms are added](figures/fig_material_fit.png)

**Grid.** In a compression test the contact force differs by up to 6 % without friction and up to 10 % with friction between grids of 2, 1.5 and 1 mm. Twisting runs on 3 mm. On 32
pieces a 2 mm grid gave 31 successes and the 3 mm grid 32 (with mass scaling 4 to save time).

<img src="figures/fig_grid_force.png" width="480" alt="Contact force on three grid spacings">

**Two strands must not fuse.** A material-point method averages the motion of everything near a grid node. Two strands that touch
would therefore move as one body, and a twist would be glued together by the numerics. Each strand has its own grid here, and
the two meet through a contact law with friction and tack.

![One strand pulled 40 mm along the other, with one grid per strand and with one shared grid](../media/two_fields.gif)

| One strand pulled 40 mm along the other, 1000 Pa tack | Pulled strand moved | Other strand moved | Pulled strand |
|---|---|---|---|
| One grid per strand | 36.7 mm | 0.05 mm | whole |
| One shared grid | 5.7 mm | 1.4 mm | tore at the gripper |

One comparison with the nominal dough, not a statistical test ([two_fields.py](two_fields.py), [data](results/two_fields.json)). The strands start 1 mm
apart, on a 3 mm grid.

**Gradients.** [gradient.py](gradient.py) differentiates the simulator in reverse mode with respect to the gripper actions.
Checked against central differences on the 3 mm grid ([data](results/gradient.json)): over one decision (3600 substeps) all three action gradients agree
within 0.3 %. Over two decisions (7200 substeps) turn rate and lifting agree within 0.5 %; the closing speed, whose gradient is
close to zero there, is off by up to 10 %.
Over a whole episode the gradient explodes, and it is usable only when cut into short pieces, which makes it an
approximation. None of the controllers above uses it.

## Does learning beat the rule?

It beats the published rule, but not a better rule. For the test above I saw no need for learning. So I made the task harder, with
disturbances whose size I assumed: slips during the turning, delays up to 160 ms, a feed drive that is off by up to 25 %, noisy
and lost images. All controllers got the same 192 new pieces and the same disturbances, 18 decisions each. Each learned policy was
trained three times with different seeds, and all nine took the exam once.

![Success of the controllers under disturbances, and where the turn counter fails](figures/fig_learning.png)

| Controller | Successes of 192, training seeds 0, 1, 2 | Mean | Against the published rule, same pieces | Against the stronger rule |
|---|---|---|---|---|
| Published rule (feedback + prediction, as above) | 97 | 51 % | | |
| Stronger hand-written rule | 156 | 81 % | p = 4 × 10⁻¹³ | |
| **PPO** | 155, 159, 159 | **82 %** | better for every seed, p ≤ 5 × 10⁻¹⁰ | no difference shown, p = 0.75 to 1 |
| **Behaviour cloning** | 149, 159, 151 | **80 %** | better for every seed, p ≤ 2 × 10⁻⁹ | no difference shown, p = 0.23 to 0.68 |
| **Diffusion policy** | 151, 145, 148 | **77 %** | better for every seed, p ≤ 2 × 10⁻⁷ | no difference shown, p = 0.08 to 0.46 |

![One exam piece twisted by the published rule and by PPO, with the disturbed camera readings](../media/rule_vs_ppo.gif)

[Smoother video, real time](../media/rule_vs_ppo.mp4)

*Simulation, one exam piece under the published rule and PPO (training seed 1), with the same disturbances. **It was picked to show one failure and one success and
is not a typical result**: among the 66 pieces that PPO got right and on which the rule missed the turn tolerance, the one with the median turn error of the rule. Over all
192 pieces only PPO succeeded on 74, only the rule on 12, both on 85 and neither on 21. The stronger hand-written rule also got this piece right. Here the published rule
let go with 2.71 turns in the dough and 2.31 were left; PPO let go with 3.20 and 2.79 were left. "Turns counted" is the disturbed reading of that image, which can be off by
half a turn; black means that the image was lost. Recorded again for this video; the final turns agree with the exam within 0.01.*

- **All nine trained policies passed the line set before the first exam**: at least 20 pieces more than the published rule, with p < 0.05.
  They succeeded on 76 to 83 % of the pieces.
- **None of these nine is shown to be better than the stronger hand-written rule.** All three seeds of the diffusion policy ended 5 to 11
  pieces below it, though no single one is significant. I did not test the three methods against each other.
- **The camera miscounts, and I had to find that out; the policies did not.** When the grippers have closed by more than 4 cm, 71 % of the images of a tight
  twist show half a turn or a whole turn too many. I found that in the recordings after the first round failed, and built it into the model that
  all three were trained on. Behaviour cloning and the diffusion policy also copy a teacher that uses the tuned settings of the stronger rule.
- **For the rule, filtering the readings over time gives most of the gain on the fast model.** With the settings retuned for each, taking the nearest half
  turn reaches 55 %, a plain filter 77 %, and the filter that also knows when the camera miscounts 78 % ([data](learning/results/turn_estimators_fast_model.json)).
  I did not run this comparison in the simulator. In the first round a plain filter, with settings tuned on a wrong fast model, did worse
  there than the published rule (63 against 81 of 128). What made the learned policies better was not tested separately.

**How it was trained.** The simulator is too slow for learning. So I fitted a fast model to 3488 recorded episodes
([fast_model.py](learning/fast_model.py)): the gripper motion is computed exactly, and small networks predict springback, shape and what
the camera sees, miscounts included. PPO learned on it from scratch ([train_ppo.py](learning/train_ppo.py)). Behaviour cloning and the diffusion policy copied
a teacher that knows the true turns and uses the settings of the stronger rule, with six rounds of DAgger ([train_imitation.py](learning/train_imitation.py)). The settings of the stronger rule
were tuned on the same model. The policies see only the disturbed camera features, encoders and their own actions.

**The first round failed.** On 128 other pieces the published rule reached 81, PPO 95 (35 better, 21 worse, p = 0.08), behaviour cloning 65
and the diffusion policy 50. None passed. The fast model of that round assumed that the camera rarely miscounts; the
recordings I already had said otherwise. I should have checked that first. The second round had new pieces and the same line,
and I had decided beforehand that it would be the last.

What to keep in mind: at first only one seed per method took the exam, picked on other pieces (PPO) or on the fast model (the other two)
([data](learning/results/choice_of_the_seed.json)): PPO 1, cloning 1, diffusion 0. Those three turned out to be the best or tied for the best of their
method, so I ran the other six, which were already trained, on the same pieces and quote the means. All seeds share one fast model and one set of pieces,
so the spread shows only the randomness of the training. `learning/weights/` holds the three seeds of the first exam. About one piece in five still fails, mostly on the number of turns. The published rule was not retuned for the disturbances.
The grip is idealised here too.

*An earlier, very short PPO trial without these disturbances, a correction on top of the rule, showed no gain: 54 of 64 against 53
([data](results/ppo_trial.json)).*

## From depth images to actions

The policies above get five numbers from the image, and that is where the miscounts come in. So I trained a diffusion policy that gets the
depth image itself, cropped to the part between the grippers, plus the gripper readings and the decision number. **In simulation it is not worse than the
strong hand-written rules**: on the same 192 pieces the three training seeds succeeded on 168, 164 and 168, on average 87 %.

| Controller, extra delay of 20 ms for computing | Successes of 192 | Failed on the number of turns | Against the published rule (97), same pieces |
|---|---|---|---|
| **Diffusion policy on depth images**, training seeds 0, 1, 2 | **168, 164, 168** | 13, 14, 12 | better for every seed, p ≤ 7 × 10⁻¹⁷ |
| Strong hand-written rule with a small counting network | 156 | 26 | |

For comparison, the stronger rule of the section above also reached 156, with 26 failures on the number of turns.

- **Both lines were set before the runs, and both were passed.** Every seed had to succeed on at least 20 pieces more than the published rule, with p < 0.05. And the mean of the
  seeds was not to fall more than 10 points below either strong rule, judged by the lower end of the 95 % interval.
- **I do not claim that it is better than the rules.** The mean is 5.6 points higher than both; the 95 % interval is +1.3 to +9.8 against the stronger rule and +1.8 to +9.3
  against the rule with the counting network. But "better" was not a line I had set, the interval covers the choice of the pieces and not the randomness of the training,
  I made several comparisons without correcting for it, and seed 1 alone shows no difference (p = 0.12 and 0.08).
- **The two exams are not the same, so the 87 % does not belong in one range with the 76 to 83 % above.** There, reading noise and half-turn errors were added to the counted turns. They cannot
  reach a policy that reads the image. To be fair I gave a hand-written rule of the same form a small network that counts the turns in the same images, spared it these errors too, and tuned
  its settings for it. Lost images, slips, late commands and the feed error stayed for both. The image noise is the same as before.
- **It was not learned from scratch.** Its convolutions start from the counting network, which was trained on images with known turns. The teacher that it
  copies knows the true turns, and in training a second output learned the true turns and the springback. In the exam it gets none of these true values.
- It had more data from the simulator than the diffusion policy above: 1024 more pieces, driven mostly by the policy of seed 0. So this does not show how much the image alone brings.
  Why it hits the number of turns more often was not tested.

**How it was trained.** 384 pieces were recorded under two versions of the published rule. Then the policy of seed 0 drove 512 pieces twice, and the teacher labelled what it should have done (DAgger).
Seeds 1 and 2 were trained on the same recordings. The network has about a million parameters: convolutions that keep the rows along the strands, a recurrent
layer over the decisions, and the same diffusion head as above ([depth_policy.py](learning/depth_policy.py), [train_depth.py](learning/train_depth.py)). The recordings, about 200 MB, and the
training of the counting network are not in this repository. The exam was run once.

## Limits

- **Simulation only.** The dough model is fitted to published data for one flour, not to dough I measured.
- **Idealised grip.** No finger geometry and no contact mechanics at the jaw; slip is a random share per piece plus 5 %
  fluctuation per decision.
- **Release is not solved.** With grippers in real contact, 10 of 32 pieces succeeded under feedback
  ([above](#can-a-real-gripper-let-go-not-yet)). In an earlier test with more tack (750–1250 Pa), both ends came free in 0 of
  32 pieces on a 3 mm grid and in 6 of 32 on a 2 mm grid ([data](results/sticky_gripper_release.json)).
- **Assumed variation.** The ranges in [env.py](env.py) were fixed before the first evaluation, but they are my guesses.
- **Straight strands, free view.** With bent strands and part of the view hidden near the grippers, a version of the
  controller that gets one clear look reached 45 of 64, below the line of 48 I had set beforehand (36 without the look,
  [data](results/bent_hidden_view.json)). Half-turn errors in
  the count were the main cause, probably because my script moved the reading to the wrong half turn. A corrected
  count was right on a free view (last estimate off by 0.06 turns rms), but with only one arm moved away, the other still hid part of the dough: 0.18 turns, above the
  line of 0.10. I stopped there, and this part is still open.
- **The model misses tension if it is not fitted to it.** Fitted on compression and oscillation alone, it was off by 150–170 % in
  tension; at least two kinds of deformation have to be measured.

## Run it

Python 3.10+, an NVIDIA GPU with 4 GB free, Warp 1.20.

```bash
pip install -r requirements.txt
python run.py --ctrl fixed --n 1 --dx 0.006 --mass-scale 100 --device cpu      # checks the installation, about 1.5 min on a CPU
python run.py --ctrl feedback_predict --seed 220 --n 64                        # the reported run, 13 min on an RTX 5070 Ti laptop
python figures.py                                                              # tables and figures from results/, seconds
cd learning
python figures.py                                                              # tables and figure of the learned policies, seconds
python train_ppo.py --seed 1                                                   # PPO on the fast model, CPU, 15-25 min
python exam.py --ctrl depth_seed0 depth_seed1 depth_seed2 counting_rule        # the depth policy and its rival, 3.4 h on the same GPU
python train_depth.py                                                          # recordings and training of the depth policy, about 2.6 h on the same GPU
python exam.py                                                                 # the five controllers in the simulator with the weights in learning/weights/, 4.7 h on the same GPU
python clip.py record --out clip.npz                                           # the piece in the video, 2 min on the same GPU; then: python clip.py render clip.npz --mp4 clip.mp4
```

The published code was run again from scratch on the GPU for the last row of the table: all 64 verdicts were the same and no piece differed by
more than 10⁻⁵ turns. The exam with the code in `learning/` was not repeated on the GPU after I cleaned it up, except for the
one piece in the video above. On the CPU it gives the same actions,
the same training steps from the same starting weights and, for two of the controllers on a coarse grid with 2 pieces, the same final turns
as the code that ran the exam. For the depth policy and the rule with the counting network I checked on the CPU, on recorded images, that the actions, the teacher's labels and the training steps
are the same. The four rows without continuous feedback gave the same verdicts under Warp 1.18.

| File | |
|---|---|
| `mpm.py`, `layout.py`, `dough.py` | GPU material-point method, dough model, fitted parameters |
| `strands.py`, `env.py`, `camera.py` | grippers and success criteria, randomised task, depth camera and turn counter |
| `controllers.py`, `run.py` | the four controllers, evaluation |
| `fit_springback.py`, `gradient.py` | springback regression, gradients through the simulator |
| `two_fields.py` | one grid per strand against one shared grid |
| `video.py`, `learning/clip.py`, `figures.py` | animations, tables and figures |
| `learning/` | disturbances, fast model, PPO, imitation, depth policy, the stronger rule, exam, trained weights, recorded episodes and results |
| `results/` | every piece of every reported run: parameters, measured quantities, verdict |
