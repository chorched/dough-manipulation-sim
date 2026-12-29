# 02 · Two-arm dough stretching: feedback, PPO and imitation learning

Two arms pull a dough piece to 2.5× its length within 15 s. Pull too fast and it necks at a thin spot
and tears; pull too slowly and the cycle time suffers. Every piece has different, unseen material
properties. The dough is a fast 1-D viscoplastic model, so whole batches run in seconds and every method
sees exactly the same pieces. All methods are evaluated on the same 500 simulated pieces.

![Necking and tearing](../media/stretch_necking.gif)

## Dough model

- Rod of 20 segments in series; each keeps its volume, so it thins as it lengthens.
- Elastic strain plus viscoplastic flow: plastic strain rate = stress / viscosity, with viscosity growing
  exponentially with plastic strain (strain hardening).
- Each segment has 1–6 % random cross-section non-uniformity, so thin spots carry more stress, flow
  faster and **neck**; a segment tears when its true stress exceeds the strength.
- Per-piece random stiffness, viscosity, hardening and strength. Assumption: strength correlates with
  stiffness (15 % scatter); this is what makes online stiffness identification useful.
- Each arm is a mass under impedance control (K = 4000 N/m, D = 150 N·s/m); the dough force acts on both.
- Pure NumPy, vectorised over pieces: 500 pieces simulate in seconds.

## Methods

- **Fixed programs:** constant speed 3–8 cm/s.
- **Stress feedback:** estimate stress from force assuming a uniform section, σ ≈ F·L / (A₀·L₀), and set the
  speed so σ tracks a fraction of the batch's prior strength.
- **Online identification:** a 0.3 s slow probe pull, least-squares slope of force vs. elongation → stiffness
  → strength estimate for this piece.
- **PPO (own PyTorch implementation):** actor-critic, GAE, clip 0.2, 128 pieces in parallel, 50 ms control
  period. Observation: time, elongation, estimated stress, force change, last speed. Reward: −1 per second,
  +5 on reaching 2.5×, −10 or −30 on tearing. Material randomised per batch. 250 iterations, minutes on CPU.
- **Imitation:** a scripted demonstrator who *feels the true strength*, in two styles (continuous pull, or
  fast pull–pause–pull), i.e. bimodal demonstrations. Students see only the last three force/length
  observations. **Behaviour cloning** (MLP, MSE) and **conditional flow matching** (10 Euler steps),
  with 20 / 50 / 200 demonstrations × 3 seeds.

## Results

![All methods on the same 500 pieces](fig_methods.png)

- **PPO vs. a fixed program:** at the same ~5 s cycle, PPO tears 1.6 % of pieces against 9.6 %. Raising the
  tear penalty from 10 to 30 cut tearing from 2.5 % to 1.6 % *and* made it faster: the reward sets the
  trade-off between scrap and cycle time.
- **PPO did not beat the stress loop.** A two-line feedback law is as good or better. The value of RL here
  is finding a near-equal policy without deriving the control law.
- **Imitation:** behaviour cloning 95.6 % success (91–99 % across seeds), flow matching 87.6 %, and 70 % when
  flow matching starts from fixed noise (it collapses onto the fast mode). With a 1-D action and low-dimensional
  observation, the multimodality that flow matching can represent became a risk, not a benefit.
- **The gap to the demonstrator** (0 % failures) is the main lesson: what the demonstrator feels has to become
  something the robot measures before learning from demonstration can close it.

![Batch spread](fig_batch_spread.png)

- **Stress loop vs. fixed program:** at normal batch spread, the loop tears 0.2 % in 6.0 s; a fixed program
  needs 3 cm/s and 10.1 s to be equally safe, so the loop is about **40 % faster**.
- **Doubled batch spread:** even 3 cm/s tears 5.4 %, the prior-only loop 3.6 %, and the loop with **online
  stiffness identification 0 %**, at the cost of 5.6 % soft pieces not reaching 2.5× within 15 s (scrap becomes delay).
  A more cautious prior-only loop (target 0.6 × strength instead of 0.7) does about as well without identification:
  0.2 % torn, 3.4 % too slow.
- Necking makes the uniform-section stress estimate read low, so the stress target needs a margin
  (0.6–0.8 × strength); that margin is the reliability/cycle-time trade-off.

## Run

```bash
OMP_NUM_THREADS=1 SEED=0 TEAR=30 python ppo.py 250   # train PPO -> policies/, logs/
python unified.py        # fixed programs, stress loops, demonstrator, trained PPO on the same 500 pieces
python imitate.py        # behaviour cloning and flow matching
python p4_eval.py        # stress loop and online identification across batch spread
python make_figures.py   # figures from the saved results
python animate.py        # GIF above
```

`rod.py` dough and arms · `ctrl.py` feedback controllers and identification · `env.py` RL environment.
Keep `OMP_NUM_THREADS=1` when running several jobs at once.
