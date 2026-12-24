# Figures and tables of the DrM experiments

For whoever writes the thesis chapters, and for everybody who reads the figures. The manual with pictures is
`reports/How to read the plots.pdf`; this file has the exact definitions and what may be written. The draft of Chapter 4 is older than
these experiments; the list of what must be changed there lies next to it (`thesis_methodology/Changes needed in Chapter 4.md`).

Contents: [1 Status](#1-status) · [2 Make the figures](#2-make-the-figures) · [3 Rule for numbers](#3-rule-for-numbers) ·
[4 Experiments and runs](#4-experiments-and-runs) · [5 Definitions](#5-definitions) · [6 The figures one by one](#6-the-figures-one-by-one) ·
[7 What may be said](#7-what-may-be-said) · [8 Eleven traps](#8-eleven-traps) · [9 Words and symbols](#9-words-and-symbols) ·
[10 Place in the thesis](#10-place-in-the-thesis) · [11 Differences from the papers](#11-differences-from-the-papers) ·
[12 The program](#12-the-program)

## 1 Status

**On 23 December 2026 no run of experiment 1 or 2 exists, no test in training scenes and no final test.** Everything in
`student_rl/plots/example/` is invented: never quote a number from it. Only these figures have real data today: Plots 15 and 16,
and Plots 1, 2, 3, 4, 6, 14, 17, 18, 19 and 20 of the stopped run of 23 December (random scenes with 21 backgrounds, 232,000 steps,
2 ripe picks), which is not part of an experiment. Plot 21 shows no data of a run: it is calculated from the settings, also without a run (section 2).

How to check later: open `numbers.json` in the folder of the figures.
- `note` must be `real data`. Simulated figures also have a grey banner. Only a plan without a run (folder `easy_start/`) has `calculated from the settings, no run`.
- `runs` lists the run folders, `decision` the result of Table 1. `finished_blocks` of a run: the values of later blocks can still change.
- `not_drawn` says which figures are missing and why, `remarks` what to know about the others.

## 2 Make the figures

From the folder `f_2`, with the system Python 3.11. No GPU is needed, so it can run next to a training. The run folders are only read.

```powershell
python fruit-gym/student_rl/plotting/make_plots.py
```

| Call | Result |
|---|---|
| `make_plots.py` | all figures and tables that the runs in `student_rl/runs` allow |
| `make_plots.py --run <run>` | one page for one run, also while it trains, and a short text report |
| `make_plots.py --final-test <run> <run> ...` | the final tests of any runs side by side, also of runs from different scenes |
| `make_plots.py --full-random-percent 80 --frames 5000000` | Plot 21 for such a run: how random its training scenes will be at every step. It is calculated, no run is needed |
| `make_plots.py --example` | the same figures from simulated runs (`--scenes fixed`: in the fixed scene) |

| Folder in `student_rl/plots/` | Content |
|---|---|
| `<kind of scenes>/seed17/`, `seed18/`, ... | one seed: all figures of experiment 1; of experiment 2 for the seed of its runs (Plot 6 for every seed, because it needs only the baseline) |
| `<kind of scenes>/mean_of_seeds/` | experiment 1, mean of the seeds: Plots 1 to 5, 13, 20 and Table 1 (two or more seeds) |
| `background/` | Plots 15 and 16 |
| `one_run/`, `final_test/`, `easy_start/`, `example/` | the special calls above (one page and one `.json` with its numbers per run in `one_run/`; one folder per percentage and length in `easy_start/`) |

In each folder: the figures (`.png`, with a note under the figure), `table1.csv` and `table2.csv` (for Excel), `numbers.json` (every
drawn number) and `captions.txt` (the notes, as material for the captions). In `thesis/`: the same figures as `.pdf` without the note, and
the tables as `.tex` (only the tabular, with `booktabs` and `array`; with 2.5 cm margins `\footnotesize` fits a page in an 11 pt document,
in 12 pt use `\scriptsize`). Table 2 has two files there: `table2.tex` (signals, tests, learning) and `table2_factors.tex`. A new call replaces the figures of the last one for the same kind of
scenes; files of your own stay. Simulated data get no `thesis/` folder and no `captions.txt`.

The program prints which tests finished runs still need, with the full commands (also for a final test that was stopped, of which only
a part was played, for example with `--ripe 1`, or with another `--steps-per-ripe` or `--seed`), and one line for PowerShell that runs
them one after the other and then draws the plots again. Do not start this line while a training or a test runs. The program never
starts a test itself. Runs whose settings differ are refused with a list of the differences; `--allow KEY` accepts one that does not matter (then the differences stand
under "remarks"). Runs of different length are always refused. `make_plots.py --help` lists the other options.

In the first 100,000 steps of a training only `--run <run>` shows it (from its first finished episode on); then it appears in the other
figures.

## 3 Rule for numbers

**Every number in the thesis comes from `numbers.json`, `table1` or `table2`. Never read a value off a figure.** Write the names of the
run folders as a comment into the LaTeX source (the `.tex` tables already have them).

## 4 Experiments and runs

A run gets its part from its `config.json`, never from its name.

| Part | Settings | Colour, marker |
|---|---|---|
| **Experiment 1**: shared encoder | one encoder for both wrist cameras, threshold 0.025, target 0.2 | blue circle |
| **Experiment 1**: separate encoders | one encoder per camera (`--separate-encoders`), the rest equal | orange square |
| repeated run | the settings **and** the seed of the shared run: shows how far equal runs differ | thin grey line |
| **Experiment 2**: baseline | the run of experiment 1 with the encoder that Table 1 chose, same seed as the variants | as in experiment 1 |
| **Experiment 2**: variant 1, variant 2 | another threshold and/or target, e.g. threshold 0.1 with target 0.2, and 0.1 with 0.3 | green square, yellow triangle (baseline with separate encoders: green diamond, violet triangle) |
| equal runs (chance) | the other runs with the baseline's settings: repeated run, other seeds. The 4 planned runs have none: then the plots have no grey lines for them, Table 2 has no column "equal runs (chance)", and nothing may be written about the range of equal runs | thin grey lines |

Both experiments are planned with one seed (17); more are possible. The longest run of a setting and seed plays the part. For the shared
encoder the second longest becomes the repeated run, even if it was stopped early (one block of 100,000 steps is enough); `--repeat none`
switches this off. All others are listed as "not used", with the reason: another run with the same settings and seed, a copy of a run
folder, less than one block of steps, other scenes, or scenes that changed in the middle.

| Kind of scenes (folder name) | In words | What "picked" means |
|---|---|---|
| `fixed_x02_bush` | "Fixed scene": the same plants in every episode, background campus, 4 ripe fruits (since 19 December; the earlier runs used the original fixed scene, `fixed_original`) | ripe picks per episode (0 to 4) |
| `random_x02_bush_natural` | "Random scenes (5 backgrounds)": new plants in every episode, at least 2 ripe fruits, 7 on average (2 to 15 in the 116 training scenes of the stopped run; there is no upper limit), no plant closer than 3 cm to the arm at its start | ripe fruits picked (%) |
| `random_x02_bush` | "Random scenes (21 backgrounds)": only the stopped run of 23 December. It has no check of the arm, so its first evaluation scene begins with two plants on the gripper | ripe fruits picked (%) |

Runs of different kinds never share a figure. Three exceptions: Plot 15, whose question is this difference; Plot 13 with `--final-test`,
because there all networks play the same test scenes; and Plot 16, whose 15 earlier runs come from two fixed scenes (14 original, 1
`x02_bush`).

**Random scenes start easy.** First the plants keep their positions (still phase, 0% of the range), then the range grows to 100%. The look (background, light, table and
plant colours) is random in 1 of the first 20 episodes, then in more and more of every 20, until all have it. How long this takes is a
percentage of the run (`--full-random-percent`, default 80), turned into steps when the run starts: with 5,000,000 steps the positions change from step 500,000 on, are
complete at step 2,106,000 and the look at step 4,000,000. (The stopped run of 23 December: from 20% at step 0, then 400,000 and 760,000.) A run that was extended
keeps the steps of its first start. The vertical line "full difficulty from here on" marks the later of the two steps in training panels;
it is read from the settings of the run and lies a little earlier when episodes end early. There is no line when the scenes get harder
until the end of the run (100 percent, or a run that was stopped before), and none with 0 percent, where all scenes are fully random. The
evaluations are fully random from the start. Plot 21 draws this plan, Plot 18 the course that a run really had.

## 5 Definitions

A **block of 100K steps** is the time between two of DrM's perturbations: steps P + 1 to P + 100,000. Training values are drawn at the
middle of their block. A hollow marker is a block that is not finished. Evaluations in random scenes are drawn at their own step (90K,
190K, ...; the last point is the last two evaluations together, for example 4.99M and 5M).

| Quantity | Exactly | Files | In the thesis |
|---|---|---|---|
| ripe picks per episode | mean of the episodes of the block | `train.csv`, `eval.csv`: `ripe_fruits_picked` | define it in 4.9.3 |
| ripe fruits picked (%) | 100 x all ripe fruits picked / all ripe fruits in the scenes of the block; in a test: in all its trials. Not the mean of the episodes' percentages. Papers on harvesting robots call it harvest success (Bac et al. 2014) | `scenes.csv`: `ripe_picked`, `ripe`; tests: `episodes.csv`, `trials.csv` (`ripe_fruits_picked_percent` of `train.csv` is that of one episode) | define it in 4.9.3 |
| at least k ripe picks (%) | 100 x training episodes with k or more ripe picks / training episodes of the block | `train.csv` | define it in 4.9.3 |
| from block | first block from which at least half of the training episodes have k or more ripe picks, in every block until the end | `train.csv` | |
| learned to pick | at least half of the training episodes have a ripe pick in each of the last two finished blocks | `train.csv` | |
| success | **every** ripe fruit of the scene picked: 4 in the fixed scene, all of them (at least 2) in random scenes, 1 to 4 in the final test. An unripe pick before does not matter | `success` | success rate |
| cumulative reward (episode reward) | all rewards of one episode added up, without the shaping and without a discount; median of the episodes of the block. Exception: runs from before 17 December with a potential or hybrid reward were logged with their shaping; the note of a figure says so. Never compare their reward with that of the newer runs | `episode_reward` in `train.csv`, `eval_episodes.csv` | episode return |
| its three parts | picking = r_grasp + r_progress + r_ready + r_attempt_close; time and motion = r_alive + r_energy + r_smooth + r_gripper; touching = r_col + r_dist + r_bad_grasp + r_green_in_box_penalty. In every single episode they add up to the episode reward (checked for every run). The **medians** in Plot 20 and Table 1 do not add up: never add them, and never subtract one from the reward | `train.csv` | |
| unit | one output of a fully connected layer; in the encoder one filter, averaged over the picture | | neuron |
| dormant unit | a unit whose mean absolute activation is **below** threshold x the mean of its layer | | $\tau_{dorm}$ |
| dormant units (%) | 100 x dormant units / units of a network part, all layers and all measurements of the block pooled | `dormancy.csv` | $100\,\beta$ of that part |
| ... own training data | measured on the training batches of the run. Shows how dormant the network is while it learns. Inputs differ between runs and change over time | `source` = `train` | |
| ... the same 512 inputs | the same 512 stored inputs (two pictures, arm state, action) at every measurement and in every run of one kind of scenes. Shows whether networks differ. Fixed scene: from 16 training episodes of the run of 19 December. Random scenes: from 40 fully random scenes, 8 in front of each background, played by the last network of the stopped run with its noise (shared encoder, step 233,895; it picked none of the 296 ripe fruits there, so situations that only a trained robot reaches are not in them: say this in the method chapter; two of the 40 scenes begin with plants on the gripper, which new runs no longer do). Never compare levels between the two sets. The stopped run itself was measured on the fixed-scene set. Details: `student_rl/README.md`, "The probe of a run" | `source` = `probe` | |
| critic Q1, critic Q2 | the layers that both share (trunk, arm state, fusion: 2,348 of 4,396 units) and the own head. Two similar panels are therefore not two independent results | `q1_path`, `q2_path` | $Q_{\theta_1}$, $Q_{\theta_2}$ |
| whole encoder (tables) | shared: 128 filters, each averaged over both cameras; separate: all 256 filters | `encoder`, `all` | |
| dormant ratio β | DrM's own number for the whole actor, 0 to 1, on its training batch, mean of the updates; at the run's own threshold | `train.csv`: `actor_dormant_ratio` | $\beta$ |
| awakening | the first update after the random steps with β below the target; happens once | `events.csv`: `awaken` | $t_{awake}$ |
| σ, λ, α | exploration noise; weight on exploitation; part of the old weights kept at a perturbation | `train.csv`: `actor_std`, `lambda`; `events.csv`: `perturb` | $\sigma,\lambda,\alpha$ |
| evaluation | during the training, without exploration noise. Fixed scene: 1 episode every 20,000 steps. Random scenes: always the same 5 scenes, one in front of each background, at 90K, 190K, ... | `eval.csv`, `eval_episodes.csv` | |
| test in training scenes | after the training, last checkpoint, 30 trials. Random scenes: 30 new ones (seed 110000), 6 in front of each background, no noise. Fixed scene: 30 times the same scene, with the noise of the training, because without noise all trials would be nearly equal | `evaluate_record.py` | |
| final test in new scenes | after the training, last checkpoint, 30 trials for every number of ripe (1 to 4) and unripe fruits (0 to 5), 720 in all; 500 steps per ripe fruit, no noise, one berry per plant, no leaves, the 5 backgrounds | `final_test.py` | success rate, and beside it ripe fruits picked (%) |
| score | ripe picks minus unripe picks per trial, mean of the 30 trials of the test in training scenes | | |
| ripe stems between the open fingers | how often the gripper had a ripe stem between its fully open fingers, each fruit once per episode; closer than 3 cm counts partly, so several half approaches can add up to 1. Shows whether a robot without picks reaches the fruits or not | `r_ready` / 10 in `train.csv`; `stems_reached` in `trials.csv` of the final test | |
| 95% interval | percent of the trials: Wilson interval. Ripe fruits picked and picks per trial: the trials are drawn again 10,000 times (with 1 ripe fruit per trial the percentage is the success rate, with its Wilson interval). With fewer than 3 trials with a ripe pick, or with a ripe fruit left, no interval is drawn | | say "for these trials" |

Several seeds: every value is computed inside each seed first. Line or large mark = mean; band = ±1 standard deviation over the seeds
(n − 1), cut at the possible range. Only blocks that all seeds have finished, and only seeds that both encoder modes have.
**Never stop, drop or replace a seed because it does not learn: that is a result.** The rule "stop at step 500,000" is only for single trial
runs. If a seed had to be stopped, leave it out in both modes (`--shared`, `--separate`) and say so in the thesis.

**The rule of Table 1**, fixed before any result: the separate encoders go on to experiment 2 if their mean score is at least 0.5 higher
(15 fruits in 30 trials). In every other case the shared encoder goes on, because it is the default. A repeated run counts as one more
shared run; the column of Table 1 does not contain it, so its score can differ from the score of the rule: quote the scores of the rule
from the last line under Table 1 (`decision` in `numbers.json`). If a test is missing: "not decided yet". If neither mode reaches 0.5
ripe picks per trial: "neither mode learned to pick". With two equally good modes this rule would still choose the separate encoders in up
to about 1 of 3 cases with one seed and 1 of 4 with three, if equal runs differ by 0.3 to 1.0 ripe picks per trial (standard deviation).
This spread is an assumption; replace it by the measured one when three seeds exist. The rule replaces the one in the PDF of 22 December
(two steps, only for the fixed scene and one seed).

## 6 The figures one by one

Core figures are the argument of the thesis; the others support it. "Write" and "do not write" are models for one sentence.

### Experiment 1: one shared encoder or one encoder per camera

| | Question | Write | Do not write |
|---|---|---|---|
| **Plot 1** Learning (core) | How much is picked, and how large is the cumulative reward? Left: evaluation; middle: training; right: reward | "In the evaluations of the last two blocks the shared run picked x% of the ripe fruits" (x from Table 1). One evaluation in random scenes = 5 episodes with 39 ripe fruits (36 in the stopped run), so one fruit is 2.6 points: do not interpret single points | "The reward fell, so the agent got worse." Costs for time, motion and touching can grow while the picks rise: look at Plot 20 |
| **Plot 2** Episodes with at least 1, 2, 3 ripe picks (core) | How regular are the picks? | "From block x on, at least half of the training episodes had at least two ripe picks." | "The success rate was x%." At least 3 picks is not success |
| **Plot 3** Dormancy of the six parts (core) | How dormant are the two encoder views, actor, critic Q1 and Q2, and value function? Solid: own training data; dashed: the same 512 inputs | "On the same 512 inputs the critic Q1 had x% dormant units with the shared and y% with separate encoders." | A difference that only the solid lines show, as a difference between networks: the training data differ too |
| **Plot 4** Layer by layer | Which layers hold the dormant units? Grey fields are numbers in % | "Most dormant units of the value function are in its last hidden layer." | |
| **Plot 5** Test in training scenes | How reliable is the trained network in scenes of its own kind? | "x of 30 trials had at least two ripe picks." | "It works in new scenes" (fixed scene: every trial is the same scene) |
| **Table 1** Which encoder goes on? (core) | All numbers of experiment 1, and the rule above. "Minus shared on the same trials": the difference in the same 30 scenes; the repeated run shows how large it is by chance | "By the rule of Section x, the shared encoder is used in experiment 2." | "The shared encoder is better." The rule chooses a setting |
| **Plot 14** Dormant ratio and picks (core) | What comes first: a low dormant ratio or the picks? Counterpart of DrM Figs. 2 and 11 | "β fell below the target within the first x steps, y steps before the first ripe pick." | "The falling dormant ratio led to picking." Seven of the 15 earlier runs also got below the target and never learned to pick (Plot 16) |
| **Plot 20** Parts of the cumulative reward | Why does the reward rise or fall? | "The reward from picking rose from x to y, while the cost of touching grew by z." | |
| **Plot 17** Pictures of the behaviour | What does the robot do in the first evaluation, in the first one whose filmed episode has a ripe pick, and in the last one? Random scenes: only evaluation scene 1 is filmed. In the stopped run of 23 December it starts with two plants at the gripper, so red berries are at the fingers before the first movement; the note under its figure says it, keep it in the caption. New runs start with a free gripper | "β was equally low in all rows; the behaviour changed." | "high" or "low dormant ratio" for a row |
| **Plot 18** The training scenes (random scenes only) | How hard were the scenes, and does the look matter? | "Under a random look x% of the ripe fruits were picked, under the normal look y%, in the same block." | "The background forest is harder": there are only a few episodes per background, and light, table and plant colours are drawn anew in each of them |

### Experiment 2: another dormancy threshold

A larger threshold **always** counts at least as many dormant units in the same network. That is arithmetic, not a result. The question is
whether it does more than that.

| | Question | Write | Do not write |
|---|---|---|---|
| **Plot 6** Only amplified? (core) | One network measured with four thresholds: does the larger one only multiply the number? Flat line = yes | "With threshold 0.1 the actor has 1.6 times as many dormant units as with 0.025, in every block." | "The larger threshold made the network more dormant." |
| **Plot 7** DrM's four signals (core) | What did DrM do with the other number? β, σ, λ, α | "With threshold 0.1 the noise stayed at x instead of y." | These differences as a learning result: they follow from the formulas |
| **Plot 19** How DrM reacts | DrM's formulas σ(β), λ(β), α(β), with the β of each run marked (DrM Figs. 3 and 4). Before experiment 2 exists: the baseline alone, measured at 0.025 and at 0.1 | "At these β, λ is almost at its largest value for all runs." | |
| **Plot 8** After a perturbation | How do the dormant units change in the 5,000 updates after DrM mixes in random weights? Needs the same 512 inputs | "The median jump in the actor was x points; after y updates it was gone." Jump: `median_last` in `right_after_...` (the perturbations of the upper row). Gone: the first update at which `course_...` is 0 or below | Anything about picks |
| **Plot 9** Learning (core) | As Plots 1 and 2, for the baseline and the variants. The reward is that of the evaluations, because the noise of the training differs between the runs. Grey lines: equal runs | Only with equal runs (the 4 planned runs have none): "The variant lies inside the range of equal runs." Without them: "In the evaluations of the last two blocks the variant picked x% and the baseline y% of the ripe fruits." (x and y from Table 2) | "The threshold improved learning" from one seed |
| **Plot 10** Dormancy at one measuring threshold | All runs measured at 0.025 on the same 512 inputs: are the networks differently dormant? | "Measured alike, the variant had x and the baseline y% dormant units." | A comparison of each run at its own threshold |
| **Plot 11** Larger threshold or another network? (core) | **The x-axis is not time.** One line = one finished network, measured with four thresholds | "The lines lie on top of each other: the networks are equally dormant, the larger threshold only gives a larger number." | |
| **Plot 12** Test in training scenes | As Plot 5 | | |
| **Table 2** What did the threshold do? (core) | The numbers of Table 1 for the baseline and the variants, and two factors: "factor of the larger threshold" (Plot 6 as numbers; steady = largest / smallest block at most 1.25; last column: the same in every run with the baseline's settings, so whether "only amplified" holds in every seed) and "factor of the training" (inside = 0.8 to 1.25, or inside the range of equal runs). Last column: lowest and highest value of the equal runs | "The factor was steady at 1.6 (measurement), and the factor of the training was x, within the limits 0.8 to 1.25 that Table 2 counts as chance" (two earlier runs with equal settings, 20261130 and 20261201, differed by about this much after the first 100K steps) | "inside the range of equal runs" only because the cell says "inside": it also covers 0.8 to 1.25. The factors of the equal runs are in `numbers.json` (table2, rows, values) |

### Both experiments, and background

| | Question | Write | Do not write |
|---|---|---|---|
| **Plot 13** Final test in new scenes (core) | The success rate: how often are all ripe fruits picked in scenes that no network has seen? Counterpart of Fig. 7 of the Fruit Gym paper. Upper right: how many of all ripe fruits were picked (%)? | "With one ripe fruit the network solved x of 180 trials." "With 4 ripe fruits it solved x of 180 trials and picked y% of the ripe fruits." | "It works in front of new backgrounds": the 5 backgrounds are those of the random training scenes. "The success rate was y%" for the ripe fruits picked |
| **Plot 15** Fixed scene and random scenes | Does the dormant ratio behave differently in random scenes? Counterpart of DrM Fig. 19 | "In random scenes β fell as early and stayed as low." | "Random scenes lower the dormant ratio": one run each |
| **Plot 21** The plan of the easy start (random scenes only) | How random are the training scenes at every step? Places of the plants and random look. Calculated from the settings of the runs, if no episode ends early; the same for all compared runs | "The places of the plants begin to change at step 500,000 and have their full range from step 2,106,000 on." | It as a measurement: it is a plan. "The still phase helps the agent": no run without it is planned |
| **Plot 16** Earlier runs | 15 runs in the fixed scenes: β and picks | "No run learned to pick while β stayed above the target. Eleven runs got below it, and four of them learned." | "because", "predicts": the groups also have different rewards |

## 7 What may be said

| Data | Allowed | Not allowed |
|---|---|---|
| one run | "in this run" | anything about the method in general |
| two runs, one seed | "in these runs", "earlier here"; "inside or outside the range of equal runs" only with a repeated run or a second seed (the 4 planned runs have none) | better, faster, causes, significant |
| three seeds | mean, standard deviation, "in 2 of 3 seeds" | significance: an exact two-sided rank test of 3 against 3 runs cannot go below 0.10 |
| the thin vertical lines (95% interval) | "for these trials of this network" | "for other seeds" |
| Table 1 | "chosen for experiment 2" | "shown to be better" |

"More dormant" or "less dormant" between two runs: only when the same 512 inputs show it.

## 8 Eleven traps

1. In random scenes, one fruit per episode is 14% of the ripe fruits in training and 13% in the evaluations. That is not a failure: 100% is hardly possible in 2,000 steps.
2. A flat or falling training curve before "full difficulty" does not have to be forgetting: the scenes get harder. Look at the evaluations: their scenes never change.
3. Success 0 in training does not mean that nothing was learned. It asks for every ripe fruit. The success rate of the thesis comes from the final test.
4. A larger threshold always counts more dormant units. That is not a result.
5. In Plot 11 and Table 2 "factor of the training" also contains chance: compare it with the limits 0.8 to 1.25, and with the equal runs if there are any.
6. In the encoder panels, "shared" is one set of 128 filters seen by two cameras, "separate" are two sets. DrM never perturbs the encoder. Few or no dormant filters there is a result.
7. Plots 5 and 13 have different scenes and time limits (fixed scene: also different noise). Do not compare their levels, also not
   those of the ripe fruits picked (%): a random training scene has about 290 steps per ripe fruit, the final test 500.
8. In Plot 13 success falls with the number of ripe fruits even at equal skill: 80% per fruit gives 80, 64, 51 and 41%. The panel
   "Ripe fruits picked (%)" shows the skill per fruit: at equal skill it has about the same height for every number of fruits. Not
   exactly, because the fruits of a trial share its time: a robot that gets stuck at one fruit gives 80, 72, 65 and 59%.
9. A mean over three seeds near 33% or 67% can mean that one or two seeds learned it and the others did not. Look at the single seeds.
10. In the final test the 5 backgrounds are known to runs in random scenes, but new to runs in the fixed scene, which saw only campus.
11. Runs with the same seed see the same training scenes only until one of them is resumed (`resumed` in `numbers.json`, `runs`); after that the scenes are new ones. Write "same seed", not "same scenes". The evaluations and both tests always use the same scenes.

## 9 Words and symbols

| In the figures | Draft of Chapter 4 | DrM paper | Files and options |
|---|---|---|---|
| dormant ratio β; dormant units (%) in the actor | $\beta$ (4.6.3) | $\beta$, dormant ratio | `actor_dormant_ratio`; `dormancy.csv`: `actor`, `drm_control` |
| threshold τ | $\tau_{dorm}$ | $\tau$ | `--dormant-threshold` |
| target | $\hat\beta$, called "threshold" there | $\hat\beta$, "dormant ratio threshold" | `--target-dormant-ratio` |
| exploration noise σ | $\sigma$ | $\sigma(t)$ | `actor_std` |
| weight on exploitation λ | $\lambda$ | $\lambda$ | `lambda` |
| share of the old weights kept α | $\alpha$, "keep-factor" | $\alpha$, perturb factor | `events.csv`: `perturb` |
| the same 512 inputs | not there yet | none | `probe.npz`, `source=probe` |
| encoder camera 1, 2 | $f_\xi$ on $I^1_t$, $I^2_t$ | encoder | `cam0`, `cam1` |
| critic Q1, Q2; value function | $Q_{\theta_1}$, $Q_{\theta_2}$, $V_\psi$ | $Q$, $V$ | `q1_path`, `q2_path`, `value` |
| environment steps | $t$ | frames (2 per decision) | `step` |

Write $\tau_{dorm}$ in the thesis, never "threshold" alone: the target is called a threshold in the paper, and the draft also has
$\tau_{soft}$ and $\tau_e$. Use one word for one thing: "evaluation" (during the training), "test in training scenes" and "final test in
new scenes" (after it) are three different things.

## 10 Place in the thesis

| Part | Figures and tables |
|---|---|
| Method, 4.6: how DrM reacts to β | Plot 19, or the draft's Figure `fig:control`, which has the same three curves without the runs. Not both |
| Method, 4.4: the training scenes | Plot 21, or Figure `fig:ch4-easy-start` in `thesis_chapters/latex/chapter4.tex` (4.4.3), which shows the same plan. Not both |
| Method, 4.9.3: metrics | Section 5 of this file; the rule of Table 1 |
| Results, experiment 1 (folder `seed17/`; with a second seed `mean_of_seeds/`) | Plot 1, Plot 2, Plot 3, Table 1 |
| Results, dormant ratio and learning | Plot 14 (one seed), Plot 16 |
| Results, experiment 2 | Plot 6, Plot 7, Plot 9, Plot 11, Table 2 (`table2_factors.tex` in the main text, `table2.tex` there or in the appendix) |
| Results, final test | Plot 13 of both experiments; `--final-test` with the fixed-scene run of stage 1 and a random run compares training in one scene with training in random scenes (one run each, different numbers of steps) |
| Appendix | Plots 4, 5, 8, 10, 12, 15, 17, 18, 20, and with a second seed the single seeds |

`captions.txt` has the note of every figure: scenes, seed, what a point is, how it was measured. A caption needs these facts, because the
figure in `thesis/` does not show them.

## 11 Differences from the papers

**DrM** (Xu et al., ICLR 2024). Say once in the method chapter:
1. It counts frames, two per decision; we count decisions: 1M of our steps are 2M of its frames. Both make one update per two decisions and perturb every 100,000 decisions.
2. Its Fig. 2 shows DrQ-v2, which only measures the dormant ratio. All our runs use DrM, which also reacts to it. There is no run without DrM, so "DrM lowers the dormant ratio in our task" cannot be said.
3. Our actor has extra layers for the arm state, and they hold most of its dormant units. The level of the curves cannot be compared with the paper, only their form.
4. The paper shows the dormant ratio of the actor only. The other five parts are an addition of this thesis.
5. One task and one seed here (two in experiment 1, if there is time for a second one); 19 tasks and 4 seeds there.
6. The paper draws the dormant ratio and the reward in one panel with two y-axes. We draw β and the picks one above the other over the same steps, because the point where two such curves cross depends only on the chosen axes.
7. Its Figs. 2 and 11 show agents (Fig. 2: DrQ-v2) whose ratio stays high while they are stuck and falls before they learn. DrM's own ratio (its Fig. 9) falls at the start and stays low, long before the reward rises (its Fig. 6). Our runs that got below the target fall as early. In four earlier runs (dense, staged and hybrid reward) β never fell below the target (0.46 to 0.85 in every block) and nothing was learned (Plot 16).

| Our figure | DrM paper |
|---|---|
| 1, 2 (with more seeds also the band over the seeds) | Figs. 1, 6, 7, 8 |
| 14 | Figs. 2 and 11 (ratio and reward), Fig. 9 (DrM's own ratio) |
| 15 | Fig. 19 (a moving background there, random scenes here) |
| 16 | Fig. 11 (there equal settings with different seeds, here different rewards with one seed) |
| 17 | right half of Fig. 2 |
| 19 | Figs. 3 and 4 |
| Table 1, time per update | Fig. 12 |

**Fruit Gym** (arXiv:2505.08458), Fig. 7 and our Plot 13: the paper has 1 ripe fruit; 2, 3 and 4 are our addition. It has 300 steps with an
arm about 2.2 times faster (about 670 of our steps), we have 500 steps per ripe fruit, so our limit is the tighter one. The paper counts a
grasped green stem as a failure: for the comparison use "solved without an unripe pick" (Table 1; for every number of fruits in
`numbers.json`, plot13, counts, `successes_without_an_unripe_pick`). Its networks were trained on scenes of this kind, ours were not. The
public code has 21 backgrounds, our test 5. The full list is at the top of `student_rl/final_test.py`.

## 12 The program

| File | Job |
|---|---|
| `make_plots.py` | the command; draws, writes `numbers.json`, lists what is missing |
| `runs.py` | reads one run folder; every definition of Section 5 is a method there; `Seeds` = several runs as one |
| `roles.py` | finds the runs, gives them their parts, checks that they can be compared |
| `context.py`, `style.py` | shared parts of the figures; look, axes, thesis version |
| `learning.py`, `dormancy.py`, `signals.py`, `trials.py`, `strips.py`, `easy_start_plan.py` | the figures: 1, 2, 9, 18, 20 · 3, 4, 6, 8, 10, 11 · 7, 14, 15, 16, 19 · 5, 12, 13 · 17 · 21 |
| `tables.py` | Tables 1 and 2, the rule |
| `one_run.py` | the page for one run |
| `example_data.py` | simulated runs in the trainer's file formats, for `--example` and the tests |

The figures read these files of a run folder: `config.json`, `env_kwargs.json`, `env_fingerprint.json`, `train.csv`, `eval.csv`,
`eval_episodes.csv`, `scenes.csv`, `dormancy.csv`, `events.csv`, `picks.csv`, `probe.npz` (only its description), `videos/` (Plot 17) and
`evaluations/` (the two tests). Their columns are described in `student_rl/README.md`.

Tests: `tests/test_student_plotting.py` (simulated runs, start to end), and in `tests/test_student_diagnostics.py` a run of the trainer
itself that is read by `runs.py`. After a change of a figure run both, then `make_plots.py --example`, and look at the figures.
