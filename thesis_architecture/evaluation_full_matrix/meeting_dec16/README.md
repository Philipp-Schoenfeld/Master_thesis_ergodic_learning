# Active sensing meeting follow-up, 16 December 2026

This is a preliminary analysis. Independent Claude and Gemini reviews are outstanding.

## Evidence from the 15-16 December runs

The training objective is to generate B-spline initializations that improve downstream coverage. The most useful distinction in these results is between learning the unknown field and allocating path length to it. A pass close to almost all target mass can coexist with poor frequency matching.

- The local GPU pilot covers 25 held-out targets, one variant, two GP kernels and five rounds. Each kernel has 12 initializer/solver combinations and one lawnmower. The 3,250 rows correspond to 650 missions. Each round is capped at four distance units. The lawnmower starts in a corner. Other methods use a target-sampled start, which gives them prior information. Read these as protocol-specific comparisons.
- With DiT and TSVEC, the AK posterior RMSE falls from 0.2018 to 0.0793. Error reduction per additional distance unit is 0.0152, 0.0079, 0.0048 and 0.0029. Marginal returns shrink, but five rounds do not establish an asymptotic plateau. RBF has a small initial increase and ends at 0.1346.
- Across six solver/kernel combinations DiT improves swept target mass over linear initialization in all six, posterior RMSE in one and ergodic error in two at adjusted p below 0.05. No combination wins all three tests. The AK/TSVEC paired mean RMSE change is -0.01085 (95% bootstrap interval -0.01456 to -0.00710, adjusted p=0.00214). Its mean mission cost rises from 5.89 to 6.89 seconds.
- At 16 integration steps (dt=0.0625), DiT takes 338 ms for 16 candidates on the RTX 2070 SUPER with mean Hellinger distance 0.3033. At 50 steps it takes 1,046 ms for 0.2935. At 100 steps it takes 2,094 ms for 0.2938. The 16-step point is a practical compromise. These times exclude the mission loop. The one-pass self-supervised output has a mean start error of 0.412 in this raw sweep. Do not rank it as an equivalent start-constrained solution.
- The previous static solver reference was underconverged. No reference-relative gaps from that run enter this analysis. The GPU rerun was still underway during this analysis.

![Pilot curves](rounds.png)

## Two separate inference-time experiments

1. The transferred iSVGD runs use known targets. For each of 25 showcase and 126 stress targets, average paired variant differences before testing. With four Holm-adjusted signed-rank tests, none establishes a benefit. On the stress suite, median mission time increases from 3.31 to 4.27 s for U-Net 630 and from 5.31 to 5.87 s for DiT. See pairs.csv and guidance.csv.
2. The new active control uses the existing SpectralInfoGuide with beta=0 on the current planning density only. DiT uses eight Euler steps, one sample, no post-refinement, RBF, a fixed corner start and a four-unit cap. Weight 0.5 from flow time 0.3 gives five gradient calls per round. Weight zero gives none. Average final RMSE falls from 0.1067 to 0.0957, but ergodic error rises from 11.60 to 13.40. Four of six targets improve in RMSE and just one improves in ergodic error. Median CPU planning time increases from 1.264 to 1.341 s per round. Times include particle generation and rendering. Treat the six tasks as a diagnostic only. This spectral gradient uses parametric trajectory coefficients and is distinct from iSVGD.

![Step count and guidance](tradeoffs.png)

## New controls

All new controls use RBF, no prior observations, one seed per task, five rounds and a common start at (0.06, 0.06). CPU runs shared the machine with other processes. Timing is descriptive. Seeds reset each round and candidate counts can change random number consumption.

- On the same 25 held-out tasks the capped four-lane reference covers 97.22% of target mass at length 19.84 and RMSE 0.1397. Removing the cap with unchanged lanes yields 97.75% at 21.16 and RMSE 0.1477. Six uncapped lanes yield 98.76% at 30.15 and RMSE 0.1457. Extra distance also changes sample spacing under the observation limit. These runs are coverage references, not mathematical upper bounds. Only the four-lane pair isolates the cap.
- The extended set adds eight rotated line segments and eight configurations of three to six islands. The six-task decision subset is A, a_lc, line_0, line_1, islands_0 and islands_1. It uses 16 DiT steps, 40 TSVEC iterations per candidate, and scores the driven prefix by arc-length-weighted Fourier error against the planning target. Candidate selection has no access to ground truth. The GPU pilot CSV predates the explicit select_prefix column. Its selection setting cannot be verified from the saved fields. Do not pool it with the CPU experiment.
- Family labels describe input geometry. Difficulty is an empirical split into thirds by capped lawnmower final RMSE on the 41 tasks. This is specific to the RBF reference, target scale and sensor budget. It is not a training label or a universal ranking. Absolute RMSE also varies with target support.

## Decision pilot and task families

Across six matched tasks, increasing DiT from one to ten candidates changes mean final ergodic error from 10.85 to 10.36, RMSE from 0.0967 to 0.0994 and mean CPU round-time sum from 11.96 to 91.99 seconds. Ten linear rays yield 10.41, 0.1017 and 5.19 seconds. The extra sampling cost buys a small mean ergodic gain with no mean reconstruction gain here. These are separate runs with the same per-task seed, not guaranteed nested candidate sets.

For the capped lawnmower, eight glyphs average RMSE 0.1471, eight lines 0.0863 and eight island configurations 0.0796. Lines have high mean ergodic error (27.87) despite 99.8% swept mass. Difficulty depends on which outcome matters.

## Reproduction

Run from this directory with Python, pandas, NumPy, SciPy and Matplotlib. The analysis and tests use the checked-in measurements only.

    python analyze.py
    python -m unittest -v test_meeting

The source data are pilot.csv and pilot_final.csv (Phase 2 local GPU), fewstep.csv (Phase 0 local GPU rerun), pairs.csv (final rows from the two transferred L40 databases), controls.csv and active_guidance.csv (new CPU runs). The simulations also require the local 16 December phase01_multisolver working copy including its prefix selection changes, holdout data and DiT checkpoint. Set PILOT to that directory, then run controls.py and active_guidance.py. These scripts replace their respective measurement CSVs. The simulation dependencies are external to this analysis branch.

Round 0 in CSV is the first completed round. Figures number rounds from 1. Deltas are current minus previous within mission. Initial deltas are missing. Gain per unit reverses the RMSE sign and divides by actual segment length. A stationary segment has no defined gain per unit. Swept mass uses a 0.06 radius. CPU time_so_far sums measured round times and excludes evaluation callbacks. GPU mission times in pilot_final.csv include callbacks. Do not compare these clocks directly.

The DiT versus linear analysis uses 25 paired targets, 10,000 paired bootstrap draws for marginal mean intervals, and two-sided Wilcoxon tests with Holm correction across 18 tests. The transferred guidance comparison corrects across four tests. The six-task diagnostics are descriptive.
