# Autonomous 3-agent research program (2026-12-19 onward)

Written for: Claude Code, Codex and Antigravity working unattended through Relay for several days.
Author of this spec: Claude Code (from the user's request of 2026-12-19, quoted at the end).

## 0. Mode of work (read first)

- **Horizon: two weeks (2026-12-19 to about 2027-01-02), extreme thoroughness.** The user's words: take
  two weeks, use the token limits efficiently but fully, answer the research questions beyond doubt and
  cover every possibility so that nothing is missing for the master thesis. Depth beats speed. Do not set
  `all_done` before 2027-01-01 unless every item in section 7 is met **and** the robustness list in
  section 7a is exhausted; when the core questions are answered early, deepen (more seeds, sensitivity to
  every free parameter, ablations, failure analysis, 3D where feasible, alternative metrics and
  baselines). Plan in phases: the first plan covers W0-W2 and the first experiments; add new subtasks
  (`new_subtasks` in the handoff) as findings come in.
- **Only this local machine** (user, 2026-12-19: "Arbeite nur lokal an diesem System, bis ich etwas
  anderes sage"). No cluster, no remote machines, no cloud jobs. The only network actions: web research
  for the literature and the automatic push of this branch, which the orchestrator does itself
  (workers never push).
- **Status for the user.** Keep `Kontext/2026-12-19_autonome_forschung/STATUS.md` (German) current: at the
  end of every session update date/time, overall progress per workstream (done / running / next), the
  newest findings in 3-5 lines each, running computations with expected end, and problems. Commit it with
  your work; the orchestrator pushes the branch to GitHub about every two hours, so this file is the
  user's regular status report.

- **Autonomous mode.** The user (Philipp) is offline for several days and wants to approve nothing and
  read no messages. Follow the "Autonomous mode" section of the collaboration rules: decide yourself, log
  every non-trivial decision with reasons in `Kontext/2026-12-19_autonome_forschung/decisions.md`, never
  wait for an unavailable agent, review only where it pays off, spend tokens carefully.
- **Team.** Claude Code (planning, synthesis, research), Codex (coding, testing, cleanup), Antigravity
  (research/results; its weekly quota is exhausted until about 2026-12-22, so do not plan around it; if it
  becomes available, give it literature cross-checks and result reviews). Relay routes subtasks by
  `subtask_kind` (`research`, `planning`, `coding`, `testing`, `results`).
- **Where you work.** In place, in the main checkout
  `C:/Users/Philipp/Documents/Uni/Master_Thesis/Master_thesis_ergodic_learning`, on branch
  `research/autonomous-2026-12` (already checked out). All data, checkpoints and the venv are there.
  - Never switch branches, never touch `main`, never merge, never `git push` (blocked anyway).
  - Commit your own work at the end of every session on this branch: `git add <explicit paths>` (never
    `git add -A` / `git add .`), short German commit message describing the content, **no AI attribution
    and no Co-Authored-By line** (user rule). A pre-commit hook rejects files > 50 MB; large raw outputs
    (DBs, `.pt`, per-candidate JSON) stay untracked; add an ignore line if needed.
- **Outputs.** Everything new goes under `Kontext/2026-12-19_autonome_forschung/` (reports, figures, CSV)
  and, for code, under `thesis_architecture/research_2026_12/` (new scripts, tests). Reuse existing
  modules instead of copying them (user rule: search for existing scripts first).
- **Language.** Code, comments, CLI help, logs, plot labels: English (project rule). Reports for the user:
  German (he writes German). Plot style: see `CLAUDE.md` "Visualization Aesthetics".
- **Python.** `.venv/Scripts/python.exe` in the repo root (torch with CUDA; JAX falls back to CPU).
  Machine: RTX 2070 SUPER 8 GB, Ryzen 5 3600X, 16 GB RAM, Windows.

## 1. Hard rules (no exceptions)

1. **No cluster, only local.** No `ssh`, `sbatch`, `srun`, `scp`, `rsync` to the cluster. Anything that truly needs
   the cluster (e.g. 180-epoch trainings): write and test the sbatch script locally (`--help`, dry run,
   tiny smoke run), and list it with the exact command in the final report under "needs your action".
2. **One GPU job at a time.** Before starting any computation check `nvidia-smi`, running python
   processes and fresh files in the output folder; never start the same run twice. Runs longer than ~20
   minutes go through `relay_detach.py` (see worker instructions) with a time budget (`--max_minutes` or
   equivalent), resumable output and checkpoints; then set `wait_minutes` in the handoff. The local GPU
   is free for this program for two weeks: use it (keep it busy with useful runs while agents analyse
   other results), but a single run should stay <= 24 h and be resumable. Local trainings are allowed
   (e.g. finishing short pilots, ablation trainings) when an RQ needs them; the 180-epoch cluster
   trainings from `05_cluster_bestand_daten_plan.md` are not repeated locally unless the evidence makes
   them necessary and they fit the two weeks.
3. **Never delete data.** No deletion of DBs, checkpoints, `transfer/`, result folders or any git-ignored
   file. Cleanup touches tracked files only and uses `git mv` into `archive/` (with a note why), not
   deletion, unless the file is an obvious generated duplicate already in git history.
4. **Prove code before long runs**: every code path executed once in a quick self-test (seconds to
   minutes), CLI flags checked against the real `argparse`, time budget built in.
5. **No fabricated literature.** Every cited paper must be verified via web search (title, authors, venue,
   year, link). Mark anything unverified as such.

## 2. Methodological standards (from the user's earlier decisions)

- **Full holdout**: experiments run over all 25 validation shapes (`shape_library.VALIDATION_SHAPES`),
  with a panel figure **and** a metric table (CSV + mean/median/max). Single-shape demos are smoke tests.
- **Paired statistics**: same shapes, seeds and starts across methods; report medians with 95 % bootstrap
  CIs (clustered by base shape where variants exist) and Wilcoxon signed-rank p-values; say when n is small.
- **Fair active sensing**: compare methods at **equal path length per round** (`seg_budget`), or plot
  metrics against cumulative path length. Known artifact: the old lintsvec advantage was a driving-budget
  artifact (`Kontext/2026-11-17_obstacle_benchmark.md` sections 8-9).
- **Both metrics**: report `E_param` (time-parametrized) and `E_arclen` (arc-length weighted, matches
  constant-speed execution) and always the path length. Which metric the thesis uses is an open user
  decision; do not silently pick one, show both and state what changes.
- **Models**: user decision (do not ask again): best U-Net = `old500`, best DiT = `dit630`,
  self-supervised = `selfsup` (`thesis_architecture/evaluation_full_matrix/best_models.json`). Also report
  `unet630` (the 2026-12-15 roadmap argues it beats `old500`; check that claim) and, where checkpoints
  exist locally, the newer `unet2` / DiT-6 pilots (`Kontext/2026-12-16_unet_dit_research/04_*`,
  worktree `C:/Users/Philipp/Documents/Uni/Master_Thesis/unet2-worktree`), clearly labelled as
  short-trained pilots.
- **Solvers**: reference refiner Adam-SVGD (`exploration/common/adam_svgd.AdamSvgd`, beta=100), TSVEC
  (`tsvec_svgd.py`), Sun FM-Stein (`exploration/common/sun_refine.py`). Historical baseline
  used so far for "gap to reference": Adam beta=100, 1000 iterations (see
  `Kontext/2026-12-16_analyse_letzte_24h.md`); it is not an optimum. References for this program are built
  as in section 3a.9 (best-known, per target/start/constraint set/metric).

## 3. What already exists (start here, do not redo it)

Read and summarize once into `01_evidence_map.md` (claim -> source -> n, metric, caveats -> status):

- `Kontext/2026-12-14_abschlussanalyse_inventar_und_tests.md` (inventory and tests)
- `Kontext/2026-12-16_analyse_letzte_24h.md`, `Kontext/2026-12-15_collab_docs/` (status, levers, roadmap,
  model deep dive), `.collab/plan_2026-12-15_thesis_completion_roadmap.md`
- `thesis_architecture/evaluation_full_matrix/phase01_multisolver/results/phase01_local_gpu_final_report.md`
  (phase 0-2: few-step, init sensitivity, active sensing at equal distance)
- `Kontext/2026-12-16_unet_dit_research/` (SOTA synthesis `01_synthese.md`, stage A probes, unet2 pilots,
  training-data quality and cluster plan `05_cluster_bestand_daten_plan.md`)
- Active sensing: `Kontext/2026-11-12_active_sensing_eval_cluster.md`, `2026-11-17_obstacle_benchmark.md`,
  `2026-11-24_exploration_comparison_3d.md`, `2026-12-07_round_breakdown_svgd_convergence.md`,
  `2026-12-07_target_groups_learned_init.md`; code `evaluation_full_matrix/run_exploration_comparison.py`,
  `sample_annealed_mission.py`, `sample_annealed_mission_overview.py`, `phase01_multisolver/run_phase2_pilot.py`
- Prior value / convergence: `Kontext/2026-12-01_solver_init_study.md`,
  `2026-12-08_svgd_during_inference.md`, `2026-10-08_smoothness_comparison.md`,
  `2026-10-11_ergodic_solver_validation.md`; code `run_convergence_tests.py`, `solver_init_study/`
- Cluster archive (local copy, read-only): `transfer/15_12_26/` (401 DBs, >18 000 runs incl.
  `stress_active`, `screen_s*`, `showcase25_L40`, `stress_L40`) and other `transfer/` folders.

## 3a. Protocol requirements (from the Codex plan review, round 1; binding)

The plan review (`.collab/log/20261219-020614-248_plan_codex.json`) found real traps in the existing code.
Each point below is mandatory for every experiment of this program.

1. **Destructive tests.** Before running any existing test, audit its side effects. Known case:
   `evaluation_full_matrix/test_svgd_convergence.py` (lines ~54-78) writes into the fixed
   `results/selftest_dry_sun` and deletes it recursively in `finally`. Run such tests only after
   redirecting their output to a unique temporary directory (fix the test; that is a legitimate cleanup),
   never against existing result folders.
2. **Implementation reviews.** Besides plan and result reviews: one independent review per coherent batch
   of new research code (runners, metrics, analysis) **before** expensive runs. Create it as a separate
   subtask with `subtask_kind` `results` (routed away from Codex, which usually writes code under
   `coding`); the reviewer checks the diff and runs the tests.
3. **Equal distance is not guaranteed by `seg_budget`.** It is an upper bound;
   `sample_annealed_mission.py` (~424-434) executes shorter winners unchanged. Primary analysis: metrics at
   common **cumulative-distance horizons**, computed without crediting observations beyond the horizon:
   the GP is updated with the whole executed segment before round metrics are recorded
   (`sample_annealed_mission.py` ~442-452), so either replay the observations up to each horizon (preferred)
   or use the last completed update at or before it. Linear interpolation between round-end values only in
   explicitly labelled descriptive plots. Pre-registered rule: a mission that ends before a horizon keeps its
   last belief (carried forward) and is flagged; report realized length per round with a stated tolerance
   and the number of observations. Report how short paths are handled.
4. **Pairing and blindness.** `run_phase2_pilot.py` samples the first variant's start from the hidden truth
   (`model_registry.py` ~251-264), uses the centre afterwards and gives lawnmower a corner start;
   measurement noise comes from the global RNG after method-specific draws
   (`sample_annealed_mission.py` ~293, ~442), so equal seeds do not give paired noise. For the blind
   experiments: a common truth-independent start distribution, the lawnmower approach path counted in its
   length, **separate RNGs** for measurement noise, planner and solver, and a test that identical
   observation layouts get identical noise across methods. Truth-conditioned starts only as a separately
   labelled sensitivity analysis.
5. **Information metrics, honestly named.** The blind GP starts with an all-zero mean
   (`common/belief.py` ~149-151) and means can become negative; stored `mu`/`sd` grids are marginal only;
   `total_uncertainty()` sums standard deviations, not variances. Define clipping, normalization, grid,
   epsilon and the zero-mass prior explicitly. Report (a) spatial KL between successive normalized beliefs
   as *belief change*, (b) truth-relative error reduction (KL/Hellinger to truth) separately, (c) summed
   marginal variance as an *uncertainty proxy*. Claims about Bayesian (joint) information gain require the
   GP covariance (recompute from the stored observations with the GP hyperparameters), otherwise limit the
   interpretation to the proxies.
6. **Recovery as a pre-registered survival endpoint.** One primary belief-reconstruction criterion (fixed
   before running), coverage endpoints separately, a **sustained** recovery rule (stays below threshold
   for the rest of the mission; first-hit reported as secondary), right-censoring at a common horizon.
   Report recovery probability and restricted mean rounds/distance with shape-level uncertainty, including
   unrecovered runs. Never average recovery times only over successful runs.
7. **Selection bias.** The 25 validation shapes were used for model selection and development
   (`01_synthese.md` ~220; the 24 LM validation base shapes overlap them, `03_unet2_plan.md` ~53). Keep them
   for screening and comparability with earlier results, but **freeze** any chosen configuration/variant
   and confirm it on disjoint targets: `val_flat` if verified untouched, and/or newly generated held-out
   instances (state how they were generated). Teacher comparisons only matched by density and start, with
   the real denominator.
8. **Statistics without pseudoreplication.** Aggregate paired differences over seeds/starts within each
   independent base shape before the signed-rank test (or use a cluster-aware permutation test). Pre-register
   primary contrasts per RQ and Holm-correct within each family; everything else is labelled exploratory.
9. **References are best-known values, not optima.** For each target, start, constraint set and metric
   compute a best-known reference with a frozen budget (e.g. min over independent restarts, as
   `run_phase1_init_sensitivity.py` ~267-274 does for E_arclen); check stability on a subset with more
   restarts/iterations; report cases that beat the reference; never claim optimality.
10. **"Raw" output has stages.** The zero-iteration path is not untouched network output:
    `sample_annealed_mission.py` ~362-368 refits a spline and overwrites the first control point; the
    registered `selfsup` checkpoint ignores the requested start; `selfsup_planner.py` ~95-111 runs up to 250
    obstacle-polishing iterations with obstacles. Measure separately: untouched output, start-projected
    executable output, obstacle-repaired output, solver-refined output; record start error, feasibility,
    correction cost and candidate-pool size; compare single samples and equal-size pools.
11. **Measured time, not distributed time.** `solver_adapters.py` (~289, ~347-387) spreads total runtime
    linearly over iterations. For time-to-threshold claims measure synchronized end-to-end wall time
    (after warm-up) at selected real iteration budgets, including conditioning, inference, projection,
    refinement, rendering and selection; validate interpolated curves against them; label estimated vs
    measured times.
12. **Archives are read-only; runs are fingerprinted.** `run_exploration_comparison.py` opens DBs writable,
    enables WAL and migrates schemas even for plotting (~252-266) and resumes by (shape, kernel, method,
    variant) only (~980-989). Open archived SQLite files with an explicit read-only connection
    (`file:...?mode=ro` URI) or on a copy; give every new experiment its own output path and a configuration
    fingerprint (checkpoint, solver and parameters, observation settings, seeds, budgets, git commit) and
    refuse incompatible resumes before writing anything.
13. **Compute plan with stopping rules.** W0 benchmarks representative cells (time per mission/run) and
    allocates the two weeks: mandatory experiments, independent confirmation, targeted sensitivity studies
    (one-factor-at-a-time or fractional designs for secondary parameters), optional extensions; with
    escalation and stopping criteria, a disk budget (check free space before large runs), and reserved time
    for reviews and synthesis (at least the last 3 days). Unfinished optional work is listed as such in the
    final report. This plan is the first thing that gets a review.

## 4. Research questions (the core of the work)

### RQ1 Active sensing with ergodic and learned-ergodic exploration
1. **Recovery**: after how many rounds is the ground truth recovered? Define recovery operationally with
   several thresholds (e.g. Hellinger distance belief vs truth, `belief_rmse`, captured truth mass,
   `E_truth`) and report survival-style curves: fraction of shapes recovered vs round and vs cumulative
   path length, per method, kernel (RBF, Attentive Kernel) and condition.
2. **Belief change and information** (naming per section 3a.5): track per round the truth-relative error
   KL(truth || belief) and/or KL(belief || truth) and Hellinger on the evaluation grid (with a stated
   epsilon floor), the **belief change** KL(belief_t || belief_{t-1}), and summed marginal posterior variance
   as an uncertainty proxy; **Bayesian information gain** only from the covariance-based calculation in
   3a.5. Each per metre of path and per second of compute. These metrics are not computed systematically yet
   (check stored beliefs in existing DBs first; replay if beliefs are stored, rerun otherwise).
3. **Comparison**: learned ergodic planners (old500, dit630, selfsup, unet630; raw and with a short
   refinement) vs ergodic solvers from naive starts (linear/rays + Adam-SVGD, TSVEC, Sun) vs non-ergodic
   baselines (lawnmower, random walk, GP-UCB / max-variance greedy, and any strong baseline the literature
   review identifies, e.g. an information-theoretic IPP planner if cheap to add). Which method is most
   efficient in which round (early vs late rounds)? How much path length does each need to reach each
   recovery threshold?
4. **Learned variant in particular**: where exactly does learned ergodicity help or hurt (round, shape
   group, kernel, obstacles)? Is the benefit from the prior itself or from the refinement after it?

### RQ2 Value of the learned prior (generative warm start)
1. **Raw quality without optimization**: ergodicity (`E_param`, `E_arclen`), coverage, path length, and
   gap to the best-known reference (section 3a.9) of the raw network output vs teacher trajectories and naive inits.
2. **Convergence acceleration**: for Adam-SVGD, TSVEC and Sun: iterations and wall-clock time to reach
   fixed quality thresholds (e.g. 2x, 1.5x, 1.1x reference) from learned vs naive starts; anytime curves;
   final quality at a fixed budget; failure rate (never reaching 2x reference). Include inference time of
   the network (GPU ms) in the time budget.
3. **Does the prior make sense?** Net benefit after counting inference cost; robustness out of
   distribution (126-shape stress set), with obstacles, and per shape family; when is a naive start just
   as good?
4. **Smoothness**: is the result smooth? Acceleration/jerk RMS (parameter time and constant speed),
   curvature p95, boundary hits, before and after refinement; does refinement destroy the B-spline
   smoothness the network provides?

### RQ3 Validate existing claims
List the main quantitative claims of the documents in section 3 (e.g. "at 25 iterations unet630/dit630
beat lintsvec@500 on 30 % shorter paths", "at 0 iterations learned starts are 15x better", "lintsvec
advantage is a budget artifact", "unet2 reaches dit630 quality after 20 epochs") and re-check each with
the cheapest sufficient method (re-analysis of stored data, or a paired re-run on a subset). Status per
claim: confirmed / weakened / refuted / not checkable, with the evidence.

## 5. Workstreams (suggested order; the planner may refine)

- **W0 Setup and evidence map** (planning): read section 3 sources, write `01_evidence_map.md` and
  `02_research_plan.md` (concrete experiments per RQ with pre-registered metrics, thresholds, n, expected
  GPU time, acceptance criteria). One plan review by a different agent before large runs.
- **W1 Related work** (research): comprehensive survey of the state of the art and who works on it:
  ergodic coverage and its metrics (spectral/Fourier, kernel, Sinkhorn/OT, LBO on surfaces), ergodic
  search with SVGD/Stein methods and flow matching (incl. TSVEC Li et al. 2026, Sun et al.), informative
  path planning and active sensing (GP-based IPP, Attentive Kernel, RL/learned IPP, Bayesian
  optimization-style acquisition), learned trajectory priors and warm starts for trajectory optimization
  (Motion Planning Diffusion, Flow-Opt, amortized optimization, diffusion/flow warm starts for MPC),
  flow matching and few-step generation (rectified flow, consistency/shortcut models, B-spline policies
  such as ABPolicy), inference-time guidance/scaling. Output `03_related_work.md`: per topic the key
  papers (verified), groups/labs, what they do, how this thesis differs; a positioning table; concrete
  ideas worth testing here. Antigravity may cross-check later if its quota returns.
- **W2 Project review and cleanup** (coding/testing): audit the repo (entry points, dead/duplicate
  scripts, failing tests, stale docs, one-off `fix_*.py` scripts, logs in the root). Run the existing test
  suites. Write `04_cleanup_log.md`; do safe cleanup (archive moves via `git mv`, a short index README of
  entry points per research question, fix broken tests). Do not change numerical behaviour of solvers or
  models; anything that would is a finding, not a fix.
- **W3 RQ1 experiments**, **W4 RQ2 experiments**, **W5 RQ3 validation**: as in section 4; prefer
  re-analysis of existing data; new runs where a question is not answerable otherwise.
- **W6 New variants from the literature** (at most 3, each with a pre-registered hypothesis and
  acceptance criterion, local GPU only, no 180-epoch trainings): candidates suggested by the evidence so
  far: selection of the best of N raw candidates by `E_arclen` (gains measured in
  `05_cluster_bestand_daten_plan.md`, control 1), better few-step ODE integrators, ergodic or belief
  guidance during sampling (inference-time steering), shorter refinement schedules; choose by what W1 and
  W0 show is most promising and cheapest.
- **W7 Synthesis**: `99_abschlussbericht.md` (German) answering every RQ with numbers, CIs and figures,
  validated/refuted claims, new-variant results, limitations, decisions taken, open disagreements between
  agents, review status of each result, and "needs your action" (cluster jobs with exact commands, open
  user decisions such as E_param vs E_arclen). Result review by a non-author agent before it counts.

## 5a. W8 Architecture study (added 2026-12-19 evening; user priority, as important as RQ1/RQ2)

User: "Es ist mir sehr wichtig, die Learning-Architektur nochmal zu prüfen, zu verbessern und Alternativen, die
State of the Art sind, auszuprobieren. Es ist sehr wichtig, dass man nicht einfach sagen kann, eine andere
Architektur wäre bestimmt besser und wir haben das nicht ausprobiert." Literature alone does not satisfy this:
the alternatives must be **trained and evaluated** under one fair protocol, locally.

**Start from the existing work, do not redo it:** `Kontext/2026-12-16_unet_dit_research/` (`01_synthese.md` with
stage A/B plan and reviewer checklist §6, `03_unet2_plan.md`, `04_unet2_pilot_ergebnisse.md`, `05_*` with P2
milestones: unet2 / DiT-6 / DiT-12 / old U-Net at up to 13 320 updates), stage A code in
`thesis_architecture/evaluation_full_matrix/stageA_model_probes/`, `flow_matching_cond_particles_unet2.py` and
`time_backbones.py` in the `unet2` worktree (`C:/Users/Philipp/Documents/Uni/Master_Thesis/unet2-worktree`, branch
`unet2`; bring needed code into this branch, do not modify that worktree), and the model families already in the repo
(`flow_matching_cond_particles_{start,dit,crossattn}.py`, `flow_matching_cond_spectral_crossattn.py` = the thesis'
spectral-tokenizer concept, `flow_matching_particles_selfsupervised.py`, `diffusion_cond_particles_start.py`).

**W8.1 Shared training harness** (one code path for all candidates): same DB (`ergodic_dataset_lm_nxi25.db`), same
splits, same augmentation, same loss options, EMA, same optimizer schedule, gradient accumulation where 8 GB VRAM
needs it (verified equal to a large batch), deterministic seeds, resumable checkpoints, fixed update budget **and**
logged wall-clock, parameter count, training s/update, inference ms (GPU, warm). One evaluation path: stage A
metrics on the 25 VAL shapes (screening) and CONF25 (confirmation), raw and refined (Adam 25/200 it.), E_param and
E_arclen, best-of-N for N in {1, 16}, selection rule E_param and E_arclen, diversity of samples, smoothness metrics.
Code review before the first expensive training.

**W8.2 Candidate set** (each candidate changes one axis against the current baseline unless marked as a system):
- *Backbones*: current 1D U-Net (old500/unet630 config); modern narrow U-Net (unet2 / B4, same size as DiT);
  DiT with adaLN-Zero + cross-attention (dit630 recipe) in two sizes; a long-skip transformer (U-ViT style) and a
  joint-attention transformer (MM-DiT style, trajectory and condition tokens in one sequence); a latent
  cross-attention (Perceiver-IO style) model; a residual MLP on the flattened control points (simple-baseline check,
  the output has only ~50 dimensions); an SSM/Mamba-style 1D backbone if a pure-PyTorch version is feasible on
  Windows (otherwise document why not).
- *Condition encoders* (with the best backbone): particle tokens (current); attention pooling encoders
  (Set Transformer / PointNet-style with attention, never global average pooling); the spectral tokenizer
  (`flow_matching_cond_spectral_crossattn.py`); hybrid spectral-in-adaLN + particle cross-attention; a
  density-image CNN/patch encoder; multi-scale particle Fourier features.
- *Generative formulation*: conditional flow matching (current); diffusion (epsilon/v prediction, DDIM sampling)
  trained fairly with the same harness; a one/few-step model (consistency, shortcut or MeanFlow; pick the most
  established one that fits); deterministic regression (MSE on control points); multi-hypothesis regression
  (K heads, winner-takes-all); the self-supervised single-pass model (`selfsup`).
- *Training improvements* from the synthesis (B1 augmentation without clamping, B2/B3 loss fixes incl. fp32 and
  arc-length weights in the auxiliary loss, top-k teacher trajectories per condition if the DB allows).

**W8.3 Protocol**: pre-register hypotheses, primary metric and selection rule in `decisions.md` before training.
Screening: every candidate at the same moderate budget (calibrate from the P1/P2 learning curves so that rankings
are stable, e.g. ~13 k updates), 1 seed, VAL only, labelled exploratory. Then the best 3-4 candidates **plus the
current baseline** at the full budget (119 880 updates, as planned for the cluster in `05_*`) with >= 3 seeds each,
confirmed on CONF25 with paired statistics (section 3a.8). If a candidate beats the frozen models
(old500/dit630/selfsup), plug it into the key RQ1 and RQ2 cells and report the downstream effect. Learning
curves (quality vs updates and vs wall-clock) for all candidates.

**W8.4 Output**: `07_architecture_study.md` (German) with a table of every candidate (why included, params,
training cost, inference ms, raw/refined quality with CIs, diversity, smoothness), learning curves, the decision
which architecture the thesis should use and why, and a "why not X" list for every SOTA architecture family from
the literature review that was not trained, each with a concrete reason. Result review by a non-author agent.

**Compute**: local only. Estimated screening ~25-30 GPU-h, full-budget runs ~10-12 h each x (4-5 models x 3
seeds) ~150 GPU-h. Together with RQ1/RQ2 this exceeds the original two weeks: extend the calendar (user: rather
longer than shorter), interleave with RQ1/RQ2 runs (only one GPU job at a time unless parallel shards are measured
to be faster), and write the cluster sbatch scripts for the full-budget runs (tested locally, exact commands) into
the final report as an option for the user, without running them. Disk: available storage may be used freely
(checkpoints of all candidates may be kept; archive old data to G: per the user's file rule if space runs low).

## 6. Reviews and collaboration

- Relay alternates agents and each session first catches up on the previous one; use that as the
  routine cross-check. Explicit review subtasks for exactly these: the research plan and compute plan
  (W0), the cleanup diff (W2), **each coherent batch of new research code in W3-W6 before any expensive run
  that depends on it (section 3a.2)**, each experiment conclusion before it goes into the final report,
  and the final report. Create them as
  separate subtasks (`subtask_kind` `results` or `testing`) right after the work they review; the reviewer
  must be a different agent than the author (say so in the handoff if that was not possible; then the
  result stays "pending review").
- Disagreement: at most 2 rounds, then the third agent if available, then follow the majority and log all
  positions in `decisions.md`. Blocking correctness findings are never overruled by majority.

## 7. Acceptance criteria (the task is done when)

1. `01_evidence_map.md`, `02_research_plan.md`, `03_related_work.md`, `04_cleanup_log.md`,
   `decisions.md`, `99_abschlussbericht.md` exist under `Kontext/2026-12-19_autonome_forschung/`.
2. RQ1 and RQ2 are answered over the full holdout (25 shapes), both kernels for RQ1, with figures + CSV
   + paired statistics, at common cumulative-distance horizons (with realized length per round reported, see 3a.3) for active sensing; truth-relative error, belief change,
   uncertainty proxy and (covariance-based) information gain are reported per round under the names of 3a.5.
3. Every claim in the RQ3 list has a status with evidence.
4. All new code has tests that pass (`.venv/Scripts/python.exe -m pytest <new test files>`), existing
   test suites still pass or their failures are documented as pre-existing.
5. Everything is committed on `research/autonomous-2026-12` (workers never push or merge; the
   orchestrator pushes the branch).
6. W8 done as in section 5a (`07_architecture_study.md`, full-budget runs with >= 3 seeds, "why not X" list).
7. `STATUS.md` is current and the final report says for every RQ how certain the answer is and why.

## 7a. Robustness and completeness checklist (work through it before declaring done)

- Every main result: sensitivity to seeds (>= 3), number of rounds, path budget per round, kernel
  hyperparameters, number of particles/candidates, refinement iterations, ODE steps, metric choice
  (E_param vs E_arclen), shape family (letters, GMMs, analytic shapes), obstacles yes/no.
- Out-of-distribution: 126-shape stress set where data exists; failure cases shown and explained.
- Alternative explanations ruled out for every claimed advantage (path length, compute time, start
  position, selection bias of candidates, budget artifacts, metric artifacts).
- Every baseline a thesis reviewer would expect is either included or its absence justified in writing.
- Statistics: effect sizes with CIs, multiple-comparison note where many tests are run.
- Reproducibility: each figure/table in the final report names the script and command that produce it.
- A "threats to validity" section and a list of what the thesis must still state as limitations.

## 8. The user's request (verbatim, German)

> ok, du sollst heute mittag eigenständig arbeiten. Ich möchte mehrere Tage nicht online kommen, sondern
> möchte sehen, dass du mit den anderen dreien eigenständig arbeitest. Ich möchte nichts aproven, ich möchte
> mir keine nachrichten anschauen. Ich möchte, dass ihr drei zusammenarbeiten, dass ihr euch gegenseitig
> reviewt wenn sinnvoll ist, aber keine tokens verbrennt, wenn es nicht nötig ist. [...]
> Ich möchte, dass ihr zu dritt forscht.
> Gehe das gesamte Projekt durch, überarbeite es, räume es auf. Schaue, was alles sinn macht. Mache eine
> umfangreiche related work recherche mit allem, was state of the art ist, wo forschung gemacht wird, was
> dabei gemacht wird. Versuche zu evaluieren, wie das ist, was ich gemacht habe, teste neue varianten aus,
> basierend auf deinen recherchen vom neuesten Stand der Forschung.
> Erforsche dabei eigenständig diese forschungsfragen. Nutze die Zeit gehe tief und gründlich vor. Das sind
> die Forschungsfragen:
> 1. Active sensing: nach wie vielen runden haben wir ground truth recovered. Wie schlägt sich ergodische
> exploration im vergleich zu anderen sinnvollen Baselines. Wann ist die ground truth recovered, welches ist
> am effizientesten in den verschiedenen runden. Wie viel Pfadlänge brauchen die varianten etc.. Prüfe
> insbesondere, wie gut die gelernte variante funktioniert. Also wie gut funktioniert ergodizität und vor
> allem gelernte ergodizität bei active sensing (versuche information gain (wie ändert sich der belief über
> die relative entropie)?
> Wie gut ist der Pfad (ergodizität), wie viel nutzt es den prior per generative learning zu lernen? Also
> wie gut verringert sich die convergenz von svgd ergodic algorithmen, wie gut ist er initial ohne
> optimierung? Macht der prior sinn? Ist das ergebnis smooth?
> Also sei ein eigenständiger researcher in zusammenarbeit mit antigravity und codex, der diese Themen
> erforscht und ergebnisse liefert und die die ich habe validiert
