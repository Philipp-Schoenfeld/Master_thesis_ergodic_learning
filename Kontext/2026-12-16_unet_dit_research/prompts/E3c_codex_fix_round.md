# Track E3c — fix round after the E3b review (Codex, workspace-write)

You are Codex (GPT, reasoning effort high), in the same worktree (branch `unet2`) as for E3b, with the same rules.

## Rules (unchanged)

- CPU only: prefix every Python call with `CUDA_VISIBLE_DEVICES=-1` and redirect stdin from the null device.
- No commits.
- Never write into the `transfer/` or `thesis_architecture/checkpoints/` junctions.
- English code and comments.
- No network, cluster or remote commands.
- Keep changes minimal.

## Task 1 — review findings

Antigravity reviewed the E3b production code (`.collab/unet2_e3b_ag_r1.json` in the main checkout, quoted below).
Claude Code verified each finding against the code. Fix the findings marked **valid**. Add the requested tests, and keep
all existing tests green.

1. **valid, major** — `flow_matching_runner_start.py:798`, `MatchedTrainer.update()`. The method deep-copies the model
   state, optimizer state, scheduler, EMA and cursor on every optimizer step, as a rollback image. With the old U-Net
   (87.5 M parameters) this is about 1.4 GB of extra device memory per step, plus copy time. That distorts P0c and P1
   throughput and memory, and risks OOM on the 8 GB RTX 2070 SUPER.
   - Replace it with a **deferred interrupt**: during the commit window, a SIGTERM or SIGINT sets a pending flag
     instead of raising. The window runs from `scaler.step` through the scaler update, cache invalidation, EMA update,
     scheduler step and cursor update. After the commit completes, raise `TerminateInterrupt`, or `KeyboardInterrupt`
     for SIGINT, so the emergency save records the just-committed state.
   - Outside the commit window, interrupts still raise immediately, and nothing committed has been mutated yet:
     discard grads, restore the scaler and RNG as now.
   - Install the SIGINT deferral only inside `_train_matched`, and restore the previous handlers in `finally`.
   - Adapt I10:
     - An interrupt delivered during the optimizer step (e.g. from an optimizer step post-hook, through the
       deferral mechanism, or a simulated signal) must result in the *post-step* committed state being saved,
       with a cursor that matches.
     - An interrupt during backward must still save the previous committed state.
   - No device-memory backup of model, optimizer or EMA may remain.
2. **valid, major** — `flow_matching_runner_start.py:937`. Resume starts at `cursor['epoch'] + 1`. After a mid-epoch
   checkpoint (emergency, or a `--max_updates` final checkpoint in the middle of an epoch), this:
   - skips the rest of the epoch
   - leaves the LR scheduler one epoch behind
   - makes `completed_epochs` jump by 2
   - can skip `--eval_snapshot_epochs`

   Fix: resume at `cursor['completed_epochs']`. A mid-epoch checkpoint restarts the unfinished epoch from its beginning,
   with a fresh permutation from the epoch stream; no exact-resume claim, as before. Update `resume_policy` in the
   metadata accordingly.

   Add a mid-epoch resume test. It must show that:
   - the scheduler epoch count equals `completed_epochs` after resume
   - `completed_epochs` advances by exactly 1 at the next epoch end
   - a requested epoch snapshot for that epoch is produced
3. **valid, major (cluster relevance)** — `flow_matching_runner_start.py:873–896`, `_snapshot()`. It reads the
   manifest before the slow `torch.save`, then writes a fixed `manifest.json.tmp` without a lock. Concurrent runs that
   share `--snapshot_dir` can lose entries or collide.

   Fix:
   - Publish the `.pt` first, as now with temp file + `os.link`.
   - Then take an exclusive lock file in `base`: `os.open(..., O_CREAT | O_EXCL)`, retrying with a timeout, and
     removing it in `finally`.
   - Re-read the manifest under the lock, merge, write to a unique temp file in `base`, then `os.replace`.

   Add a test with two interleaved writers, e.g. via a patched save or by calling the merge from two trainers. Both
   entries must survive.
4. **valid, minor** — `flow_matching_runner_start.py:847`. `_run_identity()` resolves a relative `--db` against the
   current directory, while `__main__` resolves it under `ergodic_dataset_generator/`. Share one resolver.
5. **valid, minor** — `exploration/apply_cfm_belief.py:198`. A missing `run_id`/`step` raises `KeyError` instead of
   `ValueError("Snapshot identity mismatch ...")`. Use `.get`.
6. **valid, nit** — `evaluation_full_matrix/phase01_multisolver/model_registry.py:160`. Include the registered
   snapshot names in the unknown-model `KeyError` message.

## Task 2 — intermittent native crash in `test_unet2_integration.py`

Claude Code ran `test_unet2_integration.py` 9 times on CPU. 3 runs crashed with exit 139: "Windows fatal exception:
access violation", seen with `python -X faulthandler`. The crash site varies:

- run A: right after `Saved periodic update 2 ...` inside I05
- run B: inside I09, in `torch.nn.functional._in_projection_packed`. Legacy U-Net `nn.MultiheadAttention`, CPU,
  reached from `compute_particle_cfm_loss`, `test_unet2_integration.py:327`.
- run C: after I11 finished, inside `jax._src.core.__new__`, on a non-main thread
- One crash happened with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`, but the test's `__main__` calls
  `torch.set_num_threads(4)` anyway.

The other runs pass 11/11. The process loads JAX, because the runner imports it at HEAD too, plus torch's
`libiomp5md.dll`, `libiompstubs5md.dll` and NumPy's OpenBLAS.

A wandering crash site points to heap corruption or a threading conflict, not one bad op. Before anyone trusts
multi-hour unattended pilots, find the cause.

- **Isolate it:**
  - Run each test function alone in a fresh process, repeatedly (≥ 5×), and then in pairs, to find the minimal
    combination that crashes.
  - Check whether the crash depends on:
    - torch threads (`torch.set_num_threads(1)` in `__main__`)
    - JAX being imported
    - the CPU FP16 GradScaler / overflow-replay path in I11
    - exceptions raised from inside autograd tensor hooks or optimizer post-hooks (I10)
    - `os.link` / temp files
  - Compare with the pre-change code, where applicable: `git stash` is NOT allowed. Use the frozen-module approach of
    `test_legacy_sampler_regression.py`, or the main checkout read-only.
- **Report:** the root cause if you find it, or the narrowest reproducer and the most likely cause.
- **Fix:**
  - If the cause is in new code, fix it.
  - If it is test-harness-only (e.g. hooks raising through the C++ autograd engine, or CPU fp16 autocast), make the
    tests robust without weakening what they check.
  - If it is an environment issue that can also hit real training (torch + JAX in one process on Windows), say so
    clearly and propose the mitigation. Do not change the environment or install packages.
- Finish with **at least 10 consecutive clean runs** of `test_unet2_integration.py`, and list the exit codes.

## Deliverable (final message, also written to `Kontext/2026-12-16_unet_dit_research/peer_outputs/E3c_codex_fix_report.md`)

1. For each finding: what changed, at file:line.
2. The crash investigation: the experiments with their crash counts, the cause, and the fix or mitigation.
3. All test commands and their results, including the 10-run loop.
4. Open issues.

## Addendum (binding; after the automatic check of this brief, delivered as a follow-up round)

A. **Milestone snapshots across deferred interrupts.** If the update that commits while an interrupt is pending is a
   requested `--eval_snapshots` step, or the last update of a requested `--eval_snapshot_epochs` epoch, write that
   snapshot (and register it) **before** propagating the deferred interrupt. As a safety net, on resume reconcile:
   every requested milestone `<= cursor.step` that has no published snapshot file must be reported as missing.
   Regenerating it from an emergency checkpoint is allowed only if that checkpoint's step equals the milestone.
   Test: extend I10 with an interrupt delivered on a requested step milestone and on the last update of a requested
   epoch milestone. Both snapshot files and both raw/EMA manifest entries must exist after the emergency exit.
B. **Idempotent, recoverable manifest publication.**
   - Publication must be recoverable: if the snapshot file already exists and validates (`kind == 'snapshot'`, same
     `run_id`, same `step`), treat `os.link` FileExistsError as already published, not as an error.
   - Repair missing manifest entries under the lock. Do this at every `_snapshot` call and on resume: scan
     `snapshot_dir/<run_id>/u*.pt` and add absent raw/EMA entries.
   - Avoid permanent stale locks. Prefer an OS-released lock that the OS frees when the process dies (`msvcrt.locking`
     on Windows, `fcntl.flock` on POSIX, on an open lock file). Otherwise use a lock file holding PID and timestamp,
     with documented stale-lock recovery.
   - Test: inject a failure between checkpoint publication and manifest replacement, then show that the next
     `_snapshot` call or a resume repairs the manifest. Also show that a leftover lock from a dead holder does not
     block forever.
