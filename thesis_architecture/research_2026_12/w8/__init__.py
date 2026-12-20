"""W8 architecture study: one training path and one evaluation path for all candidates.

See Kontext/2026-12-19_autonome_forschung/06_w8_plan.md section 2. Modules:

- ``data``          LM dataset loading (read-only), particle sampling and augmentation with
                    explicit random streams (ported from the unet2 worktree, origin noted there).
- ``formulations``  common ``loss`` / ``sample`` interface per generative formulation (GF0 = CFM).
- ``trainer``       one logical update (gradient accumulation, clipping, EMA 0.999/0.9999),
                    checkpoint/resume, training loop with milestone snapshots.
"""
