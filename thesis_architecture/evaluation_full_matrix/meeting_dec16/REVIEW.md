# Review handoff

The original 15 December plan and earlier code reviews predate these files. Neither counts as review of this branch. T3 did not expose Claude or Gemini delegation or quota status to the author.

## Claude Code, implementation review

Read controls.py, active_guidance.py and test_meeting.py. Check the beta-zero gradient hook, inpainting, fixed starts, paired seeding, and isolation of the uncapped path. Verify that decision scores see only the planning target. Confirm the local Phase 2 fingerprint accounts for prefix selection before reusing historical checkpoints. The pilot lacks a select_prefix column. Report concrete bugs with file and line numbers.

## Gemini, independent scientific review

Read README.md, guidance.csv, dit_vs_linear.csv, active_summary.csv, holdout.csv and decision.csv. Check the target as the sampling unit, Holm families, timing boundaries, unequal starts, task stratification and sensitivity to the two sparse line profiles. Verify claims against the six-task direction counts and 25-target paired effects. Flag unsupported generalization.

## Next step

Run python analyze.py and python -m unittest -v test_meeting in this directory. Compare findings with the saved tables. Address reproducible defects before a single verification round. Keep the static reference rerun separate until complete.
