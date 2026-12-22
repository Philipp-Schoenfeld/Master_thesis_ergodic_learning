"""Registered W8 rescue run: the unchanged training CLI with learning rate 3e-5 (06_w8_plan.md section 8).

``w8/*.py`` is part of the fingerprint of every screening run, so the learning rate is set here on the recipe
instead of adding a flag there. The recipe (and thus ``lr``) is part of the run fingerprint. All arguments go to
``w8.train_w8``; the default output is ``runs/w8_rescue/<candidate>-s<seed>-lr3e-5``, separate from the screening.

    python -m research_2026_12.w8_rescue --candidate BB7 --seed 42 --max_updates 13320 --max_minutes 120
"""
from __future__ import annotations

import sys

from .w8 import train_w8

RESCUE_LR = 3e-5
OUT_ROOT = train_w8.DEFAULT_OUT.parent / 'w8_rescue'
_make_recipe = train_w8.make_recipe


def make_recipe(args):
    recipe = _make_recipe(args)
    recipe.lr = RESCUE_LR
    return recipe


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = train_w8.parse_args(argv)
    if args.out_root == train_w8.DEFAULT_OUT:
        argv += ['--out_root', str(OUT_ROOT)]
    if args.run_name is None:
        argv += ['--run_name', f'{args.candidate}-s{args.seed}-lr3e-5' + ('-smoke' if args.smoke else '')]
    train_w8.make_recipe = make_recipe
    try:
        return train_w8.main(argv)
    finally:
        train_w8.make_recipe = _make_recipe


if __name__ == '__main__':
    raise SystemExit(main())
