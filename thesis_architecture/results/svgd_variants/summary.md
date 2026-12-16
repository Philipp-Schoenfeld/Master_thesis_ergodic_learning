# SVGD variants as the solver of the iterations objective

64 targets, budget 500, swarm 8, sigma 0.02; every variant against its own level (1.1 x own plateau). Same inits for all variants.

## Overview

| variant | median plateau (abs. error) | median tau | rebound (max e/best) | drop T->2T | ms / swarm-it | tau [s] per swarm | device | skipped |
|---|---|---|---|---|---|---|---|---|
| TSVEC beta 1 (benchmark) | 0.102 | 334 | 1.82 | 0.209 | 0.0493 | 0.0165 | NVIDIA RTX A5000 | - |
| TSVEC beta 10 | 0.1 | 70.5 | 1.06 | 0.188 | 0.0496 | 0.0035 | NVIDIA RTX A5000 | - |
| TSVEC beta 100 | 0.0803 | 240 | 1.01 | 0.121 | 0.0497 | 0.0119 | NVIDIA RTX A5000 | - |
| TSVEC median bandwidth | 0.0899 | 230 | 1.35 | 0.0867 | 0.0509 | 0.0117 | NVIDIA RTX A5000 | - |
| Gauss-Newton, no swarm | 0.0296 | 264 | 1 | 0.0659 | 0.0454 | 0.012 | NVIDIA RTX A5000 | - |
| Adam-SVGD (SVES) beta 100 | 0.0361 | 365 | 1 | 0.168 | 0.0289 | 0.0105 | NVIDIA RTX A5000 | - |
| Adam, no swarm | 0.0377 | 330 | 1 | 0.14 | 0.0276 | 0.00908 | NVIDIA RTX A5000 | - |
| Sun FM-Stein | 0.242 | 43.5 | 1.79 | 0.152 | 3.86 | 0.168 | cpu x 16 | - |

## Is the reward usable? (noise, sensitivity, gradient)

Gradient agreement: median cosine of two independent smoothing-gradient estimates (64 perturbations each); 90 % of the shuffled-reward null: [-0.084, 0.064].

| variant | cos tau | share > 0 | cos e@20 | cos e@50 | cos log-area | cos e0 | ICC tau | SD tau within | SD tau between | ICC e@50 | never reached (train) | SD tau (delta 1e-4) | amplification (1e-4) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TSVEC beta 1 (benchmark) | -0.0173 | 0.438 | 0.0218 | 0.0358 | 0.0218 | 0.0552 | 0.576 | 102 | 119 | 0.882 | 0.254 | 12.4 | 86.7 |
| TSVEC beta 10 | 0.0392 | 0.688 | 0.00895 | 0.0203 | 0.0599 | 0.0552 | 0.334 | 113 | 79.9 | 0.878 | 0.523 | 22.4 | 2.86 |
| TSVEC beta 100 | 0.0595 | 0.875 | 0.0116 | 0.0249 | 0.0545 | 0.0552 | 0.294 | 89.1 | 57.5 | 0.908 | 0.715 | 2.78 | 2.01 |
| TSVEC median bandwidth | 0.0193 | 0.75 | 0.0323 | 0.0171 | 0.0141 | 0.0552 | 0.558 | 113 | 126 | 0.712 | 0.25 | 20.1 | 224 |
| Gauss-Newton, no swarm | 0.0975 | 1 | 0.105 | 0.0842 | 0.093 | 0.0552 | 0.694 | 74.9 | 113 | 0.858 | 0.141 | 0.468 | 0.943 |
| Adam-SVGD (SVES) beta 100 | 0.0707 | 0.812 | 0.105 | 0.104 | 0.0959 | 0.0552 | 0.48 | 67 | 64.5 | 0.936 | 0.291 | 0.713 | 3.24 |
| Adam, no swarm | 0.0644 | 0.938 | 0.0544 | 0.0764 | 0.0726 | 0.0552 | 0.622 | 61.3 | 78.7 | 0.909 | 0.236 | 1.19 | 2.78 |
| Sun FM-Stein | 0.00357 | 0.5 | 0.0483 | 0.0455 | 0.0534 | 0.0552 | 0.654 | 119 | 163 | 0.793 | 0.174 | 40 | 81 |

## Does a better init pay off? (headroom, init families)

| variant | tau alpha 0 | tau alpha 0.5 | tau alpha 0.9 | ratio 0.5/0 | tau net | tau rays | tau random | end error net | end error rays | end error random | rho(e0, tau) within | tau shift by sigma |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TSVEC beta 1 (benchmark) | 367 | 124 | 11.5 | 0.339 | 384 | 110 | 500 | 0.1 | 0.0673 | 0.133 | 0.16 | 113 |
| TSVEC beta 10 | 162 | 21 | 0 | 0.13 | 100 | 127 | 500 | 0.0958 | 0.0463 | 0.15 | 0.00223 | 260 |
| TSVEC beta 100 | 290 | 68.5 | 0 | 0.236 | 180 | 150 | 500 | 0.078 | 0.0508 | 0.17 | -0.0234 | 213 |
| TSVEC median bandwidth | 262 | 142 | 10 | 0.543 | 248 | 223 | 500 | 0.085 | 0.0729 | 0.129 | 0.0067 | 71.8 |
| Gauss-Newton, no swarm | 248 | 93 | 15 | 0.374 | 232 | 380 | 436 | 0.0247 | 0.0225 | 0.0281 | -0.0264 | 7.57 |
| Adam-SVGD (SVES) beta 100 | 374 | 119 | 11 | 0.318 | 368 | 500 | 500 | 0.0282 | 0.0929 | 0.144 | 0.141 | 42.3 |
| Adam, no swarm | 353 | 116 | 11 | 0.327 | 339 | 500 | 500 | 0.03 | 0.0684 | 0.102 | 0.186 | 41 |
| Sun FM-Stein | 43.5 | 0 | 0 | 0 | 29 | 500 | 500 | 0.289 | 1.02 | 1.22 | 0.0703 | 20.9 |

![](figures/v1_traces.png)


![](figures/v2_scorecard.png)


![](figures/v3_gradient_agreement.png)

