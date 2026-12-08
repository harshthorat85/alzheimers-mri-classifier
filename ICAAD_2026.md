# ICAAD 2026 version

Code and out-of-fold predictions for the paper
"Unrated Participants and Age Confounding in MRI-Based Dementia
Classification on OASIS-1" (Thorat, ICAAD 2026).

The pipeline (pipeline/project_start_to_finish.ipynb) is the one the paper
describes: five seeds, five-fold cross-validation, age-only baselines.
The saved runs in pipeline/runs/ come from a later retrain, not the
archived runs behind the paper's printed numbers. GPU training is not
bit-reproducible: 127 of the 150 numbers checked against the paper
reproduce exactly, and these 23 differ (paper -> this version):

```
  T3 B all diff CI hi: 0.122 -> 0.121
  A accuracy max over seeds: 0.768 -> 0.773
  T4 full acc mean: 0.504 -> 0.505
  T4 full f1 mean: 0.435 -> 0.436
  T4 full f1 SD: 0.020 -> 0.018
  T4 full ad mean: 0.473 -> 0.480
  T4 full ad SD: 0.049 -> 0.051
  T4 none acc mean: 0.573 -> 0.574
  T4 none acc SD: 0.014 -> 0.013
  T4 none f1 mean: 0.396 -> 0.398
  T4 none f1 SD: 0.025 -> 0.024
  LC 50% macro F1: 0.450 -> 0.448
  LC 75% macro F1: 0.451 -> 0.450
  Table 5 B [0,0]: 98.6 -> 98.8
  Table 5 B [0,2]: 10.4 -> 10.2
  B per-class F1 0: 0.721 -> 0.722
  A per-class F1 1: 0.454 -> 0.458
  A per-class F1 2: 0.246 -> 0.256
  B adjacent-error share: 0.814 -> 0.816
  A adjacent-error share: 0.825 -> 0.821
  A macro F1 (per-class mean): 0.527 -> 0.531
  gap share CN (~60%): 60.0 -> 57.3
  collapsed F1 SD: 0.025 -> 0.024
```

Every AUC and confidence interval in Table 3 reproduces except one upper
bound (0.122 -> 0.121). One statement in Section 3.2 changes: cohort-A
accuracy reaches 77.3% in one seed, just above the 77.1% majority-class
rate, so it is at or below that rate rather than below it in all seeds.

The earlier single-seed-42 version of this repository (cohort-B AUC
0.722) is commit 3432526.


Browse that version: https://github.com/harshthorat85/alzheimers-mri-classifier/tree/eab4e083916071ee3d61d7a9434c44fbad1d5d2d
