# Preregistration of the sequence method (binding once hashed in `preregistration-seq.lock.json`)

Study: analog comparison network on infrared image sequences for tropical cyclone intensity.
Venue: ICCCIT-2027 (IEEE). Data roles and development log: `research/brief.md` (items 6-8). Written after
development on HURSAT 1998-2008 and before the sequence method saw any protected image.

Test-set history: the primary test seasons (HURSAT 2009-2015) were opened once on 5 October 2026 for the
single-image method (`research/preregistration.md`, `experiments/results/test_primary.json`; the locked state of
that test is commit 5538d140d). The sequence method, its settings and its comparators were developed on development
storms only. This is the second and last use of those seasons; the paper states that they were used before.

## 1. Frozen method

- Sequence analog comparison network (`experiments/code/train_analog_seq.py`), seeds 0, 1, 2
  (`data/models/aseq_seed{0,1,2}.pt`). Input: the current image and the same storm's images 6, 12 and 24 h earlier
  (same satellite when there is one; a missing frame is zero with zero validity), each as scaled brightness
  temperature and validity channels. Reference bank: development train storms
  (`experiments/results/bank_emb_aseq_seed{0,1,2}.npy`).
- Estimate for an image at time t: y0 = deep-ensemble mean of the direct heads (8-rotation test-time averaging);
  r = two refinement steps (T = 2) against K = 64 reference sequences with best tracks evenly spaced over
  [estimate - 20, estimate + 20] kt (W = 20), averaged over seeds. Both are averaged over the causal history of the
  same storm: every image at most H = 6 h before t (other satellites at the same time and t itself included) with
  weight exp(-lag / 6 h), giving S(y0) and S(r). Final estimate S(y0) + g(S(y0)) (S(r) - S(y0)), with g piecewise
  linear at knots 25, 45, 65, 85, 105, 125 kt and values 0, 0, 0.2415, 1, 1, 1 (fitted on blend storms).
  Settings, gate and histories are read from `experiments/results/select_aseq_ens3.json` (hashed).

## 2. Comparators (frozen; same development data and split)

1. Sequence CNN: ResNet-18 with the same sequence input, MSE, 18 epochs (equal image budget), seeds 0, 1, 2,
   with its own blend-selected history stage (H = 6 h, tau = 6 h).
2. Sequence Balanced-MSE CNN: the same network and budget with Balanced MSE (learned noise scale from 8 kt),
   seeds 0, 1, 2, history stage H = 3 h, tau = 6 h.
3. CNN and Balanced-MSE CNN on single images (the registered comparators of the first test), each with its own
   history stage (H = 18 h, tau = 12 h).

Ablations of the method (reported, not comparators): the direct-head ensemble with the method's history stage; the
ungated refinement with the history stage; the gated estimate without history (gate fitted on single-image
estimates: T = 1, gate 0, 0, 0, 0.4213, 1, 0.5465); the single-image analog network v3 (frozen first-test method)
with its history stage (H = 18 h, tau = 12 h). The sequence CNN and sequence Balanced-MSE CNN are also reported
without history.

## 3. Test set

HURSAT-B1 v06 2009-2015, all rows passing the fixed filter (`common._hursat_rows`); earlier frames and histories are
taken from the same test storms only, at or before the image time. The reserve seasons (1981-1997) and GOES ABI
2022-2025 stay unopened.

## 4. Metrics (all reported for every registered model)

RMSE, MAE, bias; RMSE and bias by best-track band (< 64 kt, 64-95 kt, >= 96 kt); slope of estimate on best track.
Uncertainty: 95% storm-cluster bootstrap intervals (2000 resamples of storms) for the method-minus-model difference
of RMSE and of absolute bias, overall and per band.

## 5. Hypotheses (primary test seasons)

Versus the sequence CNN ensemble with its history stage:

- H1 (tail accuracy): RMSE for >= 96 kt is lower; the 95% interval of the difference lies below zero.
- H2 (overall accuracy, non-inferiority): overall RMSE is not worse by more than 0.25 kt (upper bound below +0.25).
- H3 (conditional bias): the absolute bias for >= 96 kt is smaller (upper bound below zero) and the slope of
  estimate on best track is closer to 1.

Versus the sequence Balanced-MSE ensemble with its history stage:

- H4: overall RMSE is lower (upper bound below zero).

Versus the single-image comparators with their history stages:

- H5: overall RMSE is lower than both the CNN and the Balanced-MSE ensembles, and RMSE for >= 96 kt is lower than
  the CNN ensemble's (upper bounds below zero).

Ablations:

- H6 (the comparison is the source of the tail gain): versus the method's own direct heads with the same history
  stage, RMSE for >= 96 kt is lower (upper bound below zero).
- H7 (the sequence input helps the comparison): versus the single-image analog network with its history stage,
  overall RMSE and RMSE for >= 96 kt are lower (upper bounds below zero).

Explanations (300 test queries, 100 per band; each reference sequence from development train storms 20 kt below the
query's best track; first network, no rotation averaging):

- H8: attributions sum to the predicted difference within 1 kt on average, and replacing the top 1% and the top 2%
  of attributed pixels (over all frames) with the aligned reference's pixels removes a larger share of the predicted
  difference than replacing the same number of random pixels. The share of the attribution on each frame is
  reported descriptively.

## 6. Reporting

Every registered metric of every registered model on the test seasons is reported, whatever its direction. No model,
setting or metric is changed after the test run; any later analysis is labelled exploratory.
