# Preregistration (binding once hashed in `preregistration.lock.json`)

Study: analog comparison network for tropical cyclone intensity from single IR images.
Venue: ICCCIT-2027 (IEEE). Data roles: `research/brief.md`. Written after development on HURSAT 1998-2008 and before
any protected set was opened.

## 1. Frozen method

- Analog comparison network v3 (`experiments/code/analog.py`, `train_analog.py`), seeds 0, 1, 2
  (`data/models/analog_v3_seed{0,1,2}.pt`); reference bank = development train storms
  (`experiments/results/bank_emb_analog_v3_seed{0,1,2}.npy`). File hashes are in the lock.
- Estimate for an image: deep-ensemble mean of the direct heads with 8-rotation test-time averaging (y0); one
  analog refinement step (T = 1) against K = 128 references whose best tracks are evenly spaced over
  [y0 - 30, y0 + 30] kt (W = 30), averaged over seeds (r); gated output y0 + g(y0)(r - y0) with g piecewise linear
  at knots 25, 45, 65, 85, 105, 125 kt and values 0.0, 0.2543, 0.1581, 0.4664, 0.8697, 0.1105 (fitted on blend
  storms). The setting and gate are read from `experiments/results/select_analog_v3_ens3.json` (hashed).

## 2. Comparators (frozen; same development data and split)

1. CNN: ResNet-18, rotation augmentation, 8-rotation test-time averaging, MSE, 18 epochs, so that it sees the same
   number of training images as the analog network (12 epochs of 256 uniform + 128 pair images per step); deep
   ensemble of seeds 0, 1, 2.
2. Balanced-MSE CNN (Ren et al., CVPR 2022): same network and budget, learned noise scale; seeds 0, 1, 2.
3. Spectral GBM: LightGBM on azimuthal-spectral ring features (19 channels x 31 rings).

Ablations of the method (reported, not comparators): the direct-head ensemble y0 alone; the ungated refinement r.

12-epoch CNN and Balanced-MSE models were trained first during development; the equal-image-budget control showed
the CNN was undertrained at 12 epochs, so the 18-epoch versions are the registered comparators.

## 3. Test set (opened once, after the lock)

HURSAT-B1 v06 2009-2015, all rows passing the fixed filter (`common._hursat_rows`). GOES ABI 2022-2025 is not part
of this study (brief, development log item 4) and stays unopened.

## 4. Metrics (all reported for every registered model)

RMSE, MAE, bias; RMSE and bias by best-track band (< 64 kt, 64-95 kt, >= 96 kt); slope of estimate on best track.
Uncertainty: 95% storm-cluster bootstrap intervals (2000 resamples of storms) for the method-minus-model difference
of RMSE and of absolute bias, overall and per band.

## 5. Hypotheses (primary test set)

Versus the CNN ensemble:

- H1 (tail accuracy): RMSE for >= 96 kt is lower; the 95% interval of the difference lies below zero.
- H2 (overall accuracy, non-inferiority): overall RMSE is not worse by more than 0.25 kt (upper interval bound
  below +0.25 kt).
- H3 (conditional bias): the absolute bias for >= 96 kt is smaller (upper interval bound of the difference below
  zero) and the slope of estimate on best track is closer to 1.

Versus the Balanced-MSE ensemble:

- H4 (accuracy over imbalanced regression): overall RMSE is lower (upper interval bound below zero).

Ablation:

- H5 (the comparison head is the source of the tail gain): versus the method's own direct-head ensemble, RMSE for
  >= 96 kt is lower (upper interval bound below zero).

Explanations (300 test-storm queries, 100 per band; each reference from development train storms 20 kt below the
query's best track):

- H6 (faithfulness): replacing the top 1% and the top 2% of attributed pixels with the aligned reference's pixels
  removes a larger share of the predicted difference than replacing the same number of random pixels, and
  attributions sum to the predicted difference within 1 kt on average.

## 6. Reporting

Every registered metric of every registered model on the opened test set is reported, whatever its direction. No
model, setting or metric is changed after the test set is opened; any later analysis is labelled exploratory.
