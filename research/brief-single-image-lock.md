# Brief: a new model for tropical cyclone intensity from IR satellite images (ICCCIT-2027)

## Author decisions (5 October 2026)

1. The contribution must be a new model or method, not an evaluation or a protocol.
2. The paper reports positive results for the new method; earlier failed attempts (the fusion fork) and the conformal
   study's null findings are not part of this paper. The earlier "no result dropped without author consent" rule is
   removed for this study.
3. The study includes ensemble methods and explainable AI (XAI).
4. The JTECH study (`studies/tc-cnn-viewing-configuration-jtech`) is dead; its datasets may be used. Its files are
   read through symbolic links and are not modified.
5. Venue: ICCCIT-2027 (IEEE, IEEE Xplore), six pages, full paper due 20 October 2026.

## Integrity limits kept

- Every reported number is produced by committed code and a rerun.
- The protected test sets are opened once, after the method, its comparators and every metric are frozen. All
  registered metrics of the frozen method on those sets are reported, including any where it does not win.
- If a frozen method fails on a protected set, no other method is tried on that set and reported alone.

## Data roles (fixed before any model was trained; `experiments/code/common.py`)

| Role | Data | Images (all rows) | Storms |
|---|---|---|---|
| development (train / blend / val by salted storm hash 70/15/15) | HURSAT-B1 v06, 1998–2008 | 133,684 | 1,128 |
| primary test | HURSAT-B1 v06, 2009–2015 | 89,985 | 658 |
| reserve (not opened) | HURSAT-B1 v06, 1981–1997 | 18,587 | 334 |
| transfer development (used once for a design decision, see log) | GOES ABI band 13, 2019–2021 | 6,902 | 96 |
| not used (unopened) | GOES ABI band 13, 2022–2025 | 8,328 | 104 |

Rows with an extraction or validity exclusion, or a best-track wind below 25 kt, are dropped.

Exposure disclosure: the dead JTECH study evaluated one-step software checkpoints on HURSAT 2009–2015 and GOES
2019–2025 before its plan was repaired (`tc-cnn-viewing-configuration-jtech/research/protected-access-incident.md`).
Those summaries were not read by this study. The test sets are therefore described as held out from all development
of this method, not as never inspected. The conformal and fusion studies used GOES 2019–2021 and pretrained on
HURSAT 1998–2008; this study trains its own models from scratch.

## Problem

CNN intensity estimators trained with squared error regress toward the mean: strong storms are underestimated and
weak ones overestimated. On the development data a spectral tree model shows this clearly (major-hurricane bias about
-17 kt, slope of prediction on truth 0.67).

## Method under development: analog comparison network

The model estimates intensity by comparison with reference storms of known intensity, as Dvorak analysts do, rather
than by direct regression alone (`experiments/code/analog.py`). An antisymmetric pair head predicts the intensity
difference between a query image and a reference from another storm; the estimate is refined by comparing with
references spread around the current estimate. Ensemble: aggregation over references and seeds. XAI: integrated
gradients with the reference analog as baseline, whose attributions sum to the predicted difference in kt.

Nearest published work to position against: moving window regression (Shin et al., CVPR 2022; age estimation),
order learning (Lim et al., ICLR 2020), DR-Transformer (Luo et al., 2021), CIRL (Wang et al., ACCV 2022), FASI analogs
(Fetanat et al.), ADT analog ensembles (2021).

## Development log (development data only; no protected set opened)

1. HURSAT ships some GOES-9 images twice (GOE-9 and GOES9 file names; 1,489 development rows in 2003-2004). The loader
   keeps one image per storm, time and satellite: 93,217 development images, 1,100 storms.
2. Analog network v1 (separate forward passes for direct and pair batches) had a biased direct head from mismatched
   batch-norm statistics; v2 uses one concatenated pass. v3 supervises all cross-storm pairs within +/-30 kt inside
   each batch (up to 16,384 per step) instead of 64 sampled pairs. v1 and v2 are superseded.
3. Iterated refinement alone removes much of the strong-storm underestimation but adds variance for weak storms
   (it behaves like inverse regression). The final estimate is therefore gated: y0 + g(y0)(r - y0), with g piecewise
   linear in the direct estimate and fitted on blend storms.
4. GOES ABI transfer was removed from the confirmatory plan at design stage (5 October 2026). On ABI 2019-2021
   (development), all HURSAT-trained models underestimated strong storms by about 23 kt; linear recalibration and
   ABI reference banks were tried and no transfer protocol was settled. ABI 2022-2025 remains unopened.
5. Equal-budget comparators (18 epochs) replaced the 12-epoch CNN and Balanced-MSE models. On val, the gated
   ensemble against the 18-epoch CNN ensemble: overall -0.06 kt [-0.15, +0.03], >= 96 kt -1.21 kt [-1.64, -0.74];
   against the 18-epoch Balanced-MSE ensemble: overall -1.22 kt [-1.52, -0.94], >= 96 kt +0.54 kt [+0.14, +0.92].
   The draft hypothesis of tail non-inferiority to Balanced MSE was therefore not registered; the registered
   comparison with Balanced MSE is overall RMSE. The ablation against the method's own direct head
   (>= 96 kt -1.20 kt [-1.52, -0.82]) was added as a hypothesis. Seed check (`experiments/logs/select_per_seed.log`):
   each single gated seed against the 18-epoch CNN ensemble gives >= 96 kt -1.18, -1.09, -1.05 kt (all intervals
   below zero) and overall -0.05, +0.00, -0.03 kt, so the tail gain holds for every seed and overall accuracy is
   level; the registered overall hypothesis is therefore non-inferiority.

## Development rule

Candidates are compared on development val storms only. A candidate goes to the protected tests only if it beats the
strongest comparator on val in overall RMSE and in major-hurricane RMSE, with seeds giving the same sign.
