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

## Extension after the first test: temporal context (author decision, 5 October 2026)

After the single-image method was tested (`experiments/results/test_primary.json`), the authors asked for a stronger
method with temporal context. Multi-channel input was not pursued because the extracted HURSAT archive holds the IR
window channel only.

6. Temporal screen on saved single-image outputs (`experiments/code/temporal_dev.py`, `experiments/logs/temporal_dev_v3.log`).
   Averaging a model's estimates over the causal history of the same storm (images up to H hours earlier, other
   satellites at the same time included) lowers val RMSE for every model; at H = 9 h the gated analog ensemble gives
   8.58 kt overall and 13.52 kt at >= 96 kt, the CNN ensemble 8.73 and 15.28 kt. The v3 pair head is not usable for
   within-storm comparison: on val pairs of the same storm it predicts 0.44-0.46 of the intensity change (RMSE 6.65 kt
   at a 6 h lag against an rms change of 5.75 kt). With the true changes, carrying the history forward over 24 h would
   give 7.78 kt overall and 10.99 kt at >= 96 kt, so a head trained on same-storm pairs has room to help.
7. Analog and trend network (`analog_t.py`, `train_trend.py`): the analog network with same-storm trend pairs (partner
   within +/- 24 h) in each batch at the same 384 images per step, so the budget still equals the 18-epoch CNN. Two
   variants are screened on seed 0: a separate trend head and the shared pair head. Comparators gain a sequence-input
   CNN (`train_cnn_seq.py`: the current image and the same storm's images 6, 12 and 24 h earlier), and every
   comparator is also scored with causal averaging over its own blend-selected history (`select_trend.py`).
   Result (seed 0, `experiments/logs/trend_{head,shared}_seed0.log`, `select_trend.py`): the trend heads still
   predict only 0.36-0.49 of the within-storm change (val RMSE 5.58 kt at a 6 h lag against an rms change of
   5.75 kt). Carrying the history forward with them is not better than averaging it: val RMSE 8.72 against 8.71 kt
   (separate head) and 8.89 against 8.80 kt (shared head). The trend head is therefore dropped. History averaging
   is kept as a stage for every model, and the analog network is given the sequence input instead
   (`train_analog_seq.py`: queries and references are sequences of the current image and the same storm's images
   6, 12 and 24 h earlier), to be compared with the sequence-input CNN at the same budget.
   Sequence screen (seed 0, `select_seq.py aseq_ 0`, val): the sequence-input CNN is much stronger than the
   single-image CNN (one seed 8.66 kt overall and 13.62 kt at >= 96 kt, against 9.98 and 16.70 kt). The sequence
   analog network, gated and history-averaged, gives 8.08 kt overall and 12.41 kt at >= 96 kt against 8.13 and
   13.12 kt for the history-averaged two-seed sequence CNN (differences -0.05 [-0.15, +0.06] and -0.71
   [-1.37, -0.06] kt). Its direct head alone matches the sequence CNN, so the tail gain again comes from the
   comparison with reference sequences. Seeds 1 and 2 and a sequence-input Balanced-MSE comparator
   (`train_cnn_seq.py --loss bmc`) are trained before selection.
   Three seeds (`experiments/logs/select_seq_ens3.log`, `experiments/results/select_aseq_ens3.json`). Fitting the gate on the single-image estimates and
   averaging afterwards gave blend RMSE 7.509 kt; averaging the direct and refined estimates over the history first
   and fitting the gate on the averaged estimates gave 7.490 kt, so the gate is fitted after the history stage
   (`select_seq.py`; W, K, T, H and tau chosen together on blend). On val the method gives 8.04 kt overall and
   11.96 kt at >= 96 kt; against the history-averaged sequence CNN ensemble -0.08 [-0.20, +0.03] and -1.09
   [-1.87, -0.29] kt. Seed check (`experiments/logs/select_seq_per_seed.log`): each single network, with its own
   setting and gate chosen on blend, against the three-network sequence CNN gives overall -0.04, -0.05, -0.06 kt and
   >= 96 kt -1.03, -0.92, -1.23 kt (all intervals below zero), so the development rule is met. The sequence
   Balanced-MSE CNN (one seed) is better at >= 96 kt (+0.43 [-0.08, +1.10] kt, method minus it) but 3.8 kt worse
   overall; its tail advantage is not claimed against, and overall RMSE is the registered comparison with it.
8. Test-set use. The primary test seasons were opened once for the single-image method. The trend method is developed
   on development storms only and will be scored on the same seasons once, after its own preregistration and lock;
   the paper discloses that the seasons were used before for the single-image model. The reserve seasons stay closed.
   The sequence method is registered in `research/preregistration-seq.md`; the dry run of `freeze_seq.py` on
   development storms reproduced the selection record within 0.0004 kt (`experiments/logs/dryrun_seq.log`).

## Development rule

Candidates are compared on development val storms only. A candidate goes to the protected tests only if it beats the
strongest comparator on val in overall RMSE and in major-hurricane RMSE, with seeds giving the same sign.
