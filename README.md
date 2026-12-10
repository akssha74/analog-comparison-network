# ACN-S: analog comparison network for tropical cyclone intensity from infrared image sequences

Code, pre-test plans with their hash records, result files and test-set predictions for the paper

> Analog Comparison Network, a Deep Learning Model Estimating Tropical Cyclone Intensity from Infrared Image
> Sequences. 3rd IEEE International Conference on Computer, Communication and Control (IC4-2027).

The trained networks and the training-storm reference embeddings are in a separate archive
(`acn-s-ic4-release-models`, see its README).

## What is here

| Path | Content |
|:--|:--|
| `experiments/code/` | data loading, networks, training, development selection, locked test scripts |
| `experiments/posthoc/` | analyses added after the tests (descriptive measures, review requests); not registered |
| `experiments/data-prep/` | download of HURSAT-B1 v06 and extraction of the 128 × 128 crops and per-image tables |
| `research/preregistration*.md` | the plans fixed before each test |
| `research/preregistration*.lock.json` | SHA-256 hash records of plan, code, networks, embeddings and selection, written before each test |
| `experiments/results/` | selection records, test results, test predictions of every model, post-hoc results |
| `verify_hashes.py` | checks the hash records against the released files |

## Protocol in brief

Development storms are the HURSAT seasons 1998–2008, split by a salted hash of the storm identifier into training,
blend and validation storms. The test seasons 2009–2015 were used twice: first for the single-image ACN
(`freeze_and_test.py`, lock `research/preregistration.lock.json`), then, after the sequence model and its hypotheses
were fixed on development storms, for ACN-S and its comparators (`freeze_seq.py`, lock
`research/preregistration-seq.lock.json`). Each test script refuses to run unless every hash matches and runs only
once. The hash records were kept with the study and were not deposited with a third party before the tests; they are
published here. The reserve seasons 1981–1997 have not been opened.

Everything in `experiments/posthoc/` and `experiments/code/train_cnn_seq_wmse.py` was added after the tests and is
descriptive: the Objective Dvorak Technique T numbers shipped with HURSAT, a Fetanat-style analog estimator, a
weighted-MSE sequence CNN, intensity-corrected comparators, per-basin and per-satellite results and ensemble spread
(`experiments/posthoc/ic4_review.py`).

## Data

All inputs are public NOAA data.

- HURSAT-B1 version 06 (NOAA NCEI), the storm tarballs for 1998–2015.
- IBTrACS version 4 (`ibtracs.ALL.list.v04r01.csv`, NOAA NCEI), for basins and label checks.

```
python experiments/data-prep/fetch_hursat.py 1998 1999 ... 2015     # tarballs -> data/hursat/
python experiments/data-prep/build_dataset.py 1998 1999 ... 2015    # crops -> data/dataset/, tables -> experiments/derived/
mv data/dataset/hursat_*.npz data/hursat/
# place ibtracs.ALL.list.v04r01.csv in data/ibtracs/
```

The image tables `experiments/derived/images_<year>.csv` record, per image, the satellite, viewing angle, best-track
wind, ODT T number and the exclusion flags applied by `experiments/code/common.py`.

## Reproduce

```
pip install -r requirements.txt
python verify_hashes.py --models ../acn-s-ic4-release-models      # optional: check the hash records

# sequence models, seeds 0, 1, 2 (settings are in each checkpoint's "config")
python experiments/code/train_analog_seq.py 0                      # ACN-S network
python experiments/code/train_cnn_seq.py 0                         # CNN-S
python experiments/code/train_cnn_seq.py 0 --loss bmc --tag bmc_   # BMSE-S
python experiments/code/select_seq.py aseq_ 0 1 2                  # development selection (blend storms)
python experiments/code/freeze_seq.py dryrun                       # test pipeline on development storms

# post-hoc analyses on the saved predictions and released networks
python experiments/code/train_cnn_seq_wmse.py 0
python experiments/posthoc/ic4_review.py saved | analog | wmse | spread
```

`freeze_seq.py run` scores the test seasons; it refuses to run when `experiments/results/test_primary_seq.json`
exists, which it does in this release. To rerun the test, remove that file and the predictions first; the result
should then match the released one up to hardware nondeterminism.

The single-image models (`analog_v3_*`, `cnn_e18_*`, `cnn_bmc_e18_*`) were trained by `train_analog.py` and
`train_cnn.py` with the settings stored in their checkpoints.

## Licence

MIT License; see `LICENSE`. The HURSAT and IBTrACS data are public NOAA data and are not redistributed here.
