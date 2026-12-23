# BreathScope

**Breathing and stress from an ordinary PPG pulse signal.**

[![tests](https://github.com/rmokashi01/BreathScope/actions/workflows/tests.yml/badge.svg)](https://github.com/rmokashi01/BreathScope/actions/workflows/tests.yml)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB)
![Streamlit app](https://img.shields.io/badge/app-Streamlit-FF4B4B)
![Runs on CPU](https://img.shields.io/badge/inference-NumPy%20only-013243)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25561713.svg)](https://doi.org/10.5281/zenodo.25561713)

A smartwatch or a finger clip already records the photoplethysmogram (PPG), the optical pulse
wave. Breathing leaves three small traces in it: the baseline drifts, the beat height changes and
the heart rate speeds up and slows down with every breath. BreathScope recovers the **breathing
waveform and breathing rate** from these traces, compares four extraction methods on the same
recording, and uses the **pulse and the breathing together to detect psychological stress**.

It is the software of my M.Tech dissertation, *Deep Learning-based Respiration Extraction from PPG
for Multimodal Stress Detection*, at Government College of Engineering, Karad (guide:
Dr. Sanjeev J. Wagh).

![BreathScope overview page: PPG input, reference capnogram and the breathing recovered by Method 4](docs/images/app_overview.png)

## Highlights

- **Four methods on one recording.** Three published methods and the proposed Method 4 run side by
  side, with agreement statistics and a per-recording recommendation.
- **Honest validation across datasets.** Every learned model of the app is trained only on BIDMC (adult ICU)
  and tested on two datasets it never saw: CapnoBase (children and adults, capnography reference)
  and WESAD (wrist sensor, stress protocol). Every number below is produced by a script in
  [`scripts/`](scripts) and stored in [`results/`](results).
- **Runs on any laptop, offline.** The trained networks run on a small NumPy inference engine
  ([`breathscope/nn_numpy.py`](breathscope/nn_numpy.py)) whose outputs are checked against
  PyTorch in the tests. No GPU and no PyTorch are needed to use the app.
- **From signal to decision.** Beat detection, signal-quality checks, breathing extraction, breath
  timing and features, stress probability, and one output folder per patient with CSV files and
  figures.

## How it works

![Pipeline: patient PPG data, method selection (M1 to M4), files per patient, stress analysis](results/figures/fig01_framework.png)

1. **Patient PPG data**: a benchmark recording or your own file. The PPG is resampled and
   filtered, beats are detected and every 10 s segment gets a signal-quality score.
2. **Method selection**: a method guide explains the options; Method 4 always runs.
3. **Files per patient**: each method writes its breathing waveform, rate per 32 s window, breath
   times, breath features and a figure.
4. **Stress analysis**: pulse-rate variability and breathing features over 60 s windows go into a
   random forest trained on the WESAD stress study.

### The four methods

| | Method | Type | Original work |
|---|---|---|---|
| **M1** | Smart Fusion of the three respiratory modulations (RIIV, RIAV, RIFV) | signal processing | Karlen et al., *IEEE TBME*, 2013 |
| **M2** | CorrEncoder, published architecture (18,441 weights) | 1-D convolutional encoder-decoder | Davies and Mandic, *Biomed. Signal Process. Control*, 2023 |
| **M3** | RRWaveNet, published architecture (6.86 M weights) | multiscale residual CNN, rate only | Osathitporn et al., *IEEE Internet of Things J.*, 2023 |
| **M4** | **Quality-aware modulation CorrEncoder (proposed, 22,121 weights)** | encoder-decoder with a quality gate | this work |

What Method 4 adds:

- **Physiology-informed input.** The PPG and its three respiratory modulations enter the network
  together as four channels, instead of the PPG alone.
- **Training for shape and for unseen people.** A correlation loss with a smoothness penalty, and
  a time-scale augmentation that speeds up the heart and the breathing together, so a model trained
  on adults can follow the fast breathing of children.
- **Consistent targets.** The sign of the impedance reference in BIDMC is not fixed; the training
  targets are polarity-harmonised.
- **A quality gate.** 32 s windows whose PPG fails the quality check get no answer instead of a
  guess.

## Results

Breathing-rate error, as mean absolute error in breaths/min over 32 s windows; the share of windows
for which the method gave a rate is in brackets. Lowest error per dataset in bold.

| Method | BIDMC, 5-fold CV (training data) | CapnoBase, unseen | WESAD wrist, unseen |
|---|---|---|---|
| M1 Smart Fusion | 4.16 (52 %) | **1.23** (73 %) | 7.36 (69 %) |
| M2 CorrEncoder | **1.56** (100 %) | 6.91 (100 %) | 4.35 (100 %) |
| M3 RRWaveNet | not cross-validated | 7.62 (100 %) | **4.08** (100 %) |
| M4 proposed | 1.58 (96 %) | 5.86 (100 %) | 4.28 (100 %, gate off) |
| *Official Smart Fusion output of the CapnoBase authors* | | *1.36 (55 %)* | |

With its quality gate on, Method 4 answers only 18 % of the wrist windows of WESAD (error 4.25),
because most wrist PPG fails the quality check; the gate-off result is shown above.

**What the experiments show**

- **Within the training data the networks win**: M2 and M4 reach 1.56 and 1.58 breaths/min on
  BIDMC under subject-wise cross-validation.
- **On unseen data the classical method wins where it answers**: Smart Fusion gives 1.23
  breaths/min on CapnoBase but skips 27 % of the windows. Method 4 is the best of the networks
  there (5.86, against 7.62 for RRWaveNet, Wilcoxon p = 0.005, and 6.91 for CorrEncoder,
  p = 0.065).
- **Method 4 recovers the breathing waveform best**: median best-lag correlation with the
  capnogram 0.58 on CapnoBase (Smart Fusion 0.51, CorrEncoder 0.35), and mean |r| 0.55 against the
  impedance reference on BIDMC.
- **Beat detection**: against 27,815 expert-marked beats in CapnoBase, sensitivity 99.83 % and
  positive predictive value 100 %.

**Stress detection** (stress against non-stress on WESAD, leave-one-subject-out, random forest;
p-values from Wilcoxon tests on the per-participant accuracy against PRV alone):

| Features | Accuracy |
|---|---|
| Pulse-rate variability (PRV) | 84.4 % |
| PRV + breathing extracted from the wrist PPG (Method 4) | 84.4 % (no gain, p = 0.81) |
| PRV + breathing from the chest belt | 90.5 % (p = 0.022) |
| PRV + Method 4 breathing + EDA + temperature + motion (wrist only) | 90.2 % (p = 0.026) |

Breathing helps stress detection only when it is measured well. The stress information lies in
how irregular the breath intervals are (AUC 0.87 for the chest belt), not in the breathing rate
(AUC 0.51), and the breathing extracted from wrist PPG does not yet capture that irregularity.

All tables are in [`results/`](results) (see [`results/README.txt`](results/README.txt)) and the
figures in [`results/figures/`](results/figures).

## SimResp: trained on simulated pulse signals only

The networks above learned from BIDMC, and on unseen people they tend to repeat the breathing rates
of BIDMC. The folder [`simresp/`](simresp) takes the patients out of the training: a simulator draws
the breathing rate and the pulse rate of every virtual patient independently, five small networks
learn from these signals, and a confidence value says which answers to trust. The same folder has
virtual patients with a known breathing rate, to test any other method, and all scripts and results
of the study.

```bash
python simresp/virtual_patients.py     # true rate against the rate that each method reports
python simresp/check_tables.py         # errors on four data sets, from the stored results
```

It is not better in every case: see the table in [`simresp/README.md`](simresp/README.md).

## Screenshots

| Breathing from four methods against the capnogram | Stress probability through the WESAD protocol |
|---|---|
| ![Breathing tab](docs/images/app_breathing.png) | ![Stress tab](docs/images/app_stress.png) |

![Compare and recommend page](docs/images/app_compare.png)

## Quick start

**Windows, no command line**

1. Install Python 3.9 or newer from [python.org](https://www.python.org/downloads/) and tick
   *Add python.exe to PATH*.
2. Download this repository (*Code → Download ZIP*) and unzip it.
3. Double-click `setup_once.bat` (installs the packages; needs internet once).
4. Double-click `run_app.bat`. The app opens in the browser at http://localhost:8501.

**Any operating system**

```bash
git clone https://github.com/rmokashi01/BreathScope.git
cd BreathScope
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

To try it, choose **Benchmark recording → BIDMC**, or **Upload a file** with one of the files in
[`samples/`](samples), and press **Run analysis**.

### Your own recordings

The app reads CSV or TXT files with one or more numeric columns (a time column in seconds, if
present, gives the sampling rate), PhysioNet BIDMC `*_Signals.csv` files, Empatica E4 `BVP.csv`
exports and CapnoBase `.mat` files (`pip install h5py`). At least one minute of PPG is needed.

A folder of recordings can be processed without the app:

```bash
python scripts/run_pipeline.py --folder path/to/csv_files --fs 100 --column PPG --methods m1,m2,m4
```

## Datasets

| Dataset | Used for | In this repository |
|---|---|---|
| [BIDMC PPG and Respiration](https://physionet.org/content/bidmc/1.0.0/) (53 adult ICU recordings) | training, 5-fold cross-validation | yes, converted copy (ODC Attribution License) |
| [CapnoBase TBME RR Benchmark](https://doi.org/10.5683/SP2/NLB8IT) (42 children and adults) | unseen test | no, download and prepare it |
| [WESAD](https://www.eti.uni-siegen.de/ubicomp/home/datasets/icmi18/) (15 participants, wrist and chest) | unseen test and stress detection | no, download and prepare it |
| [MIMIC PERform](https://doi.org/10.5281/zenodo.15906524) (166 adult ICU patients, Large Testing Dataset) | unseen test, only in [`simresp/`](simresp) | no, download it |

The app runs with BIDMC alone. [`data/README.md`](data/README.md) explains how to add the other
datasets and gives their citations.

## Reproducing the results

Training needs PyTorch (`pip install -r requirements-training.txt`). With the datasets in
`datasets/` (see [`data/README.md`](data/README.md)):

```bash
python scripts/prepare_datasets.py --capnobase datasets/capnobase/data --bidmc datasets/bidmc_csv
python scripts/validate_beats.py            # beat detector against CapnoBase expert beats
python scripts/build_training_cache.py
python scripts/fit_m1_signs.py              # orientation of the Method 1 modulations (BIDMC only)
python scripts/train_correncoder.py --method m2 --hop 288 --tag m2_official
python scripts/train_correncoder.py --method m4 --inputs ppg,riiv,riav,rifv --loss corrsmooth --aug full --hop 45 --harmonise 1 --tag m4_proposed
python scripts/train_rrwavenet.py --threads 2
python scripts/evaluate_bidmc_cv.py         # also fixes Method 4's fusion rule on BIDMC (models/m4_config.json)
python scripts/evaluate_capnobase.py
python scripts/prepare_wesad.py && python scripts/prepare_wesad_npz.py datasets/WESAD_compact
python scripts/train_stress.py
python scripts/build_recommender.py
python scripts/make_figures.py
python scripts/paired_tests.py              # Wilcoxon tests and single-feature AUCs quoted above
```

The ablation models are trained by the commands in `run_ablations.bat`.

## Tests

```bash
pip install pytest
python -m pytest tests
```

- `tests/test_core.py`: beat detection, rate estimators, breath timing and features on synthetic
  signals with a known answer.
- `tests/test_numpy_parity.py`: the NumPy engine against PyTorch for all three network
  architectures (skipped when PyTorch is not installed).
- `tests/test_simresp.py`: the simulator, SimResp on virtual patients with a known breathing rate,
  and the stored results of the study.
- `tests/test_app.py`: opens every page of the app headlessly and runs the analysis on each
  dataset found in `data/`.

## Project structure

```
app.py                   Streamlit app (7 pages)
breathscope/             library: beats, signal quality, the four methods, rates, breath features,
                         pulse-rate variability, stress model, export, NumPy inference engine
models/                  trained weights (.npz), training settings (.json), BIDMC folds
data/                    BIDMC copy used by the app; CapnoBase and WESAD are added locally
results/                 every validation table (CSV) and the figures
scripts/                 data preparation, training, evaluation, figures, batch processing
simresp/                 SimResp: simulator, trained weights, virtual patients, study scripts and results
samples/                 two PPG files for the upload option
tests/                   unit tests, NumPy-PyTorch parity, app smoke test
docs/images/             screenshots used in this README
outputs/                 patient folders saved by the app
```

## Publications

Papers arising from this work (author lists as in the papers):

1. **R. I. Mokashi** and S. J. Wagh, "Photoplethysmography-Based Stress Detection: A
   Pipeline-Oriented Review of Signal Quality, Multimodal Fusion, and Cross-Subject
   Generalization," *Fifth International Conference on Networking, Communication and Computing
   Technology (NCCT-2026)*, Hinweis, October 2026. Accepted and presented.
2. S. J. Wagh, C. J. Bethencourt Estrella, R. L. Rodríguez Expósito and **R. I. Mokashi**, "A
   Multi-Domain Feature Extraction Pipeline for Characterizing Respiratory Rhythm from Real
   Physiological Signals: Implementation on the BIDMC Dataset," *5th Congress on Smart Computing
   Technologies (CSCT 2026)*, NIT Sikkim, December 2026. Accepted and presented; to appear in
   Springer *Smart Innovation, Systems and Technologies*.

## Citation

If you use BreathScope, please cite the software (see also [`CITATION.cff`](CITATION.cff)) and the
original papers of the methods and datasets you use:

```bibtex
@software{Mokashi_BreathScope_2026,
  author  = {Mokashi, Rehan Imran},
  title   = {{BreathScope}: respiration extraction from the photoplethysmogram and multimodal stress detection},
  year    = {2026},
  version = {1.1.0},
  doi     = {10.5281/zenodo.25561713},
  url     = {https://github.com/rmokashi01/BreathScope},
  license = {MIT}
}
```

## Acknowledgements

- My guide, **Dr. Sanjeev J. Wagh**, Principal, Government College of Engineering, Karad.
- The creators of the datasets: BIDMC (Pimentel et al., 2017, via PhysioNet), CapnoBase (Karlen
  et al., 2013), WESAD (Schmidt et al., 2018) and MIMIC PERform (Charlton et al., 2022).
- The authors of the published methods: Smart Fusion (Karlen et al., 2013; see also the RRest
  toolbox, [peterhcharlton/RRest](https://github.com/peterhcharlton/RRest)), CorrEncoder (Davies and
  Mandic, 2023,
  [harryjdavies/correncoder_ppg_respiration](https://github.com/harryjdavies/correncoder_ppg_respiration))
  and RRWaveNet (Osathitporn et al., 2023,
  [IoBT-VISTEC/RRWaveNet](https://github.com/IoBT-VISTEC/RRWaveNet)). Methods 2 and 3 here are
  re-implementations of the published architectures, retrained on BIDMC, so their numbers differ
  from those in the original papers.

## Disclaimer

BreathScope is research software. It is not a medical device and must not be used for diagnosis
or treatment decisions.

## Licence

The code in this repository is released under the [MIT License](LICENSE). The datasets keep their
own licences (see [`data/README.md`](data/README.md)), and the published methods belong to their
authors; please cite their papers.

## Contact

**Rehan Imran Mokashi**, M.Tech (Computer Science and Engineering), Government College of
Engineering, Karad. E-mail: rehanmokashi786@gmail.com
