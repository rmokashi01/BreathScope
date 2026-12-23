# Data

The app reads compact `.npz` copies of three public datasets from this folder.

| Folder | Dataset | Role in BreathScope | Included here? |
|---|---|---|---|
| `bidmc/` + `cohort_bidmc.csv` | BIDMC PPG and Respiration Dataset v1.0.0 (53 adult ICU records × 8 min, PPG 125 Hz, impedance respiration, two annotators' breath marks) | training (5-fold cross-validation) | **yes**: ODC Attribution License, attribution below |
| `capnobase/` + `cohort_capnobase.csv` | CapnoBase IEEE TBME Respiratory Rate Benchmark (42 cases × 8 min, PPG 300 Hz, capnogram, expert labels) | unseen test set | no: download it yourself (terms of use) |
| `wesad/` + `cohort_wesad.csv` | WESAD (15 participants, wrist E4 + chest RespiBAN, stress protocol) | unseen test set and stress detection | no: download it yourself (academic, non-commercial use) |
| `mimic_perform/` | MIMIC PERform v2.0 (1257 recordings of 32 s from 166 adult ICU patients, and 100 recordings of newborns) | unseen test set of `simresp/`; the app does not use it | no: download it yourself |

The app only lists the datasets it finds here, so it runs with BIDMC alone. The stress model that
the app uses for uploaded files is fitted from `results/wesad_stress_features.csv`, so stress
detection works without the raw WESAD data.

## Adding CapnoBase and WESAD

Put the downloads in a folder called `datasets/` in the repository (it is ignored by git):

1. **CapnoBase**: download the *IEEE TBME Respiratory Rate Benchmark* from Borealis,
   doi:[10.5683/SP2/NLB8IT](https://doi.org/10.5683/SP2/NLB8IT), and accept its terms. Then:
   ```
   python scripts/prepare_datasets.py --capnobase datasets/capnobase/data
   ```
2. **WESAD**: download `WESAD.zip` from the
   [dataset page](https://www.eti.uni-siegen.de/ubicomp/home/datasets/icmi18/) into `datasets/`. Then:
   ```
   python scripts/prepare_wesad.py              # makes datasets/WESAD_compact (reads the zip directly)
   python scripts/prepare_wesad_npz.py datasets/WESAD_compact
   ```
3. **BIDMC** (only needed to rebuild `bidmc/`): download from
   [PhysioNet](https://physionet.org/content/bidmc/1.0.0/), then
   `python scripts/prepare_datasets.py --bidmc datasets/bidmc-ppg-and-respiration-dataset-1.0.0/bidmc_csv`.

4. **MIMIC PERform** (only for the scripts in `simresp/analysis/`): download
   `mimic_perform_large_test_a_data.mat` and `mimic_perform_test_n_data.mat` from Zenodo,
   doi:[10.5281/zenodo.15906524](https://doi.org/10.5281/zenodo.15906524), into `data/mimic_perform/`.
   No conversion is needed.

## Citations and licences

- **BIDMC**: M. A. F. Pimentel et al., "Toward a Robust Estimation of Respiratory Rate From Pulse
  Oximeters", *IEEE Trans. Biomed. Eng.*, 64(8), 1914–1923, 2017, doi:10.1109/TBME.2016.2613124.
  Data from PhysioNet (Goldberger et al., *Circulation* 101(23), e215–e220, 2000) under the
  [Open Data Commons Attribution License v1.0](https://opendatacommons.org/licenses/by/1-0/).
  The files in `bidmc/` are the dataset converted to NumPy format by `scripts/prepare_datasets.py`
  (PPG, respiration, the two annotators' breath marks, monitor numerics and metadata of each record).
- **CapnoBase**: W. Karlen, S. Raman, J. M. Ansermino and G. A. Dumont, "Multiparameter
  Respiratory Rate Estimation From the Photoplethysmogram", *IEEE Trans. Biomed. Eng.*, 60(7),
  1946–1953, 2013, doi:10.1109/TBME.2013.2246160.
- **WESAD**: P. Schmidt, A. Reiss, R. Duerichen, C. Marberger and K. Van Laerhoven, "Introducing
  WESAD, a Multimodal Dataset for Wearable Stress and Affect Detection", *Proc. ACM ICMI*, 400–408,
  2018, doi:10.1145/3242969.3242985.
- **MIMIC PERform**: P. H. Charlton, "MIMIC PERform Datasets", Zenodo, version 2.0,
  doi:10.5281/zenodo.15906524, and P. H. Charlton et al., "Detecting beats in the photoplethysmogram:
  benchmarking open-source algorithms", *Physiol. Meas.*, 43(8), 085007, 2022,
  doi:10.1088/1361-6579/ac826d. Shared under the Open Data Commons Open Database License (ODbL) v1.0.
