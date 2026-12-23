# SimResp

**A breathing-rate network for PPG that has never seen a patient during its training.**

## Why

A network that learns from hospital recordings also learns how fast those patients breathe. The
adults of BIDMC mostly take 13 to 22 breaths per minute, and networks trained on them tend to answer
in that range for everybody: somebody who breathes 9 times a minute is often reported at 18. The
virtual patients in this folder make this visible within a minute, because their true rate is known:

```bash
python simresp/virtual_patients.py
```

SimResp is trained on simulated PPG only. Every simulated person gets a breathing rate between 4 and
45 breaths/min and, independently of it, a pulse rate between 45 and 160 beats/min (the pulse is at
least 2.5 times as fast as the breathing). There is no typical rate left that the networks could
memorise.

## Use it on your own signal

Run Python in the main folder of the repository. NumPy and SciPy are enough.

```python
from simresp import SimResp

out = SimResp()(ppg, fs)      # ppg: 1-D array, at least 32 s long; fs: sampling rate in Hz
out["rate"]                   # breaths/min in the last 32 s, one value every 3 s
out["confidence"]             # 0 to 1
out["answered"]               # True where the confidence is at least 0.6
out["waveform"]               # breathing waveform at 30 Hz
```

From the command line: `python simresp/simresp.py recording.npz` (a file with the arrays `ppg` and `fs`).

## Test your own method on the virtual patients

```python
import sys; sys.path.insert(0, "simresp")
from virtual_patients import table

table({"my method": my_function})      # my_function(ppg, fs) returns breaths/min
```

The table shows the true rate next to the rate that your function returns; a star marks an error of
more than 1 breath/min.

## Results in short

Mean absolute error in breaths/min; none of these recordings was used to train SimResp or to set its
confidence limit.

| Data set | CorrEncoder trained on BIDMC | SimResp, every window | SimResp, confidence ≥ 0.6 |
|---|---|---|---|
| BIDMC (53 adults) | 1.56 (five-fold cross-validation) | 2.47 | 1.38 (69 % of the windows) |
| CapnoBase (42 children and adults) | 6.91 | 2.81 | 1.53 (71 %) |
| MIMIC PERform (166 adults) | 3.56 | 4.50 | 2.37 (60 %) |
| WESAD, wrist (15 adults) | 4.35 | 6.83 | 4.69 (17 %) |

SimResp is not better everywhere. With every window counted, the CorrEncoder has the smaller error on
three of the four data sets, and at the wrist SimResp answers only one window in six. Its strength is
slow breathing and knowing when not to answer. `python simresp/check_tables.py` prints these numbers
and more from the stored results.

## What is in this folder

| File or folder | Content |
|---|---|
| `simulator.py` | simulated PPG with known breathing |
| `simresp.py`, `weights/` | the method: the average of five networks with 20,921 weights each |
| `train_simresp.py` | trains the five networks (needs PyTorch, about five minutes per network on a laptop) |
| `virtual_patients.py` | simulated patients with a fixed breathing rate; on Windows also `run_virtual_patients.bat` |
| `check_tables.py` | recomputes the errors from `results/window_rates.csv` |
| `results/window_rates.csv` | one row per window of 32 s: reference rate and the rate that each method reported |
| `results/` | the other stored results |
| `analysis/` | scripts of the experiments, the statistics and the figures; `analysis/queue/` has the settings and seeds of all training runs |

## Running the whole study again

1. `pip install -r requirements-training.txt`
2. Add CapnoBase, WESAD and MIMIC PERform as described in [`data/README.md`](../data/README.md).
3. Move `simresp/results/` to another place: a result that is already there is not computed again.
4. Run the scripts in this order, from the main folder of the repository:

```bash
python scripts/build_training_cache.py
python simresp/analysis/runner.py             # all training runs, several hours; start it in more than one terminal to use more cores
python simresp/analysis/m3sim.py full         # RRWaveNet trained on simulated PPG
python simresp/analysis/final_eval.py         # BIDMC, CapnoBase, WESAD
python simresp/analysis/median_rates.py
python simresp/analysis/run_probe.py          # recordings played faster and slower
python simresp/analysis/probe_all.py
python simresp/analysis/simresp.py            # SimResp and its confidence limit
python simresp/analysis/mimic.py a            # MIMIC PERform, adults, separate recordings
python simresp/analysis/mimic_join.py
python simresp/analysis/mimic.py aj           # the same adults, neighbouring recordings joined
python simresp/analysis/mimic_mix.py
python simresp/analysis/mimic.py n            # newborns
python simresp/analysis/mimic_n_ref.py
python simresp/analysis/virtual.py
python simresp/analysis/virtual_vs_real.py
python simresp/analysis/harm.py
python simresp/analysis/stress_sim.py SimResp
python simresp/analysis/export_windows.py
python simresp/analysis/make_numbers.py       # tables and statistics
python simresp/analysis/fig_overview.py
python simresp/analysis/fig_main.py
python simresp/analysis/fig_pop.py
```

`simwide2.py` and `explore2.py` belong to an extra trial with stronger slow waves that did not enter
the method.

## Data, licence and authors

There are no recordings in this folder. The reference rates in `results/window_rates.csv` were derived
from BIDMC, CapnoBase, MIMIC PERform and WESAD; please cite these data sets when you use the file (see
[`data/README.md`](../data/README.md)). MIMIC PERform is under the Open Database License, so its rows
are shared under the same licence. The code is under the [MIT License](../LICENSE).

R. I. Mokashi and S. J. Wagh, Government College of Engineering, Karad. An article about this study is
in preparation.
