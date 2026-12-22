Sample files for the "Upload a file" option of BreathScope

bidmc_01_ppg_125Hz.csv
    8 min of finger PPG from BIDMC record 01 (PhysioNet BIDMC PPG and Respiration Dataset),
    with a time column in seconds; the app works out the 125 Hz sampling rate from it.

bidmc_01_BVP_E4_format.csv
    The same recording resampled to 64 Hz and written in the Empatica E4 BVP raw-export layout
    (line 1: start time, line 2: sampling rate, then one sample per line), to show how a
    wearable export is read.

Note: BIDMC comes from adult intensive-care patients, not from a stress study, so the stress
probability the app shows for these files only demonstrates the pipeline.

Source and licence: M. A. F. Pimentel et al., "Toward a Robust Estimation of Respiratory Rate
From Pulse Oximeters", IEEE Trans. Biomed. Eng. 64(8), 1914-1923, 2017
(doi:10.1109/TBME.2016.2613124). Data from PhysioNet under the Open Data Commons Attribution
License v1.0 (https://physionet.org/content/bidmc/1.0.0/).
