Validation results (every table is produced by a script in scripts/; nothing is typed by hand)

beats_capnobase.csv                 beat detector vs CapnoBase expert beat marks (per case)          validate_beats.py
bidmc_cv_rate.csv                   BIDMC 5-fold CV, breathing rate per method                        evaluate_bidmc_cv.py
bidmc_cv_waveform.csv               BIDMC 5-fold CV, waveform agreement (|r|)                         evaluate_bidmc_cv.py
bidmc_cv_m4_fusion_candidates.csv   the 12 candidate rules for Method 4 (selection on BIDMC only)       evaluate_bidmc_cv.py
bidmc_cv_windows.csv, bidmc_cv_per_record.csv   window- and record-level details                     evaluate_bidmc_cv.py
capnobase_rate.csv                  CapnoBase test, breathing rate per method (+ official outputs)    evaluate_capnobase.py
capnobase_rate_clean.csv            same, windows touching expert-marked PPG artefacts removed        evaluate_capnobase.py
capnobase_rate_subgroups.csv        children/adults, spontaneous/controlled, fast/normal breathing     evaluate_capnobase.py
capnobase_timing.csv                duty cycle and I:E vs expert inspiration/expiration marks         evaluate_capnobase.py
capnobase_waveform.csv              waveform agreement with the inverted capnogram                    evaluate_capnobase.py
capnobase_windows.csv, capnobase_per_case.csv, capnobase_waveform_per_case.csv   details             evaluate_capnobase.py
wesad_resp_rate.csv                 wrist-PPG breathing rate vs chest belt, by condition              train_stress.py
wesad_resp_windows.csv              window-level details                                              train_stress.py
wesad_stress_results.csv            stress vs non-stress, leave-one-subject-out, all feature sets      train_stress.py
wesad_stress_per_subject.csv        per-person accuracy                                               train_stress.py
wesad_stress_loso_predictions.csv   per-window probabilities from the held-out-person models          train_stress.py
wesad_stress_features.csv           the feature table (also used to fit the app's stress model)       train_stress.py
recommender_table.csv               method recommendation by signal quality and breathing speed      build_recommender.py
paired_tests.json                   Wilcoxon tests (per case / per participant) and feature AUCs    paired_tests.py
figures/                            dissertation figures                                              make_figures.py

Units: breathing rate in breaths/min; MAE = mean absolute error; LoA = Bland-Altman 95 % limits of
agreement; coverage / windows answered = share of 32 s windows for which a method gave a rate.
