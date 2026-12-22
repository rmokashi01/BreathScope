@echo off
rem Ablation variants of Method 4 (each trained on BIDMC only, evaluated by scripts/evaluate_capnobase.py)
cd /d "%~dp0"
python scripts/train_correncoder.py --method m4 --inputs ppg,riiv,riav,rifv --loss corrsmooth --aug full --hop 45 --harmonise 0 --cv 0 --tag abl_noharm
python scripts/train_correncoder.py --method m2 --hop 288 --harmonise 1 --cv 0 --tag abl_m2_harm
python scripts/train_correncoder.py --method m4 --inputs ppg --loss corrsmooth --aug none --hop 45 --harmonise 1 --cv 0 --tag abl_ppg_noaug
python scripts/train_correncoder.py --method m4 --inputs ppg,riiv,riav,rifv --loss corrsmooth --aug none --hop 45 --harmonise 1 --cv 0 --tag abl_4ch_noaug
python scripts/train_correncoder.py --method m4 --inputs ppg --loss corrsmooth --aug full --hop 45 --harmonise 1 --cv 0 --tag abl_ppg_aug
python scripts/train_correncoder.py --method m4 --inputs ppg,riiv,riav,rifv --loss corr --aug full --hop 45 --harmonise 1 --cv 0 --tag abl_4ch_aug_nosmooth
pause
