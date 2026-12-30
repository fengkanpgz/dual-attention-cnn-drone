# Acoustic Drone Detection Using a Dual-Attention CNN (DACNN)
Code for the paper "Acoustic Drone Detection Using a Dual-Attention
Convolutional Neural Network". DACNN combines a frequency attention gate
(FAG) applied to the input log-Mel spectrogram with squeeze-and-excitation
(SE) channel attention inside three convolutional blocks, for binary
drone/background acoustic classification.
## Requirements
- Python >= 3.9, PyTorch >= 2.0, torchaudio, librosa, numpy, scikit-learn,
matplotlib
```bash
pip install -r requirements.txt
```
## Data
All audio is resampled to 22,050 Hz and clipped/zero-padded to 4 s, then
converted to a 128 x 128 log-Mel spectrogram (Hann window, NFFT 1024,
hop 512, 128 Mel bands, 80-11,025 Hz).
Three public corpora are used (download separately and place under `data/`):
| Corpus | Role | Source |
|---|---|---|
| DroneAudioDataset | https://github.com/saraalemadi/DroneAudioDataset|
| AuDroKSoundData |  https://mobilithek.info/offers/605778370199691264 |
| UrbanSound8K |  https://github.com/ravising-h/Urbansound8k |
- **Dataset A** (development, 701 drone / 1706 background): one fixed
stratified 70:15:15 split into train / validation / test
(`--split-seed`, default 42).
- **Dataset B** (cross-subset test, 654 drone / 524 background): shares
some underlying rotor recordings with A, so results measure
generalisation across subsets, not across previously unheard rotor
recordings (paper, section 3.1).
## Reproduction
```bash
# main model (DACNN, row A4 in table 5)
python train_dacnn.py --dataset data/datasetA --out checkpoints
# ablation A1-A4 (tables 5-6)
python train_ablation.py --dataset data/datasetA --test-dataset data/datasetB
# smoke tests
python train_dacnn.py --limit 40 --epochs 2
python train_ablation.py --seeds 42
```
## Results
`results/` contains the numbers reported in tables 5 and 6:
- `ablation_summary.md` — A1-A4 summary (mean ± std over seeds 42/43/44)
- `ablation_per_seed.csv` — per-seed scores on dataset B
- `confusion_matrices.csv` — confusion matrices summed over the three seeds
## Training configuration (paper, section 2)
| Item | Value |
| Optimiser | AdamW (beta = 0.9, 0.999; weight decay 1e-4) |
| Learning rate | 1e-3 -> 1e-6, cosine schedule, T = 80 epochs |
| Batch size | 32 |
| Gradient clipping | max norm 5.0 |
| Early stopping | patience 15 on validation F1 |
| Loss | CE + lambda_gap * L_sep (lambda = 0.1, gap = 0.15) |
| FAG | MLP 128 -> 32 -> 128, gain g in [0.6, 1.4] |
| SE | reduction ratio r = 8 |
| Dropout | 0.45 |
| Seeds | 42, 43, 44 |
| Decision threshold | 0.5 |
## Repository layout
train_dacnn.py      full model (FAG + SE) training
train_ablation.py   2x2 ablation A1-A4
results/            numbers reported in tables 5-6
﻿
