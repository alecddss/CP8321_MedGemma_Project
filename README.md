# Prostate cancer grading with MedGemma

CP8321 project: predict the ISUP grade (0–5) of PANDA prostate biopsies from what MedGemma sees in them.

## Stage 0: Preparation

You need Linux, an NVIDIA GPU and about 60 GB of free disk space. The project was tested on an RTX 5090 (32 GB);
`report.py` uses up to 24 GB of GPU memory. With less, lower `batch_size` in `report.py`.

**1. Install the packages**

Run `nvidia-smi`. The "CUDA Version" at the top right is the newest version your driver supports. Choose a PyTorch
build that is not newer than that:

| Your GPU | PyTorch build |
|---|---|
| RTX 50 series | `cu128` (default), or `cu130` if `nvidia-smi` shows 13.0 or higher |
| RTX 30 and 40 series | `cu128` (default), or `cu126` if `nvidia-smi` shows 12.6 or 12.7 |

If you don't use the default, change `cu128` in the three PyTorch lines of `requirements.txt`. If `nvidia-smi` shows a
version that is too old, [update the NVIDIA driver](https://www.nvidia.com/en-us/drivers/).

```bash
conda create -n dl python=3.11 -y
conda activate dl
pip install -r requirements.txt
python -c "import torch; print(torch.version.cuda, torch.cuda.is_available())"    # should end with True
```

**2. Get access to the PANDA dataset (Kaggle)**

- No account yet? [Sign up for Kaggle](https://www.kaggle.com/account/login?phase=startRegisterTab).
- Accept the [PANDA competition rules](https://www.kaggle.com/competitions/prostate-cancer-grade-assessment/rules);
  without this the download is refused.
- Create an API token in your [Kaggle settings](https://www.kaggle.com/settings) and save it as
  `~/.kaggle/access_token` (or `~/.kaggle/kaggle.json` for the older token file).
- Check it: `python -c "import kagglehub; kagglehub.whoami()"`

**3. Get access to MedGemma (Hugging Face)**

- No account yet? [Sign up for Hugging Face](https://huggingface.co/join).
- Accept the terms on the [MedGemma page](https://huggingface.co/google/medgemma-2-E4B-it).
- Create a read token in your [Hugging Face settings](https://huggingface.co/settings/tokens) and paste it when
  `hf auth login` asks for it.
- Check it: `hf auth whoami`

Keep both tokens private; never add them to git.

## Stage 1: Prepare the data

```bash
python data.py
```

Downloads the PANDA labels, chooses 2,902 slides from one hospital (Radboud): 2,500 for training (416 or 417 per
grade; `train.py` keeps 15% of them, 375 slides, for validation, so 2,125 train) and 402 for testing (67 per grade),
and downloads them into `dataset/` (57 GB). Regions with pen ink or black marker are skipped in stage 2. Kaggle
limits the download rate; the script waits and retries. If it stops, run it again and it continues.

## Stage 2: Generate the reports

```bash
python report.py
```

Takes several hours. MedGemma describes up to 32 tissue regions per slide, without being told the grade
(`outputs/reports/`). The script also saves MedGemma's image vector of each region (`outputs/embeddings/`), which
`--input image` uses in stage 3. If it stops, run it again and it continues.

## Stage 3: Train

```bash
python train.py                        # MedGemma reports,
python train.py --input image          # MedGemma image vectors
```

| Flag | Options |
|---|---|
| `--input` | `text` (default): MedGemma reports<br>`image`: MedGemma image vectors |
| `--model` | `transformer` (default): compares the regions with each other, predicts one of 6 grades<br>`attention`: weighted average of the regions, predicts one number |
| `--seed` | default 42 |
| `--epochs` | default 100 |

15% of the training slides are used to choose the best epoch. The model, test predictions and metrics are saved in
`outputs/`; see the training curves with `tensorboard --logdir runs`.

## Stage 4: Evaluate a saved model

```bash
python train.py --evaluate                   # the model from "python train.py"
python train.py --input image --evaluate     # the model from "python train.py --input image"
```

Loads the saved model and tests it on the 402 test slides, without training. Use the same `--input`, `--model` and
`--seed` as in training. It prints QWK, accuracy, macro F1 and the confusion matrix.

## Results

402 test slides, 67 per grade; mean ± standard deviation over seeds 42, 1 and 2. QWK is quadratic weighted kappa.

| Input | Model | QWK | Accuracy | Macro F1 |
|---|---|---|---|---|
| text | transformer | 0.582 ± 0.024 | 0.414 ± 0.031 | 0.396 ± 0.034 |
| text | attention | 0.582 ± 0.003 | 0.294 ± 0.009 | 0.266 ± 0.011 |
| image | transformer | 0.695 ± 0.019 | 0.536 ± 0.030 | 0.523 ± 0.026 |
| image | attention | 0.717 ± 0.012 | 0.348 ± 0.011 | 0.351 ± 0.012 |

`data.py` picks slides at random and `dataset/` is not in git, so a new download gives different slides and slightly
different results.

The `transformer` model and its training setup are inspired by [Grashei et al. 2026](https://arxiv.org/abs/2608.23143).
