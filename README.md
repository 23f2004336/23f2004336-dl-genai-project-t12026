<div align="center">

# 🎵 Messy Mashup — Music Genre Classification 🎶

*Turning Noisy Stems into Genre Labels: A Deep Learning Approach to Robust Audio Classification Under Real-World Conditions*

[![Python](https://img.shields.io/badge/Python-3.11+-3776ab?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-AST-ffd21e?style=flat-square&logo=huggingface&logoColor=black)](https://huggingface.co)
[![librosa](https://img.shields.io/badge/librosa-0.10+-00b4d8?style=flat-square)](https://librosa.org)
[![WandB](https://img.shields.io/badge/Weights_&_Biases-Tracked-ffbe00?style=flat-square&logo=weightsandbiases&logoColor=black)](https://wandb.ai)
[![License](https://img.shields.io/badge/License-Competition-9c36b5?style=flat-square)](.)

[![Status](https://img.shields.io/badge/Status-Complete-2ea44f?style=flat-square)](.)
[![Score](https://img.shields.io/badge/Macro_F1-0.920_🏆-gold?style=flat-square)](.)
[![IIT Madras](https://img.shields.io/badge/IIT_Madras-DS_Programme-003366?style=flat-square)](.)
[![Term](https://img.shields.io/badge/Term-T1_2026-orange?style=flat-square)](.)
[![Demo](https://img.shields.io/badge/🤗_Live_Demo-Hugging_Face_Space-ffd21e?style=flat-square)](https://huggingface.co/spaces/Shrishti03/Messy_Mashup_Music_Genre_Classifier)

---

### 🌟 An end-to-end deep learning solution using the Audio Spectrogram Transformer (AST) with synthetic mashup augmentation and ESC-50 noise injection to classify music genres from noisy, mixed audio — achieving a **Macro F1 of 0.920** on the test leaderboard.

🎧 [Live Demo](https://huggingface.co/spaces/Shrishti03/Messy_Mashup_Music_Genre_Classifier) • 🚀 [Quick Start](#-getting-started) • 🏆 [Results](#-results--performance) • 🧠 [Models](#-model-architectures) • 🔬 [Experiments](#-experiment-history) • 📖 [Documentation](#-training-setup)

</div>

---

## 📋 Table of Contents

- 🎯 [Project Overview](#-project-overview)
- ⚙️ [End-to-End Pipeline](#%EF%B8%8F-end-to-end-pipeline)
- ✨ [Key Features](#-key-features)
- 🧠 [Model Architectures](#-model-architectures)
- 📊 [Dataset & Preprocessing](#-dataset--preprocessing)
- 🔬 [Experiment History](#-experiment-history)
- ⚙️ [Training Setup](#%EF%B8%8F-training-setup)
- 📈 [Results & Performance](#-results--performance)
- 🎯 [Inference Strategy](#-inference-strategy)
- 🔍 [Error Analysis](#-error-analysis)
- ⚠️ [Limitations](#%EF%B8%8F-limitations)
- 💡 [Key Learnings](#-key-learnings)
- 🗂️ [Project Structure](#%EF%B8%8F-project-structure)
- 🚀 [Getting Started](#-getting-started)
- 📚 [References](#-references)
- 👤 [Author](#-author)

---

## 🎯 Project Overview

Music genre classification sounds simple — listen to a song and say whether it's jazz, metal, or pop. This competition makes it significantly harder **on purpose**.

Instead of clean, well-produced songs, the test data consists of **noisy mashups**: instrument stems from *different songs of the same genre* are mixed together, tempos are synchronized, and random environmental noise is layered on top. A model that simply memorises what a specific song sounds like will **fail badly** on the test set.

| 🎲 Aspect | 🎵 Training Data | 🎛️ Test Data |
|---|---|---|
| Format | Clean instrument stems | Noisy stem mashups |
| Composition | Single song per sample | Stems from multiple songs mixed |
| Noise | None | ESC-50 noise at random intensities |
| Tempo | Original | Synchronized (tempo-stretched) |
| Challenge | Learn clean features | Generalize to noisy, mixed audio |

**10 Target Genres:** `blues` · `classical` · `country` · `disco` · `hiphop` · `jazz` · `metal` · `pop` · `reggae` · `rock`

**Evaluation Metric:** Macro F1-Score — each genre weighted equally regardless of sample count.

---

## ⚙️ End-to-End Pipeline

```
┌─────────────────────────────────────────────────────────┐
│           Raw Instrument Stems                          │
│    drums.wav · bass.wav · vocals.wav · others.wav       │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│         Synthetic Mashup Generation                     │
│  • Each stem drawn from a random song of the genre      │
│  • Random volume weights per stem: Uniform(0.5, 1.5)   │
│  • ESC-50 noise on 70% of mashups (0.2 × noise)         │
│  • 800 mashups/genre × 10 genres = 8,000 total files    │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│         Audio Normalization                             │
│         y = y / (max(|y|) + 1e-9)                       │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
┌──────────────────┬────┴───────────────────┐
│  AST Path        │     CNN / ResNet Path  │
│  [1024 × 128]    │     [313 × 128]        │
│  ASTFeatureExtr. │     librosa            │
└──────┬───────────┴──────────┬─────────────┘
       │                      │
       ▼                      ▼
┌──────────────┐   ┌──────────────────────┐
│     AST      │   │   CNN  │  ResNet18   │
│  Transformer │   │  Conv  │  Transfer   │
└──────┬───────┘   └──────────────┬───────┘
       │                          │
       └──────────┬───────────────┘
                  ▼
┌─────────────────────────────────────────────────────────┐
│         Multi-Crop Inference                            │
│  AST: 36 crops (3 time shifts × 12 crops/shift)         │
│  CNN/ResNet: 8 evenly spaced crops                      │
└───────────────────────┬─────────────────────────────────┘
                        │
                        ▼
               Confidence-weighted average of logits → argmax → 🎵 Genre Label
```

---

## ✨ Key Features

- 🎛️ **Synthetic Mashup Augmentation** — 8,000 pre-generated noisy mashup files built from real stems to bridge the train-test distribution gap
- 🔊 **ESC-50 Noise Injection** — Environmental noise added at randomized intensities during training to simulate test conditions
- ⏱️ **Time-domain augmentation** — random time shift and time stretch (rate 0.9–1.1) on every training crop
- 🤖 **Audio Spectrogram Transformer** — Pretrained on AudioSet; self-attention enables global temporal reasoning across the full spectrogram
- 📸 **Multi-Crop TTA** — 36-crop sliding window inference (3 time shifts × 12 crops), confidence-weighted, for stable, noise-robust predictions
- 🧩 **Reusable inference module** — [`src/inference.py`](src/inference.py) runs the same 36-crop inference on any audio file or on the full test set
- 📊 **Weights & Biases Tracking** — Every experiment logged with training loss and validation F1 per step
- 🧪 **10 Experiments** — Systematic exploration from simple CNN to fine-tuned AST, documenting every failure and fix

---

## 🧠 Model Architectures

### 🥇 Audio Spectrogram Transformer (AST) — *Final Solution*

> Checkpoint: `MIT/ast-finetuned-audioset-10-10-0.4593`

The AST treats the Mel spectrogram as a sequence of image patches and applies transformer self-attention across all of them simultaneously. Every patch can attend to every other patch — connecting patterns at second 2 with patterns at second 8. This global reasoning is exactly what genre classification requires, since genre is a **holistic property** defined by how music evolves over time, not by any single moment.

```
Mel Spectrogram [1024 × 128]
        │
        ▼
  Patch Embedding
  (split into square patches → vectors)
        │
        ▼
  Transformer Encoder Layers
  (Self-Attention: every patch ↔ every patch)
        │
        ▼
  Classification Head (10 genres)
  [Original head replaced via num_labels=10]
```

| 🔧 Property | 📋 Value |
|---|---|
| Pretrained on | AudioSet (large-scale audio dataset) |
| Trainable parameters | 86,196,490 |
| Input shape | `[1024, 128]` Mel spectrogram |
| Fine-tuning | All layers end-to-end |
| Final layer | Replaced — `num_labels=10`, `ignore_mismatched_sizes=True` |

---

### 🥈 CNN from Scratch

A 3-block convolutional network trained entirely from scratch on Mel spectrograms.

```
Input [1, 313, 128]
  → Conv2D(1→32, 3×3) + BatchNorm + ReLU + MaxPool
  → Conv2D(32→64, 3×3) + BatchNorm + ReLU + MaxPool
  → Conv2D(64→128, 3×3) + BatchNorm + ReLU + MaxPool
  → AdaptiveAvgPool(4×4) → Flatten
  → Linear(2048→256) + ReLU + Dropout(0.3)
  → Linear(256→10)
```

**Limitation:** CNNs can only look at small local patches at a time. This local inductive bias is fundamentally mismatched with genre recognition, which requires understanding long-range temporal structure.

---

### 🥉 ResNet18 with Transfer Learning

Pretrained ImageNet ResNet18 adapted for audio classification.

- Single-channel spectrogram stacked **3×** to simulate RGB input
- `conv1` replaced to better suit spectrogram structure
- Final FC layer replaced with `Linear(512 → 10)`
- All layers fine-tuned end-to-end for 5 epochs

---

## 📊 Dataset & Preprocessing

### 📁 Directory Structure

```
messy_mashup/
├── genres_stems/           # Training data (4,000 WAV stem files)
│   ├── blues/
│   │   ├── song_001/
│   │   │   ├── drums.wav
│   │   │   ├── bass.wav
│   │   │   ├── vocals.wav
│   │   │   └── others.wav
│   │   └── ...  (100 songs per genre)
│   ├── classical/
│   └── ...  (10 genres total)
├── ESC-50-master/          # Noise augmentation source
│   ├── audio/              # 2,000 noise clips, 50 classes
│   └── meta/esc50.csv
├── mashups/                # Test set — 3,020 unlabeled files
├── test.csv                # id → filename mapping
└── sample_submission.csv   # Submission format template
```

### 🔀 Data Splitting

- **Total songs:** 1,000 (100 per genre)
- **Synthetic set:** 8,000 mashups (800 per genre), each mixing stems from random songs of one genre
- **Split:** the 8,000 mashups are split 80/20, stratified by genre (6,400 train / 1,600 validation)

> ⚠️ The split is done on mashups, not on songs, so the same songs' stems can appear in both training and validation
> mashups. Validation F1 is therefore optimistic. The hidden test leaderboard (0.920) is the reliable number.

### 🎛️ Mashup Construction (per training sample)

```python
# 1. For each stem type, pick a random song of the genre and load that stem at 16,000 Hz
tracks = [load(random_song(genre) / stem, sr=16000) for stem in ["drums", "bass", "vocals", "other"]]

# 2. Trim all stems to the shortest one
tracks = [t[:min_len] for t in tracks]

# 3. Apply random volume weights
weights = np.random.uniform(0.5, 1.5, size=4)
mix = sum(w * t for w, t in zip(weights, tracks))

# 4. On 70% of mashups, add an ESC-50 clip at 0.2 loudness over a random half-length window
if random.random() < 0.7:
    mix[start:start + half] += 0.2 * noise[:half]

# 5. Normalize
mix = mix / (np.max(np.abs(mix)) + 1e-6)

# Training-time augmentation (every epoch, on a random 10 s crop):
#   + ESC-50 noise at Uniform(0.05, 0.20), random roll of ±2,000 samples, time stretch Uniform(0.9, 1.1)
```

---

## 🔬 Experiment History

The final score of **0.920** emerged only on the 10th attempt. Nine experiments failed in different ways — understanding those failures is as important as the final solution.

| # | 🧪 Approach | 🏗️ Architecture | 📊 Test F1 | 📝 Notes |
|---|---|---|---|---|
| 1 | Simple DeepCNN | 64-128-256-512 | `0.66` | Best CNN result. `others.wav` only |
| 2 | Enhanced CNN (5 blocks) | 64-128-…-1024 | `0.42` | Pre-made mashups with wrong path weights |
| 3 | CNN + SE-Attention | DeepCNN + Squeeze-Excite | `0.20` | Val F1 = 0.68 → test collapsed. Severe overfit |
| 4 | Ensemble v1 | 32-64-128-256 | `0.18` | Architecture bug: half-sized channels, 500K params |
| 5 | Ensemble v2 | 32-64-128-256 | `0.18` | Same bug repeated before identifying the issue |
| 6 | AST wrong config v1 | SR=22,050 Hz, 3s clips | `0.23` | Wrong sample rate and clip duration |
| 7 | AST wrong config v2 | SR=22,050 Hz, hop=64 | `0.23` | Adjusted hop but SR still wrong |
| 8 | AST correct config | SR=16,000, clean stems | `0.11` | Correct config but trained on clean audio only |
| 9 | AST + 3-segment TTA | SR=16,000, `others.wav` | `0.45` | Multi-crop helped but >1,100 predictions were `blues` |
| **10** | **AST + mashup aug** | **SR=16,000, all stems** | **`0.920` ✅** | **Correct config + mashup mixing + noise injection** |

### 💥 Why Most Experiments Failed

| 🔴 Observation | 💡 Lesson Learned |
|---|---|
| High val F1 but low test F1 | Validating on clean stems gives a false signal — val must match test conditions |
| More CNN layers → worse test score | With 100 songs/genre, extra capacity causes memorisation, not generalisation |
| Wrong sample rate → near-random output | AST checkpoint requires **exactly** 16,000 Hz and 10-second clips |
| AST on clean data fails noisy test | Model only handles noisy audio once **trained** with similar noise |
| `others.wav` alone beat all 4 stems | Melody/harmony stem carries more genre info than rhythmic stems |

---

## ⚙️ Training Setup

| ⚙️ Setting | 🥇 AST | 🥈 CNN | 🥉 ResNet18 |
|---|---|---|---|
| Optimizer | AdamW | Adam | Adam |
| Loss Function | CrossEntropyLoss | CrossEntropyLoss | CrossEntropyLoss |
| Learning Rate | `1e-5` constant | `3e-4` constant | `3e-4` constant |
| Batch Size | 8 | 16 | 16 |
| Epochs | 5 | 10 | 5 |
| Sample Rate | 16,000 Hz | 16,000 Hz | 16,000 Hz |
| Clip Duration | 10 seconds | 10 seconds | 10 seconds |
| Spectrogram Shape | `[1024, 128]` | `[313, 128]` | `[313, 128]` |
| Train/Val Split | 80/20 stratified | 80/20 stratified | 80/20 stratified |
| Model Saving | Best val F1 | Best val F1 | Best val F1 |

> **Why `1e-5` for AST?** The low constant learning rate protects the strong pretrained AudioSet representations from being overwritten. Fine-tuning too aggressively would destroy the features that make AST powerful.

**🔄 Data Augmentation (training only):**
- 🎚️ Random per-stem volume weighting: `Uniform(0.5, 1.5)`
- 🔊 ESC-50 noise injection: `Uniform(0.05, 0.20)` loudness

---

## 📈 Results & Performance

### 🏆 Final Leaderboard

| 🏅 Rank | 🤖 Model | 🏗️ Type | 📊 Test Macro F1 | ⏱️ Epochs |
|---|---|---|---|---|
| 🥇 1st | AST (`MIT/ast-finetuned-audioset`) | Transformer | **0.920** | 5 |
| 🥈 2nd | CNN (from scratch) | Convolutional | 0.551 | 10 |
| 🥉 3rd | ResNet18 (ImageNet pretrained) | Residual CNN | 0.543 | 5 |

### 📉 Training Metrics

| 🤖 Model | 📉 Start Loss | 📈 Best Val Loss | 🎯 Best Val F1 | 🔑 Best Epoch |
|---|---|---|---|---|
| AST | ~0.60 | ~0.18 | 0.92–0.95 † | — |
| CNN | ~2.30 | ~1.05 | 0.551 | Epoch 8 |
| ResNet18 | ~2.30 | ~1.40 | 0.812 | Epoch 3 |

† Validation F1 for AST is optimistic because songs are shared between the train and validation mashups (see
[Data Splitting](#-data-splitting)). One logged run in `notebooks/ast-experiment-log.ipynb` reaches 0.925 at epoch 2
and 0.951 at epoch 4. **0.920 is the hidden test leaderboard score.**

The AST training loss dropped steadily from ~0.60 → ~0.17 with no spikes, confirming stable fine-tuning. CNN and ResNet18 both started at ~2.30 and displayed classic overfitting signatures in later epochs (training loss down, validation loss up).

---

## 🎯 Inference Strategy

### Step 1 — 🔧 Normalize

```python
y = y / (np.max(np.abs(y)) + 1e-9)
```

Scales the loudest point to 1.0. Ensures quiet and loud recordings produce spectrograms at the same energy scale, preventing flat spectrograms from confusing the model.

### Step 2 — 🪟 Multi-Crop Prediction

| 🤖 Model | 🪟 Crops | 📐 Strategy |
|---|---|---|
| CNN / ResNet18 | 8 | Evenly spaced: `step = max((len(audio) - crop_len) // (n_crops - 1), 1)` |
| **AST** | **36** | **3 time-shift rolls × 12 evenly spaced crops per shift** |

Files shorter than 10 seconds are zero-padded. Each crop is normalized independently and passed through the model.

### Step 3 — ➕ Confidence-Weighted Average and Decide

```python
weight = softmax(logits_crop).max()             # how confident the model is on this crop
logits_sum += weight * logits_crop
final_logits = logits_sum / total_weight
pred = final_logits.argmax()                    # genre with highest weighted logit
```

Averaging over 36 crops smooths out noise on individual segments, and weighting by confidence lets clean, clear
segments count more than segments drowned in noise. (CNN / ResNet18 use a plain mean over 8 crops.)

---

## 🔍 Error Analysis

### CNN & ResNet18 — Common Confusions

| ❌ Confused Pair | 🎵 Reason |
|---|---|
| Rock ↔ Metal | Both have distorted guitars and loud percussion |
| Blues ↔ Jazz | Similar chord structures and instrumental palettes |
| Disco ↔ Pop | Similar synthesiser-driven, beat-heavy production style |

### AST — Remaining Weak Spots

- **🔊 Very loud noise** — When noise competes with or drowns out the music, even AST degrades. Classical music (quiet, delicate textures) is most affected.
- **🎸 Atypical stem combinations** — Mashups where the most prominent instrument is uncharacteristic for the genre can mislead the model even at low error rates.

---

## ⚠️ Limitations

| ⚠️ Limitation | 📋 Details |
|---|---|
| 🔊 Very loud noise | No denoising step applied before the feature extractor |
| 🐢 Slow to train | 86M parameters — ~3 hours per run on a single GPU |
| 🔗 Pretrained weight dependency | Training AST from scratch on 1,000 songs would likely fail |
| ⏱️ Fixed 10s context window | Cannot connect patterns across longer musical progressions (e.g. 30s developments) |
| 🔀 Song-level leakage in validation | Train/val split is on mashups, not songs, so validation F1 overstates generalisation |
| 🎵 Limited tempo augmentation | Time stretch is only ±10%; test mashups are tempo-synchronised across songs, which may need wider ranges |
| 📦 Static training data | 8,000 mashup files generated once and reused; on-the-fly generation would add more variety |

---

## 💡 Key Learnings

> **"Getting the data right matters more than choosing a complex model."**

The AST checkpoint was available from Experiment 6. It did not work until Experiment 10 — when the **training distribution finally matched the test distribution**. Once that alignment was achieved, the model's pretrained AudioSet knowledge could do what it was designed to do.

Architecture still matters — AST beat the CNN by nearly **40 F1 points**. But the reason is not just 86M parameters. Self-attention is the *right inductive bias* for genre recognition: genre is a holistic property heard in the overall shape of a piece of music, not in any single local moment. CNNs that can only see small patches will always struggle with this.

### 🚀 Future Directions

- 🎙️ Add a **denoising preprocessing step** before the feature extractor for high-noise cases
- 🤖 Experiment with newer large-scale audio models (e.g. BEATS, audio-MAE, EnCodec)
- 🎸 Build a **stem-aware architecture** — separate encoders per instrument stem before fusion, since `others.wav` dominated genre information on its own

---

## 🗂️ Project Structure

```
23f2004336-dl-genai-project-t12026/
│
├── notebooks/
│   ├── 01-eda-milestone.ipynb       # Milestone 1: dataset exploration and baseline
│   ├── messy-mashup-final.ipynb     # Final notebook: AST, CNN and ResNet18 training + inference
│   └── ast-experiment-log.ipynb     # Raw AST experiment log (earlier attempts, W&B training output)
├── src/
│   └── inference.py                 # 36-crop AST inference for one file or the full test set
├── reports/
│   └── 23f2004336_DG_T12026.pdf     # Full written project report (T1 2026)
├── requirements.txt
└── README.md
```

Model checkpoints are not stored in the repo (the AST checkpoint is ~345 MB). The trained model runs in the
[live demo on Hugging Face Spaces](https://huggingface.co/spaces/Shrishti03/Messy_Mashup_Music_Genre_Classifier).

---

## 🚀 Getting Started

### Try it without installing anything

Upload a `.wav` clip to the [Hugging Face Space](https://huggingface.co/spaces/Shrishti03/Messy_Mashup_Music_Genre_Classifier).

### Install

```bash
git clone https://github.com/23f2004336/23f2004336-dl-genai-project-t12026.git
cd 23f2004336-dl-genai-project-t12026
pip install -r requirements.txt
```

### Run inference

```bash
# one file
python -m src.inference --checkpoint ast_model_2.pth --audio my_clip.wav

# full competition test set -> submission.csv
python -m src.inference --checkpoint ast_model_2.pth \
    --test-csv messy_mashup/test.csv --data-root messy_mashup --out submission.csv
```

Or from Python:

```python
from src.inference import load_model, predict_file

model, extractor, device = load_model("ast_model_2.pth")
print(predict_file("my_clip.wav", model, extractor, device))
```

### Re-train

1. Download the competition dataset from the Kaggle competition page and place it under `messy_mashup/`
   (with ESC-50 under `messy_mashup/ESC-50-master/`).
2. Open `notebooks/messy-mashup-final.ipynb` on Kaggle (GPU). The AST training cells are commented out in the saved
   copy (they were run once, then disabled so the notebook only re-runs inference). Uncomment the AST section to
   generate the 8,000 synthetic mashups, fine-tune AST with W&B logging, and write a submission CSV.

---

## 📚 References

- 📄 Gong, Y., Chung, Y.-A., and Glass, J. (2021). [AST: Audio Spectrogram Transformer](https://arxiv.org/abs/2104.01778). *Interspeech 2021.*
- 📄 Piczak, K. J. (2015). [ESC: Dataset for Environmental Sound Classification](https://dl.acm.org/doi/10.1145/2733373.2806390). *ACM Multimedia 2015.*
- 📄 He, K., Zhang, X., Ren, S., and Sun, J. (2016). [Deep Residual Learning for Image Recognition](https://arxiv.org/abs/1512.03385). *CVPR 2016.*
- 📄 McFee, B. et al. (2015). [librosa: Audio and Music Signal Analysis in Python](https://conference.scipy.org/proceedings/scipy2015/pdfs/brian_mcfee.pdf). *SciPy 2015.*
- 📄 Park, D. S. et al. (2019). [SpecAugment: A Simple Data Augmentation Method for ASR](https://arxiv.org/abs/1904.08779). *Interspeech 2019.*
- 📄 Wolf, T. et al. (2020). [HuggingFace Transformers](https://arxiv.org/abs/1910.03771). *EMNLP 2020.*

---

## 👤 Author

<div align="center">

**Shrishti Gupta**  
*Data Science @ IIT Madras*

[![IIT Madras](https://img.shields.io/badge/IIT_Madras-DS_Programme-003366?style=flat-square)](https://study.iitm.ac.in)
[![Student ID](https://img.shields.io/badge/ID-23f2004336-orange?style=flat-square)](mailto:23f2004336@ds.study.iitm.ac.in)
[![Email](https://img.shields.io/badge/Email-Contact-red?style=flat-square&logo=gmail)](mailto:23f2004336@ds.study.iitm.ac.in)

---

*Deep Learning & Generative AI · T1 2026 · IIT Madras*

</div>
