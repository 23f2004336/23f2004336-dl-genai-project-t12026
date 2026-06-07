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

---

### 🌟 An end-to-end deep learning solution using the Audio Spectrogram Transformer (AST) with synthetic mashup augmentation and ESC-50 noise injection to classify music genres from noisy, mixed audio — achieving a **Macro F1 of 0.920** on the test leaderboard.

🚀 [Quick Start](#-getting-started) • 🏆 [Results](#-results--performance) • 🧠 [Models](#-model-architectures) • 🔬 [Experiments](#-experiment-history) • 📖 [Documentation](#-training-setup)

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
│  • Random volume weights per stem: Uniform(0.5, 1.5)   │
│  • ESC-50 noise injection: Uniform(0.05, 0.20)          │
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
               Average Logits → argmax → 🎵 Genre Label
```

---

## ✨ Key Features

- 🎛️ **Synthetic Mashup Augmentation** — 8,000 pre-generated noisy mashup files built from real stems to bridge the train-test distribution gap
- 🔊 **ESC-50 Noise Injection** — Environmental noise added at randomized intensities during training to simulate test conditions
- 🤖 **Audio Spectrogram Transformer** — Pretrained on AudioSet; self-attention enables global temporal reasoning across the full spectrogram
- 📸 **Multi-Crop TTA** — 36-crop sliding window inference (3 time shifts × 12 crops) for stable, noise-robust predictions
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
- **Split:** 80/20 stratified by genre
  - 🟢 **800 training songs** → used to generate 8,000 synthetic mashups
  - 🔵 **200 validation songs** → held out in original stem form (never seen during training)

### 🎛️ Mashup Construction (per training sample)

```python
# 1. Load all 4 stems at 16,000 Hz for 10 seconds each
stems = [load(s, sr=16000, duration=10) for s in [drums, bass, vocals, others]]

# 2. Pad/trim each stem to exactly 160,000 samples
stems = [pad_or_trim(s, 160000) for s in stems]

# 3. Apply random volume weights
weights = np.random.uniform(0.5, 1.5, size=4)
mix = sum(w * s for w, s in zip(weights, stems))

# 4. Add ESC-50 noise at random loudness
noise = load_random_esc50_clip()
mix += np.random.uniform(0.05, 0.20) * noise

# 5. Normalize
mix = mix / (np.max(np.abs(mix)) + 1e-9)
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
| AST | ~0.60 | ~0.18 | **0.920** | Epoch 3 |
| CNN | ~2.30 | ~1.05 | 0.551 | Epoch 8 |
| ResNet18 | ~2.30 | ~1.40 | 0.812 | Epoch 3 |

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

### Step 3 — ➕ Average and Decide

```python
logits_avg = logits_sum / n_crops          # simple arithmetic mean
pred = torch.argmax(logits_avg, dim=1).item()  # genre with highest avg logit
```

Averaging over 36 crops smooths out noise on individual segments and ensures every part of the audio contributes to the final prediction.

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
| 🎵 Tempo stretching not simulated | Test mashups include time-stretched stems; this gap was not closed in training augmentation |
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
├── 📓 final-notebook.ipynb          # Main training & inference notebook
├── 📄 project_report.pdf            # Full written report (T1 2026)
├── 📁 submissions/
│   └── submission.csv               # Final leaderboard submission
├── 📁 outputs/
│   ├── best_ast_model.pt            # Best AST checkpoint (val F1)
│   ├── best_cnn_model.pt            # Best CNN checkpoint
│   └── best_resnet_model.pt         # Best ResNet18 checkpoint
└── README.md                        # This file
```

---

## 🚀 Getting Started

### Prerequisites

```bash
pip install torch torchaudio transformers librosa datasets wandb
pip install numpy pandas scikit-learn tqdm
```

### Clone the Repository

```bash
git clone https://github.com/23f2004336/23f2004336-dl-genai-project-t12026.git
cd 23f2004336-dl-genai-project-t12026
```

### Dataset Setup

1. Download the competition dataset from the Kaggle competition page
2. Place it in the project root under `messy_mashup/`
3. Ensure the ESC-50 dataset is present under `messy_mashup/ESC-50-master/`

### Run Training

Open `final-notebook.ipynb` in Jupyter or Kaggle and run all cells sequentially. The notebook handles:

- Synthetic mashup generation (8,000 files)
- AST / CNN / ResNet18 training
- Validation monitoring via W&B
- Multi-crop inference and CSV submission generation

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
