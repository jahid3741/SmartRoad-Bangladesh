# SmartRoad Bangladesh: Technical Project Report

**Mother Paper:** *Attention-Based Multi-Scale Convolutional Neural Network (A+MCNN) for Multi-Class Classification in Road Image*

---

## 1. Mother Paper vs. What We Upgraded

| Component | Mother Paper (A+MCNN) | Our Upgraded System (SmartRoad Bangladesh) |
|---|---|---|
| **Dataset & Domain** | Top-down pavement image tiles (UCF-PAVE 2017) | Full-scene Bangladeshi smartphone road photos (**BDRoad-Sense**, 5 classes, 23 locations) |
| **Input & Multi-Scale** | Extracts 3 separate ROI scales per sample and runs 3 parallel CNN branches | Single-pass `224×224×3` input with hierarchical multi-scale feature extraction inside **ResNet18** |
| **Attention Mechanism** | Mid-fusion attention weighting across the 3 parallel scale branches | Lightweight **Squeeze-and-Excitation (SE) Channel Attention** (`SEBlock`, reduction=16) after stages 2, 3, and 4 |
| **Class Imbalance** | Standard tile classification | Augmented training split + inverse-frequency `CrossEntropyLoss` class weights |
| **Data Integrity** | Standard split usage | Dynamic folder loading (ignoring broken hardcoded paths) + **MD5 content-hash zero-leakage verification** |
| **Deployment** | Offline research classifier | Local CPU **Streamlit + Folium** web app with **Maintenance Priority** (`High`/`Medium`/`Low`), **20 m Haversine GPS clustering**, and **CSV export** |

---

## 2. What We Actually Did in the Process

1. **Dataset Inspection & Compression (Laptop, Zero Disk Extraction):**
   - Inspected `BDRoad-Sense.zip` (`7.50 GB`, `13,550` `.jpg` images at `1024×1024` across `train/` 4,443, `augmented_train/` 7,200, `val/` 950, `test/` 957) and `metadata.csv` (`6,350` original records across 23 Bangladeshi locations and 4 smartphone models).
   - Identified a `3.72×` class imbalance (`Major Damage` 2,062 vs. `Manhole` 555 in original records) and broken hardcoded Windows paths (`I:\Road Damage Detection\...`) in `metadata.csv`.
   - Streamed all `13,550` images directly in memory and resized them to `256×256` JPEG (`quality=82`), reducing the archive **32×** from `7.50 GB` to `233.58 MB` (`BDRoad-Sense-compressed.zip`) in `228.1s` with `0` errors.
2. **GPU Training & Verification (Google Colab T4 GPU):**
   - Mounted Google Drive, unzipped `233.58 MB` to `/content/dataset`, and ran an **MD5 content-hash check** confirming **0 duplicate images** leaked between `train`, `val`, and `test`.
   - Applied data augmentation (`RandomHorizontalFlip`, `RandomRotation`, `ColorJitter`, and `RandomResizedCrop` for CNN) and balanced class weights in `CrossEntropyLoss`.
   - Trained both `RoadANN` and `RoadAttentionCNN` using PyTorch Automatic Mixed Precision (`AMP`) and saved the best checkpoints (`ann_model.pth`, `cnn_model.pth`) based on Validation Macro F1.
3. **Evaluation & Local CPU Deployment (Laptop):**
   - Evaluated both models on the exact same untouched `957`-image `test/` set.
   - Deployed `app.py` and `models.py` locally on CPU (`http://localhost:8501`) with side-by-side ANN vs. CNN prediction, Maintenance Priority badges, **20 m Haversine GPS clustering** saved to `database/reports.csv`, and an interactive **Folium / OpenStreetMap** dashboard.

---

## 3. Exact Model Architectures: Layers, Features, Kernels, Filters, Activations & Iterations

### 3.1 Baseline Model: `RoadANN` (Multi-Layer Perceptron)

| Layer | Type / Operation | Input -> Output Features | Activation & Regularization |
|---|---|---|---|
| **Input Layer** | Resize `64×64×3` RGB + `Flatten` | `3 × 64 × 64` → **12,288 input features** | Normalized (`mean=0.5, std=0.5`) |
| **Hidden Layer 1** | `Linear(12288, 512)` | `12,288` → **512 features** | `BatchNorm1d(512)` → **ReLU** → `Dropout(0.4)` |
| **Hidden Layer 2** | `Linear(512, 256)` | `512` → **256 features** | `BatchNorm1d(256)` → **ReLU** → `Dropout(0.3)` |
| **Hidden Layer 3** | `Linear(256, 128)` | `256` → **128 features** | `BatchNorm1d(128)` → **ReLU** → `Dropout(0.2)` |
| **Output Layer** | `Linear(128, 5)` | `128` → **5 class logits** | `CrossEntropyLoss` (train) / **Softmax** (inference) |

- **Hidden Layers Count:** **3 hidden layers** (`512`, `256`, `128` neurons).
- **Activation Layers:** **3 ReLU activations** (one per hidden layer) + **Softmax** at output.
- **Total Parameters:** **6,458,629** (`24.65 MB`).
- **Iterations & Training Hyperparameters:**
  - `batch_size = 64` → **`~182` batch iterations per epoch** (on combined `train/` + `augmented_train/` up to `11,643` images).
  - `max_epochs = 25` → **up to `~4,550` total iterations**, controlled by **Early Stopping (`patience = 6`)**.
  - Optimizer: `AdamW` (`lr = 1e-3`, `weight_decay = 1e-4`), Scheduler: `ReduceLROnPlateau` (`factor = 0.5`, `patience = 2`).

### 3.2 Upgraded Model: `RoadAttentionCNN` (ResNet18 + SE Channel Attention)

| Stage / Layer | Kernel Size & Filters | Spatial & Channel Feature Mapping | Activation & Attention |
|---|---|---|---|
| **Input Layer** | `224×224×3` RGB (ImageNet normalized) | `(3, 224, 224)` (`150,528` pixel values) | `mean=(0.485,0.456,0.406)` |
| **Stem (`conv1 + maxpool`)** | **`7×7` conv** (`64` filters, `stride=2, pad=3`) + **`3×3` MaxPool** (`stride=2`) | `(3, 224, 224)` → **`(64, 56, 56)`** | `BatchNorm2d` + **ReLU** |
| **Hidden Stage 1 (`layer1`)** | 2 Residual Blocks: `4×` **`3×3` conv** (`64` filters) | `(64, 56, 56)` → **`(64, 56, 56)`** | `BatchNorm2d` + **ReLU** + Skip |
| **Hidden Stage 2 (`layer2 + se2`)** | `4×` **`3×3` conv** (`128` filters) + **`1×1` downsample** | `(64, 56, 56)` → **`(128, 28, 28)`** | **ReLU** + `SEBlock(128 → 8 → 128)` (**ReLU** + **Sigmoid**) |
| **Hidden Stage 3 (`layer3 + se3`)** | `4×` **`3×3` conv** (`256` filters) + **`1×1` downsample** | `(128, 28, 28)` → **`(256, 14, 14)`** | **ReLU** + `SEBlock(256 → 16 → 256)` (**ReLU** + **Sigmoid**) |
| **Hidden Stage 4 (`layer4 + se4`)** | `4×` **`3×3` conv** (`512` filters) + **`1×1` downsample** | `(256, 14, 14)` → **`(512, 7, 7)`** | **ReLU** + `SEBlock(512 → 32 → 512)` (**ReLU** + **Sigmoid**) |
| **Pooling & Output Layer** | `AdaptiveAvgPool2d(1)` → `Dropout(0.3)` → `Linear(512, 5)` | `(512, 7, 7)` → **512 deep features** → **5 logits** | **Softmax** (at inference) |

- **Hidden Convolutional Layers Count:** **20 `Conv2d` layers** (`17` in the main residual path + `3` `1×1` downsampling projection convs) organized into **1 stem + 4 residual stages + 3 SE Attention blocks**.
- **Kernels Used:** **`7×7`** (stem), **`3×3`** (residual blocks & max pool), and **`1×1`** (downsampling shortcuts).
- **Filter Progression:** **`64 → 64 → 128 → 256 → 512` filters**.
- **Activation Layers:**
  - **ReLU:** Used after every `BatchNorm2d` layer in the backbone and inside the bottleneck of every `SEBlock` (`FC -> ReLU -> FC`) to preserve non-linear edge/texture activations and prevent vanishing gradients.
  - **Sigmoid:** Used at the output of each `SEBlock` (`0` to `1` channel weights) to scale important feature maps up and suppress background noise.
  - **Softmax:** Used at the `Linear(512, 5)` output layer to produce probabilities for the 5 classes.
- **Total Parameters:** **11,222,085** (`42.89 MB`), of which all 3 `SEBlock` modules add only **43,008 parameters (0.38% overhead)**.
- **Iterations & Training Hyperparameters:**
  - `batch_size = 32` → **`~364` batch iterations per epoch**.
  - `max_epochs = 30` → **up to `~10,920` total iterations**, controlled by **Early Stopping (`patience = 6`)**.
  - Optimizer: `AdamW` (`lr = 1e-4`, `weight_decay = 1e-4`), Scheduler: `ReduceLROnPlateau` (`factor = 0.5`, `patience = 2`), Mixed Precision AMP (`GradScaler` + `autocast`).

---

## 4. Experimental Results (Untouched Test Set: 957 Images)

### 4.1 Head-to-Head Comparison

| Model | Images | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Size (MB) | T4 GPU Time | Laptop CPU Time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **RoadANN (Baseline)** | 957 | 61.23% | 60.93% | 63.49% | 61.71% | 60.64% | 24.65 | 0.046 ms/img | 4.7 ms/img |
| **RoadAttentionCNN (ResNet18+SE)** | 957 | **90.70%** | **92.42%** | **92.21%** | **92.31%** | **90.71%** | 42.89 | 0.898 ms/img | 65.9 ms/img |

![Model Comparison Chart](outputs/model_comparison.png)

### 4.2 Confusion Matrix Analysis

- **`RoadAttentionCNN` Per-Class Correct Counts:**
  - `Major Damage`: **281 / 310** (`90.6%`; `29` misclassified as `Minor Damage`)
  - `Manhole`: **82 / 84** (`97.6%`; `1` as `Major Damage`, `1` as `Normal Road`)
  - `Minor Damage`: **179 / 221** (`81.0%`; `27` as `Major Damage`, `13` as `Normal Road`, `2` as `Speed Breaker`)
  - `Normal Road`: **185 / 200** (`92.5%`; `14` as `Minor Damage`, `1` as `Speed Breaker`)
  - `Speed Breaker`: **141 / 142** (`99.3%`; `1` as `Minor Damage`)
- **`RoadANN` Per-Class Correct Counts:**
  - `Major Damage`: `171 / 310`, `Manhole`: `55 / 84`, `Minor Damage`: `97 / 221`, `Normal Road`: `158 / 200`, `Speed Breaker`: `105 / 142`.

![RoadAttentionCNN Confusion Matrix](outputs/cnn_confusion_matrix.png)
![RoadANN Confusion Matrix](outputs/ann_confusion_matrix.png)

---

## 5. Local CPU Prototype (`app.py`)

1. **Side-by-Side Prediction:** Runs `RoadANN`, `RoadAttentionCNN`, or both on CPU and displays Predicted Class, Confidence %, CPU inference time (ms), and a probability bar chart.
2. **Maintenance Priority & Pin Colors:**
   - **High Priority:** `Major Damage` (Red), `Manhole` (Orange)
   - **Medium Priority:** `Minor Damage` (Yellow), `Speed Breaker` (Orange)
   - **Low Priority:** `Normal Road` (Green)
3. **20 m Haversine GPS Clustering:** Checks great-circle distance in `database/reports.csv` before adding a pin; any same-class report within **20 meters** increments `report_count` on the existing pin instead of creating a duplicate.
4. **Interactive Map & Export:** Renders a **Folium / OpenStreetMap** map centered on Bangladesh with sidebar filters and filtered CSV download.
