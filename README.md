# SmartRoad Bangladesh

**Road Condition Classification & Community Reporting System** built around the **BDRoad-Sense** dataset (5 road condition classes: `Major Damage`, `Manhole`, `Minor Damage`, `Normal Road`, `Speed Breaker`).

Because your laptop does **not** have a GPU, heavy dataset extraction and training run on a free **Google Colab T4 GPU**, while evaluation and the **Streamlit + Folium** web prototype run smoothly on your laptop CPU.

---

## Project Structure

```text
SmartRoad-Bangladesh/
├── SmartRoad_Training_Colab.ipynb   # Self-contained Colab T4 GPU training & evaluation notebook
├── models.py                        # Shared RoadANN & RoadAttentionCNN (ResNet18+SE) architectures
├── evaluate.py                      # Standalone CLI evaluation script (--test_dir)
├── app.py                           # Local Streamlit + Folium web app (CPU inference + 20 m GPS clustering)
├── requirements.txt                 # Local Python dependencies
├── README.md
├── models/                          # Put downloaded ann_model.pth & cnn_model.pth here
├── outputs/                         # Evaluation CSVs, reports, and confusion matrices
├── database/                        # Auto-created reports.csv storage for the web app
└── data/
    └── new_test_images/             # Optional extra Bangladeshi road photos (5 class subfolders)
        ├── Major Damage/
        ├── Manhole/
        ├── Minor Damage/
        ├── Normal Road/
        └── Speed Breaker/
```

---

## Models

| Model | Architecture | Input Size | Saved Weights |
|---|---|---|---|
| **Baseline ANN (`RoadANN`)** | MLP (`12288 → 512 → 256 → 128 → 5`) with BatchNorm, ReLU, Dropout | `64×64×3` flattened | `models/ann_model.pth` |
| **Attention CNN (`RoadAttentionCNN`)** | Pretrained **ResNet18** + **Squeeze-and-Excitation (SE)** channel attention after stages 2, 3, and 4 | `224×224×3` (ImageNet norm) | `models/cnn_model.pth` |

### Maintenance Priority & Map Pin Colors

| Class | Maintenance Priority | Folium Pin Color |
|---|---|---|
| `Major Damage` | **High** | Red |
| `Manhole` | **High** | Orange |
| `Speed Breaker` | **Medium** | Orange |
| `Minor Damage` | **Medium** | Yellow |
| `Normal Road` | **Low** | Green |

---

## Step 1: Train on Google Colab (Free T4 GPU)

1. In Google Drive, create a folder: `MyDrive/SmartRoad-Bangladesh/`.
2. Upload these files from your laptop into that folder:
   - `c:\Users\USER\Downloads\roadimage\BDRoad-Sense.zip` (~7.5 GB)
   - `c:\Users\USER\Downloads\roadimage\metadata.csv` *(optional, used for EDA summary only)*
   - `SmartRoad-Bangladesh/SmartRoad_Training_Colab.ipynb`
   - *(Optional)* `new_test_images/` with any newly collected road photos sorted into the 5 class subfolders.
3. Open `SmartRoad_Training_Colab.ipynb` in **Google Colab**.
4. Enable GPU: **Runtime → Change runtime type → T4 GPU**.
5. Run all cells top to bottom (**Runtime → Run all**).
   - The notebook mounts Drive, unzips directly to `/content/dataset` (fast Colab SSD), verifies class counts & checks zero MD5 leakage across splits, trains both `RoadANN` and `RoadAttentionCNN`, evaluates both on the untouched `test/` set, and saves all artifacts back to `MyDrive/SmartRoad-Bangladesh/outputs/` (plus triggers direct downloads).

---

## Step 2: Copy Trained Weights Back to Your Laptop

Move the downloaded files into your local project:

- `ann_model.pth` → `SmartRoad-Bangladesh/models/ann_model.pth`
- `cnn_model.pth` → `SmartRoad-Bangladesh/models/cnn_model.pth`
- *(Optional)* `evaluation_summary.csv`, `ann_confusion_matrix.png`, `cnn_confusion_matrix.png`, `model_comparison.png` → `SmartRoad-Bangladesh/outputs/`

---

## Step 3: Set Up Local Environment (CPU)

Open PowerShell inside `c:\Users\USER\Downloads\SmartRoad-Bangladesh`:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> **Tip (smaller CPU-only PyTorch download on Windows):**
> ```powershell
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
> pip install pillow numpy pandas scikit-learn matplotlib seaborn streamlit folium streamlit-folium
> ```

---

## Step 4: Launch the Streamlit + Folium Web Prototype

```powershell
streamlit run app.py
```

Features included:
- Upload any road photo and classify with **ANN**, **Attention CNN**, or **Both side-by-side** on CPU.
- View Predicted Class, Confidence (%), Inference Time (ms), Probability Bar Chart, and Maintenance Priority badge.
- Submit location-based reports (Latitude, Longitude, Location Name, Notes) stored in `database/reports.csv`.
- **Automatic 20 m GPS clustering (Haversine formula):** duplicate reports of the same class within 20 meters increment `report_count` on the existing pin instead of creating a duplicate marker.
- Interactive **Folium / OpenStreetMap** map centered on Bangladesh with color-coded pins, sidebar filters (class, priority, minimum report count), and a **Download Filtered Reports (CSV)** button.

---

## Step 5: Optional Standalone Evaluation

Test both models locally on newly collected road photos placed under `data/new_test_images/<class_name>/` (or an extracted test directory):

```powershell
# Evaluate on newly collected images
python evaluate.py --test_dir data/new_test_images --output_dir outputs/new_test --device cpu

# Or evaluate on the original test split if extracted later
python evaluate.py --test_dir data/BDRoad-Sense/test --output_dir outputs --device cpu
```
