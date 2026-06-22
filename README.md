# Pax7+ Satellite Cell Analysis Pipeline

Computational pipeline for the spatial and quantitative analysis of Pax7+ satellite cells in mouse skeletal muscle during postnatal development (p0–p35), comparing wild-type (WT) and KIKO genotypes in a murine model of LGMD R21 (*POGLUT1* mutation).

Developed as part of a Master's Thesis (TFM) realized in Dr. Luis M. Escudero Lab in collaboration with  Dr. Carmen Paradas Lab, Instituto de Biomedicina de Sevilla.

---

## Overview

The pipeline consists of two main components:

1. **Deep learning segmentation** — Pax7+ nuclei are detected in immunofluorescence images using a ResU-Net model trained on the [BiaPy](https://biapy.readthedocs.io/) platform.
2. **Biological and spatial analysis** — Detected nuclei are quantified by density, and their spatial distribution is characterized via Voronoi tessellation  stratified by muscle zone and postnatal age.

---

## Repository Structure

```
.
├── README.md
├── Script1_histMatching.py           # Histogram matching for image standardization
├── Script2_trainingSet_creation.py   # Patch extraction for BiaPy training dataset
├── Script3_Training_BiaPy.yaml       # BiaPy configuration file (ResU-Net, modelV2)
├──  Script4_Prediction_metrics.py     # Detection evaluation (Precision, Recall, F1)
├── Script5_main.py                   # Main analysis pipeline (segmentation + Voronoi)
├── Script6_stats_plot.py             # Statistical comparisons and strip plots
└── Script7_plot_voronoiDiagram_HeatMap.py  # Voronoi heatmap visualization
```

---

## Pipeline Description

### Script 1 — Histogram Matching (`Script1_histMatching.py`)
Standardizes the intensity distribution of all raw `.tif` images against a single reference image (KIKO 1, p20) using `skimage.exposure.match_histograms`. Handles both grayscale and multichannel images. Output images are saved to `data/rawImages/tifsHistMatched/`.

### Script 2 — Training Set Creation (`Script2_trainingSet_creation.py`)
Generates a paired image–mask dataset for BiaPy by extracting non-overlapping random crops (1020×1020 px) from annotated images. Crops with empty masks are discarded. Outputs 250 training pairs and 50 test pairs to `data/trainingDataset/`.

### Script 3 — BiaPy Configuration (`Script3_Training_BiaPy.yaml`)
YAML configuration for training the semantic segmentation model (modelV2) in BiaPy:
- **Architecture:** ResU-Net
- **Input:** 512×512×3 patches, extracted on-the-fly
- **Loss:** Cross-entropy with class rebalancing
- **Optimizer:** AdamW (lr=0.001, weight decay=0.02)
- **Augmentation:** elastic deformation, random rotation, salt-and-pepper noise, contrast jitter
- **Training:** 500 epochs, early stopping (patience=75), ReduceLROnPlateau scheduler

### Script 4 — Detection Metrics (`Script4_Prediction_metrics.py`)
Evaluates model predictions against ground truth annotations using centroid-based matching (distance threshold: 10 px). Computes per-image Precision, Recall, and F1-score, and exports results to Excel. Designed to compare modelV1 and modelV2.

### Script 5 — Main Analysis Pipeline (`Script5_main.py`)
Core analysis script. For each image:
1. Loads BiaPy predictions and binarizes them.
2. Filters nuclei by size (min. 10 µm²) and excludes bone and background zones.
3. Constructs per-zone **Voronoi diagrams** using `scipy.ndimage.distance_transform_edt`, computing each nucleus's territorial area within its muscle zone.
4. Extracts per-zone metrics: nuclei density (nuclei/µm²), Voronoi territory area, raw Shannon entropy (H), and normalized Pielou's evenness (J').
5. Saves results to Excel with per-image raw data and grouped summary statistics.

Parallelized with `ProcessPoolExecutor`. Supports caching of previously processed Voronoi maps.

**Biological constants:**
| Parameter | Value |
|---|---|
| µm/pixel | 0.5055443 |
| Min. nucleus area | 10 µm² |
| Max. nucleus area | 70 µm² |
| Bone zone ID | 6 |
| Max. muscle zones | 15 |

### Script 6 — Statistical Plots (`Script6_stats_plot.py`)
Generates strip plots with mean ± SD overlays for all density metrics, stratified by postnatal age and genotype. Applies Student's t-test per age group and annotates statistically significant differences (* p<0.05, ** p<0.01, *** p<0.001). Individual animals are labeled on the plot. Output saved as PNG to `results/modelV2/plots_stats/`.

**Visualization palette (colorblind-friendly):**
- WT: `#0072B2`
- KIKO: `#D55E00`

### Script 7 — Voronoi Heatmaps (`Script7_plot_voronoiDiagram_HeatMap.py`)
Generates spatially-resolved heatmaps of Voronoi territory size, normalized to the age-matched WT mean:

$$\text{color} = \log_{10}\left(\frac{\text{Area}_{\text{cell}}}{\overline{\text{Area}}_{\text{WT}}}\right)$$

Blue indicates smaller-than-average territories (denser packing); red indicates larger territories (sparser packing). Produces both individual heatmaps per animal and side-by-side WT vs. KIKO composite montages per age. Supports a fast mode (`ONLY_COMPOSITES=True`) that assembles montages from pre-existing PNGs without reprocessing TIFs.

---

## Requirements

```
Python >= 3.9
numpy
pandas
scipy
scikit-image
opencv-python (cv2)
matplotlib
seaborn
tifffile
openpyxl
```

Install all dependencies with:

```bash
pip install numpy pandas scipy scikit-image opencv-python matplotlib seaborn tifffile openpyxl
```

BiaPy (for Scripts 2–3) requires a separate installation. See the [BiaPy documentation](https://biapy.readthedocs.io/en/latest/get_started/installation.html).

---

## Usage

Run the scripts in order. Scripts 1–4 are preprocessing and evaluation steps; Script 5 is the main analysis and must be run before Scripts 6–7.

```bash
python Script1_histMatching.py
python Script2_trainingSet_creation.py
# Train model in BiaPy using Script3_Training_BiaPy.yaml
python Script4_Prediction_metrics.py
python Script5_main.py
python Script6_stats_plot.py
python Script7_plot_voronoiDiagram_HeatMap.py
```

Update the path variables at the top of each script to match your local directory structure before running.

---

## Citation

If you use this pipeline, please cite:

- **SciPy** (Voronoi distance transform): Virtanen et al. (2020). SciPy 1.0: Fundamental algorithms for scientific computing in Python. *Nature Methods*, 17, 261–272. https://doi.org/10.1038/s41592-019-0686-2
- **BiaPy** (segmentation framework): see [BiaPy documentation](https://biapy.readthedocs.io/) for the appropriate reference.
- **scikit-image**: van der Walt et al. (2014). scikit-image: Image processing in Python. *PeerJ*, 2, e453. https://doi.org/10.7717/peerj.453

---

## License

This repository is part of an academic Master's Thesis. Please contact the author before reuse.
