<div align="center">

# 🌿 MediLeafGraph

### Patch-Token Graph Reasoning and Residual Correction for Multi-Condition Medicinal Plant Leaf Classification

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
[![Dataset](https://img.shields.io/badge/Dataset-Mendeley%20Data-B31B1B)](https://doi.org/10.17632/23tnz64w5m.1)
![Manuscript](https://img.shields.io/badge/Manuscript-under%20review%20(MDPI%20Plants)-2E7D32)
![Conference](https://img.shields.io/badge/Presented%20at-ICIDA%202026-1565C0)
![License](https://img.shields.io/badge/Code-MIT-lightgrey)

**[📄 Manuscript](paper/MediLeafGraph_manuscript.pdf)** · **[🗂 Dataset](https://data.mendeley.com/datasets/23tnz64w5m/1)** · **[✨ Highlights](#-highlights)** · **[📊 Results](#-results)** · **[📚 Cite](#-citation)**

<img src="assets/Methodology_Overview.png" alt="MediLeafGraph framework overview" width="640">

</div>

---

## TL;DR

A backbone that pools its patch tokens into one vector throws away *how the regions of a leaf relate to each other*: a chlorotic patch means one thing beside healthy venation and another beside necrotic tissue.
**MediLeafGraph** turns a pretrained backbone's patch tokens into a graph and uses it to **correct, not replace**, the backbone's own prediction, through a gate that starts at exactly zero.

Because the gate starts at zero, the model is **numerically identical to its backbone at initialisation** (verified to `0.00e+00`). Every gain you see is measured from the model's own starting point, not against a separately tuned baseline.

---

## 💡 The idea in one equation

$$
z \;=\; \log p_b \;+\; \tanh(\alpha)\cdot c(H), \qquad \alpha\big|_{t=0}=0
$$

- `p_b`: the backbone's predictive distribution
- `H`: its 16×16 lattice of 768-d patch tokens, treated as graph nodes (spatial lattice edges **+** feature-space kNN edges)
- `c(H)`: a 22-dimensional correction from graph attention + gated attention pooling
- `α`: one learnable scalar. Its learned magnitude tells you **how much relational correction the backbone needed**

<div align="center">
<img src="assets/D3_graph_heads.png" alt="Patch-token graph and the graph reasoning heads" width="900">
<br><sub><b>(a)</b> hybrid patch-token graph · <b>(b)</b> multi-scale fusion head (GAT-MS) · <b>(c)</b> residual logit correction head (RLC-GAT)</sub>
</div>

### Three heads, three matched controls

| Head | What it does | Judged on | Matched control |
|---|---|---|---|
| **GAT-MS** | Multi-scale graph attention fused with the backbone feature | Accuracy | Single-scale GAT (differs only in the multi-scale branch) |
| **RLC-GAT** | Zero-initialised residual logit correction | Parameter efficiency | Identity operator (same readout, no message passing) |
| **RX-HGT** | Heterogeneous graph over two backbones' tokens, correcting a prediction ensemble | Mechanism | Member-matched ensemble + feature-fusion arm on the same graph |

---

## ✨ Highlights

- 🎯 **Attributable gains.** The zero-initialised gate makes "did the graph help?" a clean question rather than an optimisation accident.
- 🧊 **Biggest wins where the representation is weakest:** up to **+0.1798 macro-F1** on a frozen SigLIP-B/16 (+0.1672 with the single pre-specified RLC-GAT head).
- 🪶 **Tiny head, big recovery.** A **0.63 M-parameter** residual head recovers **82.6 %** of the adaptation gap on a frozen DINOv2-B/14, with **136× fewer trainable parameters** than full fine-tuning and about **one tenth of the head parameters** of the nearest published patch-token-graph method.
- 🤝 **Beats a member-matched ensemble** by **+0.0270 macro-F1 on all ten folds** (adjusted *p* = 0.0014), while feature fusion on the same graph and members falls **−0.0270** below that same baseline.
- 📉 **Better calibrated, not just more accurate:** graph heads lowered expected calibration error in **34 of 36** configuration-head combinations.
- 🔍 **A readable gate.** |α| shrinks as the backbone gets stronger (*r* = −0.955), and across twelve backbones the graph benefit follows a simple capability relation (*r* = −0.978).
- 👀 **Explanations that are measured, not eyeballed.** Grad-CAM puts 2.73× more attribution mass on leaf tissue than chance would predict.

---

## 📊 Results

Group-disjoint **ten-fold stratified cross-validation** on 1,981 original images · metrics pooled over all held-out predictions · single seed.

### Published graph formulations vs. ours (same fine-tuned DINOv2-B/14, same folds, same protocol)

| Method | Macro-F1 | Accuracy | Head params |
|---|:---:|:---:|:---:|
| *DINOv2-B/14 backbone alone* | *0.9275* | *0.9243* | — |
| ViG | 0.9287 | 0.9273 | 5.66 M |
| GraphSAGE | 0.9304 | 0.9273 | 1.60 M |
| GAT | 0.9330 | 0.9298 | 1.63 M |
| SAG-ViT | 0.9330 | 0.9334 | 6.53 M |
| GCN | 0.9362 | 0.9329 | 1.60 M |
| **RLC-GAT** (ours) | **0.9372** | **0.9349** | **0.63 M** |
| **GAT-MS** (ours) | **0.9379** | **0.9349** | 2.06 M |
| **RX-HGT** (ours, two backbones) | **0.9395** | **0.9384** | 16.71 M |

> All five published methods were **re-implemented as heads over the same cached patch tokens** and trained under one protocol, so every number in this table is a measurement here, not a quote from a source paper. None had previously been evaluated on plant imagery.

### The less the backbone knows, the more the graph helps

| Frozen backbone | Backbone | + RLC-GAT | Δ macro-F1 |
|---|:---:|:---:|:---:|
| SigLIP-B/16 | 0.6807 | 0.8479 | **+0.1672** |
| EVA-02-B/14 | 0.8516 | 0.8955 | **+0.0439** |
| DINOv2-B/14 | 0.8776 | 0.9188 | **+0.0412** |

<div align="center">
<img src="assets/F12_capability.png" alt="Capability relation" width="520">
<br><sub>Graph-induced change vs. backbone validation macro-F1 across all twelve configurations: Δ = −0.584 (F₁ᵛᵃˡ − 0.939), <i>r</i> = −0.978, <i>p</i> = 3.9×10⁻⁸, <i>n</i> = 12.</sub>
</div>

### Backbone benchmark (twelve configurations, one protocol)

| # | Configuration | Regime | Macro-F1 | ECE ↓ |
|:-:|---|:-:|:-:|:-:|
| 1 | EVA-02-B/14 | FT | 0.9301 | 0.0814 |
| 2 | DINOv2-B/14 | FT | 0.9275 | 0.0593 |
| 3 | Swin-B | FT | 0.9209 | 0.0347 |
| 4 | ConvNeXt-S | FT | 0.9204 | 0.0387 |
| … | … | … | … | … |
| 9 | DINOv2-B/14 | frozen | 0.8776 | 0.1103 |
| 12 | SigLIP-B/16 | frozen | 0.6807 | 0.4521 |

*FT = fine-tuned. The bootstrap half-width at this level is about ±0.011, so the ordering inside the leading group should not be read as a strict ranking. Full table in the paper.*

<details>
<summary><b>🔬 More figures: cross-backbone correction, explainability, confusion matrices</b></summary>
<br>

<div align="center">

**Cross-backbone heterogeneous residual correction (RX-HGT)**

<img src="assets/D4_cross_backbone.png" alt="RX-HGT architecture" width="460">

**Residual correction vs. feature fusion, fold by fold**

<img src="assets/F13_rx_contrast.png" alt="Residual vs feature fusion" width="700">

**Grad-CAM attributions: leaf-focused, not background-driven**

<img src="assets/X1_attribution_grid.png" alt="Grad-CAM attribution grid" width="420">

**Pooled confusion matrices: species is effectively solved, residual error is condition discrimination within a species**

<img src="assets/F8_confusion_four_raw.png" alt="Confusion matrices" width="760">

**Per-class F1: the same three classes stay hardest for every architecture**

<img src="assets/F10_per_class_f1_with_heads.png" alt="Per-class F1 heatmap" width="760">

</div>
</details>

---

## 🍃 Dataset

Experiments use the public **Multi-Class Medicinal Plant Leaf Dataset with Multiple Leaf Conditions** (Mendeley Data, DOI [`10.17632/23tnz64w5m.1`](https://doi.org/10.17632/23tnz64w5m.1)): **1,981 original images of unique leaves**, **7 medicinal species**, **22 species-condition classes**, collected between 11 Sep 2025 and 27 Feb 2026 in Rajbari, Ashulia, Mirpur and Hajigonj (Bangladesh) with an iPhone 16 Pro Max, OnePlus Nord CE 4 Lite and OnePlus 7T.

<div align="center">
<img src="assets/Dataset_Overview.png" alt="Dataset overview" width="420">
</div>

<details>
<summary><b>Per-species composition</b></summary>

| Species | Condition classes | # | Images |
|---|---|:-:|:-:|
| *Aloe vera* | Disease, Dried, Mature Healthy, Young Healthy | 4 | 246 |
| *Azadirachta indica* (Neem) | Chlorotic, Disease, Healthy | 3 | 396 |
| *Centella asiatica* | Healthy, Insects, Mild Disease | 3 | 339 |
| *Hibiscus rosa-sinensis* | Chlorotic, Disease, Healthy | 3 | 211 |
| *Kalanchoe pinnata* | Chlorotic, Disease, Healthy | 3 | 184 |
| *Mikania micrantha* | Disease, Distorted, Healthy | 3 | 319 |
| *Piper betle* | Chlorotic, Disease, Healthy | 3 | 286 |
| **Total** | | **22** | **1,981** |

Class sizes range from 52 to 190 images (imbalance ratio 3.65 : 1).
</details>

> ⚠️ **Use the originals only.** The source distribution also contains augmented copies. We exclude them, because splitting *after* augmentation puts near-duplicate images on both sides of a partition and inflates results. Folds are grouped by physical leaf, and augmentation is applied online to the training partition only.

---

## 🗂 Repository layout

```
MediLeafGraph/
├── README.md
├── LICENSE
├── CITATION.cff
├── requirements.txt
├── assets/            # figures used in this README
├── notebooks/         # experiment notebooks (see notebooks/README.md)
└── paper/
    ├── MediLeafGraph_manuscript.pdf
    └── latex/         # full LaTeX source (MDPI template) + figures + bibliography
```

## 🚀 Getting started

**Environment** (as reported in the paper): Python 3.12, PyTorch 2.10 / CUDA 12.8, one NVIDIA Tesla T4 (16 GB) on Kaggle, mixed precision throughout. Backbones come from `timm`; augmentation uses `albumentations`; metrics use `scikit-learn`. The graph operators are implemented directly in PyTorch so that neighbourhood construction and relation-specific projections stay explicit and auditable.

```bash
git clone https://github.com/YOUR-USERNAME/MediLeafGraph.git
cd MediLeafGraph
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

**Data:** download the dataset from [Mendeley Data](https://data.mendeley.com/datasets/23tnz64w5m/1) and keep the 1,981 original images (see the warning above).

**Experiments:** the notebooks in [`notebooks/`](notebooks/) follow the order of the paper's methods: preprocessing and label correction, the twelve-backbone benchmark, the patch-token graph heads, cross-backbone correction, then ablations and explainability.

**Protocol in brief:** 224×224 inputs · AdamW · class-weighted cross-entropy with label smoothing · EMA · ten group-disjoint stratified folds shared by every experiment · pooled macro-F1 with 95 % bootstrap CIs · paired tests within fold · fixed seed (42).

---

## 🧭 Reading the results honestly

We would rather you trust these numbers than be dazzled by them, so the scope is stated up front (details in Section 5.4 of the paper):

- **Single seed, fixed hyperparameters, one dataset.** Fixing these is what makes every comparison paired and controlled, but replication across seeds and on a second benchmark is future work.
- **On already fine-tuned backbones the gains are small**, below the roughly 0.008 minimum detectable difference of a ten-fold paired design. The large, resolvable gains sit on unadapted (frozen) representations, and the capability relation describes exactly that.
- **Message passing is not the whole story.** An identity control (same gated readout, no message passing) recovers much of the improvement by itself; message passing adds measurably only on the least adapted representation.
- **RX-HGT's residual arm also carries a non-relational pooled pathway**, so its advantage over feature fusion is attributed to the complete residual design, not to the integration mechanism alone.
- **Single-backbone graph construction uses an implementation-specific boundary-padding convention** that is documented in the paper and slated for correction.

---

## 📚 Citation

If you use this work, please cite the manuscript and the dataset.

```bibtex
@unpublished{muttaqin2026medileafgraph,
  title  = {MediLeafGraph: Patch-Token Graph Reasoning and Residual Correction
            for Multi-Condition Medicinal Plant Leaf Classification},
  author = {Muttaqin, Adiba and Mahmud, Arafat and Mahpara, Afia and
            Kamal, K. M. Shafin and Reza, Ahmed Wasif},
  year   = {2026},
  note   = {Manuscript submitted to \emph{Plants} (MDPI); presented at ICIDA 2026}
}

@misc{hossan2026medicinalleaf,
  title     = {A Multi-Class Medicinal Plant Leaf Dataset with Multiple Leaf
               Conditions for Plant Health Detection and Classification},
  author    = {Hossan, M. F. and Sagor, S. and Rahman, M. A. and Billah, M. M.},
  year      = {2026},
  publisher = {Mendeley Data},
  doi       = {10.17632/23tnz64w5m.1}
}
```

GitHub's **"Cite this repository"** button is powered by [`CITATION.cff`](CITATION.cff).

## 👩‍💻 Authors

**Adiba Muttaqin**, **Arafat Mahmud**, **Afia Mahpara**, **K. M. Shafin Kamal**, **Ahmed Wasif Reza**
Department of Computer Science and Engineering, East West University, Dhaka 1212, Bangladesh

## 🙏 Acknowledgements

We thank **Dr. Ahmed Wasif Reza** (Professor) and **K. M. Shafin Kamal** (Lecturer), Department of Computer Science and Engineering, East West University, for their guidance during this project.

## 📄 License

Code in this repository is released under the [MIT License](LICENSE). The manuscript in `paper/` is provided for reference; please cite it rather than redistribute it. The dataset is distributed by its authors on Mendeley Data under its own terms.

<div align="center">
<sub>Built with 🌱 at East West University, Dhaka</sub>
</div>
