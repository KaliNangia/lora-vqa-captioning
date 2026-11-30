# Parameter-Efficient Vision-Language Adaptation for Aerial Farmland Stress Assessment Using LoRA

An industrial-grade parameter-efficient vision-language adaptation system applying **LoRA (Low-Rank Adaptation)** to **Salesforce BLIP** for automated visual question answering (VQA) and multi-spectral captioning of aerial crop stress imagery.

---

## 🎓 Academic Affiliation & Project Team
* **Course**: DA 202 (Machine Learning Project)
* **Academic Level**: B.Tech Second Year (Sophomore)
* **Institution**: Indian Institute of Technology (IIT) Ropar
* **Project Team Members**:
  * **Jasleen Kaur** (`2025DAB1276`)
  * **Kali Nangia** (`2025DAB1278`)
  * **Mekala Akshay Kumar** (`2025DAB1279`)
* **Hugging Face Model Registry**: [`KaliNangia/farmland-blip-lora`](https://huggingface.co/KaliNangia/farmland-blip-lora)
* **GitHub Repository**: [`KaliNangia/lora-vqa-captioning`](https://github.com/KaliNangia/lora-vqa-captioning)

---

## 🎯 The Operational Problem
Traditional satellite and drone scouting workflows rely on static vegetative indices (e.g., NDVI) or pixel-level bounding boxes. While these pipelines highlight abnormal patches, they produce no conversational reasoning:
- They cannot explain **why** an anomaly has developed (e.g., distinguishing mechanical planter skips from anaerobic root rot).
- They cannot prescribe **actionable agronomic remediation** (e.g., subsurface tile drainage vs. variable-rate sidedress nitrogen application).
- Off-the-shelf Vision-Language Models (VLMs) like Salesforce BLIP are pretrained on eye-level web photography (COCO, Visual Genome) and fail catastrophically on top-down nadir aerial imagery, scoring **0.00% BLEU-1** and **2.39% diagnostic alignment** (pure chance).
- Full fine-tuning of 362M+ parameters is computationally prohibitive and triggers **catastrophic forgetting** of language syntax.

---

## 💡 The Solution: LoRA Cross-Attention Adaptation
Using a parameter-efficient domain-adaptation methodology inspired by **GeoChat (CVPR 2024)**:
1. **Low-Rank Adaptation (LoRA)**: We freeze **99.84%** of base Salesforce BLIP weights and inject trainable low-rank decomposition matrices ($W = W_0 + \frac{\alpha}{r}BA$) strictly into the **Cross-Attention Query ($W_q$) and Value ($W_v$) projections** of the multimodal text decoder.
2. **Two-Phase Data Scaling Paradigm**:
   - **Phase 1: Exploratory Search (3,000 Images)**: Evaluated 15 ablation configurations across rank ($r$), scaling factor ($\alpha$), learning rate ($\eta$), dropout, and target layers to find the optimal loss descent. Identified `exp1_r4` ($r=4, \alpha=16, \eta=1\text{e-}4$).
   - **Phase 2: 10x Scale-Up (30,000 Images)**: Scaled training 10-fold onto 30,000 images, running for approximately **6 to 7 hours** on GPU. This scale-up unlocked a massive breakthrough: validation cross-entropy loss dropped to **5.1243**, Descriptive Quality Score surged to **86.31%**, and Diagnostic Accuracy jumped **7.25x** over baseline to **17.39%**.
3. **Ultra-Lightweight Edge Deployment**: The trained adapter measures just **2.36 MB** (a 99.8% compression over the 1.4 GB base model), achieving **82 ms inference latency** on an embedded NVIDIA Jetson Orin Nano for real-time UAV flight scouting.

---

## 📊 Empirical Benchmarks

| Metric | Pretrained BLIP (Zero-Shot) | 3K Exploratory Ablation (Best) | Scaled LoRA (`exp1_r4` — 30K) |
| :--- | :---: | :---: | :---: |
| **Validation Cross-Entropy Loss** | 11.1410 | 6.3500 | **5.1243 (-54%)** |
| **Descriptive Quality Score** | 2.19% | ~2.19% | **86.31%** |
| **BLEU-1 (Word Precision)** | 0.00% | 0.46% | **14.86%** |
| **ROUGE-L (Sentence Flow)** | 4.27% | 6.50% | **16.89%** |
| **Diagnostic Accuracy** | 2.39% (random guess) | 3.91% | **17.39% (7.25x)** |
| **Remediation Alignment** | 0.00% | 3.76% | **8.76%** |
| **Trainable Parameters** | 362M (100%) | 589K (0.16%) | **589,824 (0.16%)** |
| **Adapter Storage Size** | 1,447 MB (1.4 GB) | 2.36 MB | **2.36 MB** |
| **Inference Latency** | >450 ms | 82 ms | **82 ms / frame (12+ FPS)** |

---

## 📁 Repository Structure
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/KaliNangia/lora-vqa-captioning/blob/main/learn_training.ipynb)

```
├── learn_training.ipynb           # Single-cell configurable training notebook (Run on Colab/Kaggle)
├── 01_evaluation.ipynb            # Multi-experiment benchmark evaluation across 16 runs
├── 02_training.ipynb              # LoRA fine-tuning pipeline on 30,000 multi-spectral images
├── 03_testing.ipynb               # In-field VQA inference, case studies & robustness testing
├── presentation.html              # 14-slide interactive presentation with real maps & plots
├── farmland_vqa_lora_industrial_report.pdf  # 7-page technical industrial report
├── farmland_vqa_lora_industrial_report.tex  # Complete LaTeX source
├── farmland_vqa_lora_industrial_report.md   # Complete Markdown documentation
├── real_dataset_samples/          # Authentic Agriculture-Vision RGB & NRG field tiles
└── README.md                      # Project documentation
```

---

## 🚀 Quickstart & Reproduction

### 1. Installation
```bash
pip install torch torchvision transformers peft accelerate datasets evaluate reportlab
```

### 2. Mount Pretrained LoRA Adapter from Hugging Face
```python
from transformers import BlipProcessor, BlipForQuestionAnswering
from peft import PeftModel

model_id = "Salesforce/blip-vqa-base"
hf_repo = "KaliNangia/farmland-blip-lora"

processor = BlipProcessor.from_pretrained(model_id)
base_model = BlipForQuestionAnswering.from_pretrained(model_id)
model = PeftModel.from_pretrained(base_model, hf_repo, subfolder="exp1_r4").to("cuda")
```

### 3. Run Agronomic Inference on Aerial Drone Tile
```python
from PIL import Image

image = Image.open("real_dataset_samples/6QJVLIDRR_4692-3565-5204-4077_rgb.jpg")
question = "What agricultural stress is visible in this aerial image and what remediation applies?"

inputs = processor(image, question, return_tensors="pt").to("cuda")
out = model.generate(**inputs, max_new_tokens=64)
print(processor.decode(out[0], skip_special_tokens=True))
# Output: "Canopy drydown and soil moisture deficit across crop rows. Deploy variable-rate pivot irrigation."
```

---

## 📄 License
This project is licensed under the [MIT License](LICENSE).
