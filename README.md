# LoRA-Adapted Vision-Language Modeling for Farmland Stress

An end-to-end parameter-efficient vision-language adaptation pipeline applying **LoRA (Low-Rank Adaptation)** to **Salesforce BLIP** for automated visual question answering (VQA) and captioning of aerial crop stress imagery.

---

## 🎯 The Problem
Pretrained Vision-Language Models (VLMs) like Salesforce BLIP are trained on massive web datasets (such as COCO and Flickr) with ground-level, eye-level perspectives. When applied to **nadir (top-down) remote-sensing aerial imagery**, they face a severe **domain gap**:
- They produce generic or hallucinated descriptions (e.g., classifying standing water as a "lake" or "road").
- They fail to detect and diagnose subtle agronomic anomalies like nutrient deficiency (chlorosis), weed clusters, or early crop drydown.
- Full fine-tuning of multi-billion parameter models is computationally prohibitive and causes **catastrophic forgetting** of base language reasoning.

---

## 💡 The Solution
Using a parameter-efficient domain-adaptation methodology inspired by **GeoChat (CVPR 2024)**:
1. **Parameter-Efficient Fine-Tuning (PEFT)**: Freeze the base Vision Transformer (ViT) and Text Decoder weights, updating only low-rank adapter matrices ($A$ and $B$) inserted into the **cross-attention projections**.
2. **Automated Multimodal Generation**: Transform spatial anomaly segmentation masks from the **Agriculture-Vision** dataset into structured VQA pairs and diagnostic captions.
3. **Rigorous Evaluation**: Benchmark performance against a zero-shot BLIP baseline using BLEU, ROUGE, Exact Match accuracy, and hedging analysis on ambiguous borderline stress patterns.

---

## 🚀 Key Learning Outcomes

Through building and experimenting with this project, the core engineering and research competencies developed include:

1. **Vision-Language Model (VLM) Architecture**:
   - Understanding multimodal cross-attention mechanisms between Vision Transformers (ViT patch embeddings) and autoregressive language decoders.
2. **Parameter-Efficient Fine-Tuning (PEFT & LoRA)**:
   - Formulating low-rank decomposition ($W = W_0 + \frac{\alpha}{r}BA$), selecting optimal adapter rank ($r$) and scaling ($\alpha$), and analyzing parameter efficiency vs. task accuracy.
3. **Remote-Sensing Domain Adaptation**:
   - Overcoming the distribution shift between web-scale ground photography and high-resolution nadir aerial imagery.
4. **Data Engineering for Multimodal VQA**:
   - Translating spatial segmentation masks into conversational question-answer pairs and descriptive diagnostic captions.
5. **Evaluation, Uncertainty & Hedging**:
   - Evaluating open-ended text generation using BLEU and ROUGE, and analyzing model hedging/confidence behavior on borderline, ambiguous visual evidence.
6. **Robustness & Generalization**:
   - Stress-testing models against prompt paraphrasing, environmental image noise, and visual perturbations.

---

## 🛠️ Tech Stack
- **Frameworks**: PyTorch, Hugging Face (`transformers`, `peft`, `accelerate`, `datasets`, `evaluate`)
- **Base Model**: Salesforce BLIP (`Salesforce/blip-image-captioning-base` / `blip-vqa-base`)
- **Dataset**: Agriculture-Vision (Aerial RGB & Anomaly Segmentation Masks)

---

## 📄 License
This project is open-source under the [MIT License](LICENSE).
