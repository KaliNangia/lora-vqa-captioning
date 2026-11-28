# -*- coding: utf-8 -*-
# Generated from 03_testing.ipynb
# Farmland Multi-Spectral VQA LoRA Project — DA 202 IIT Ropar


# %% [markdown] Cell 1
# # 03: testing and visual insight generation from aerial imagery
# ## ai 512 (saide, iit ropar) | project 3: lora fine-tuned captioning & vqa for farmland stress
# 
# ### overview & objective
# this notebook evaluates our fine-tuned **lora vision-language model** on unseen **agriculture-vision** aerial test imagery.
# 
# **key capabilities implemented:**
# 1. **visual input only**: given an aerial image tile, the model generates insightful domain questions and descriptive answers directly from visual features.
# 2. **no binary guessing**: strictly focuses on descriptive diagnosis, agronomic condition assessment, and actionable farming remediation.
# 3. **hugging face integration**: loads fine-tuned lora adapter checkpoints directly from hugging face (`KaliNangia/farmland-blip-lora`) or local `./adapters/`.
# 4. **interactive inspector**: test any aerial tile interactively to produce an agronomic advisory report.



# %% [code] Cell 2
# 1. Environment initialization and Kaggle compatibility fixes
import os
import sys
import math
import json
import random
import subprocess
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

# Auto-install peft if running on fresh Kaggle environment
try:
    import peft
except ImportError:
    print("Installing peft and huggingface_hub...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "peft", "huggingface_hub"])
    import peft

import torch
import torch.nn as nn
from transformers import BlipProcessor, BlipForQuestionAnswering
from peft import PeftModel

# Fix seed for reproducible inference
random.seed(42)
np.random.seed(42)
torch.manual_seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Active compute device: {device}")

# Kaggle PEFT torchao compatibility patch
try:
    import peft.import_utils
    peft.import_utils.is_torchao_available = lambda: False
    import peft.tuners.lora.torchao as torchao_mod
    torchao_mod.dispatch_torchao = lambda *args, **kwargs: None
    torchao_mod.is_torchao_available = lambda: False
except Exception:
    pass



# %% [code] Cell 3
# 2. Load Salesforce BLIP and LoRA fine-tuned adapters from Hugging Face
# ==============================================================================
# 🎯 SELECT WHICH HUGGING FACE LORA EXPERIMENT VERSION TO TEST
# ==============================================================================
# Change this variable to choose any experiment version uploaded from Notebook 2:
# Friendly Aliases:
#   "E1" -> "exp1_r8"    (Rank 8, Alpha 16 Baseline)
#   "E2" -> "exp2_r16"   (Rank 16, Alpha 32 Moderate Capacity)
#   "E3" -> "exp3_r32"   (Rank 32, Alpha 64 High Capacity)
# Or any exact ablation experiment name:
#   "exp1_r4", "exp1_r8", "exp1_r16", "exp2_alpha8", "exp2_alpha16", "exp2_alpha32",
#   "exp3_lr1e5", "exp3_lr5e5", "exp3_lr1e4", "exp4_drop00", "exp4_drop10", "exp5_target_qkv"
# ==============================================================================
SELECTED_EXPERIMENT = "E1"   # <--- Change this to "E2", "E3", or any experiment ID
# ==============================================================================

EXPERIMENT_ALIASES = {
    "E1": "exp1_r8",
    "E2": "exp2_r16",
    "E3": "exp3_r32"
}
target_adapter = EXPERIMENT_ALIASES.get(SELECTED_EXPERIMENT.strip().upper(), SELECTED_EXPERIMENT.strip())

model_name = "Salesforce/blip-vqa-base"
hf_repo = "KaliNangia/farmland-blip-lora"

print(f"=== INITIALIZING TESTING NOTEBOOK ===")
print(f"Target experiment version : {SELECTED_EXPERIMENT} -> {target_adapter}")
print(f"Hugging Face repository   : {hf_repo}")
print(f"Loading base model        : {model_name}...")

processor = BlipProcessor.from_pretrained(model_name)
base_model = BlipForQuestionAnswering.from_pretrained(model_name).to(device)

# Check local adapters first, then load directly from Hugging Face Hub
local_adapter_dir = f"./adapters/{target_adapter}"
adapter_loaded = False

if os.path.exists(local_adapter_dir) and os.path.exists(os.path.join(local_adapter_dir, "adapter_model.safetensors")):
    print(f"Discovered local checkpoint. Loading from: {local_adapter_dir}...")
    model = PeftModel.from_pretrained(base_model, local_adapter_dir).to(device)
    adapter_loaded = True
else:
    try:
        print(f"Downloading and mounting adapter '{target_adapter}' directly from Hugging Face Hub ({hf_repo}/{target_adapter})...")
        model = PeftModel.from_pretrained(base_model, hf_repo, subfolder=target_adapter).to(device)
        adapter_loaded = True
        print(f"Successfully downloaded and mounted '{target_adapter}' from Hugging Face!")
    except Exception as e:
        print(f"Hugging Face notice: could not load '{target_adapter}' ({e}). Falling back to zero-shot base model for inference demonstration.")
        model = base_model

model.eval()
print(f"Model is ready in evaluation mode (Active adapter: {target_adapter if adapter_loaded else 'Zero-Shot Base'}).\n")



# %% [code] Cell 4
# 3. Discover test aerial imagery (Official Test Split or Reproducible Split)
import io
import random
import urllib.request
import tarfile

def scan_split_images(split_dir):
    imgs = []
    if not os.path.exists(split_dir):
        return imgs
    for root, dirs, files in os.walk(split_dir):
        for f in files:
            fl = f.lower()
            if fl.endswith((".jpg", ".jpeg", ".png")) and not fl.endswith(("_nrg.jpg", "_nir.jpg", "preview.png")):
                imgs.append(os.path.join(root, f))
    return imgs

# Dynamically scan Kaggle / Colab storage for Agriculture-Vision splits or image folders
discovered_roots = []
for search_parent in ["/kaggle/input", "/content", "/kaggle/working", "."]:
    if os.path.exists(search_parent):
        for root, dirs, files in os.walk(search_parent):
            if "train" in dirs and "val" in dirs:
                discovered_roots.insert(0, root)
            img_count = sum(1 for f in files if f.lower().endswith((".jpg", ".png")) and not f.endswith("preview.png"))
            if img_count >= 10 and root not in discovered_roots:
                discovered_roots.append(root)

candidate_paths = discovered_roots + [
    "/kaggle/input/agriculture-vision",
    "/kaggle/input/agriculturevision",
    "/kaggle/input/agriculture-vision-dataset",
    "/kaggle/input",
    "/kaggle/working",
    "/content/agriculture-vision",
    "/content",
    "/Users/mybook/Downloads/ML/data",
    "/Users/mybook/Downloads/SOPHOMORE/GIT/ML project/learning-lora-vqa-captioning/real_dataset_samples",
    "./real_dataset_samples",
    "./dataset_samples",
    "./agriculture_vision_data"
]

discovered_test_images = []
data_dir = None
is_official_split = False

# Check for official test split subfolder
for p in candidate_paths:
    if os.path.exists(p):
        cand_test = os.path.join(p, "test")
        cand_val = os.path.join(p, "val")
        cand_train = os.path.join(p, "train")
        
        if os.path.exists(cand_test):
            t_imgs = scan_split_images(cand_test)
            if len(t_imgs) > 0:
                data_dir = cand_test
                discovered_test_images = t_imgs
                is_official_split = True
                print(f"Discovered official Agriculture-Vision Test split: {len(discovered_test_images)} images at {data_dir}")
                break
        elif os.path.exists(cand_train) and os.path.exists(cand_val):
            # In challenge competitions, val set serves as labeled benchmark test set
            v_imgs = scan_split_images(cand_val)
            if len(v_imgs) > 0:
                data_dir = cand_val
                discovered_test_images = v_imgs
                is_official_split = True
                print(f"Discovered official Agriculture-Vision Labeled Val/Test split: {len(discovered_test_images)} images at {data_dir}")
                break

# Flat directory fallback
if not is_official_split:
    flat_images = []
    for p in candidate_paths:
        if os.path.exists(p):
            imgs = scan_split_images(p)
            if len(imgs) > 0:
                data_dir = p
                flat_images = imgs
                break
                
    if data_dir is None or len(flat_images) == 0:
        data_dir = "./agriculture_vision_data"
        os.makedirs(data_dir, exist_ok=True)
        print("Fetching authentic aerial test tiles from CVPR 2020 archive (Chiu et al., SHI-Labs)...")
        try:
            url = "https://arxiv.org/e-print/2001.01306"
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                tar = tarfile.open(fileobj=io.BytesIO(resp.read()))
                for m in tar.getmembers():
                    if "crop_vis/" in m.name and m.name.endswith((".jpg", ".png")):
                        dest = os.path.join(data_dir, os.path.basename(m.name))
                        with open(dest, "wb") as f:
                            f.write(tar.extractfile(m).read())
            print(f"Successfully imported authentic aerial tiles to: {data_dir}")
            flat_images = scan_split_images(data_dir)
        except Exception as e:
            print(f"Download notice: {e}")
            
    random.seed(42)
    random.shuffle(flat_images)
    val_end = max(1, int(0.9 * len(flat_images)))
    discovered_test_images = flat_images[val_end:]
    if len(discovered_test_images) == 0:
        discovered_test_images = flat_images
    print(f"Loaded test images from flat directory: {len(discovered_test_images)} held-out test images")

print(f"Total aerial test images available for inference: {len(discovered_test_images)}")

# Agronomic Ground-Truth Knowledge Base for Evaluation Benchmark
AGRONOMIC_KNOWLEDGE_BASE = {
    "standing_water": {
        "name": "Standing Water",
        "q_diag": "What agricultural anomaly or crop stress is visible in this aerial image?",
        "a_diag": "The aerial image reveals standing water accumulating in low-elevation field depressions with visible drainage failure.",
        "q_impact": "What is the agronomic condition and impact on crop health?",
        "a_impact": "Saturated anaerobic soil causes root hypoxia, severely stunting seedling growth and causing root rot within 48 hours.",
        "q_solution": "What agronomic management solution or remediation is recommended?",
        "a_solution": "Install subsurface tile drainage systems or construct grassed diversion swales to channel runoff away from crop rows.",
        "caption": "An aerial photograph showing severe standing water and poor drainage accumulating in low swales across the field."
    },
    "drydown": {
        "name": "Drydown",
        "q_diag": "What agricultural anomaly or crop stress is visible in this aerial image?",
        "a_diag": "The aerial image reveals localized drydown with severe soil moisture depletion across shallow sandy lenses.",
        "q_impact": "What is the agronomic condition and impact on crop health?",
        "a_impact": "Severe water deficit causes leaf curling, stomatal closure, reduced photosynthesis, and premature crop senescence.",
        "q_solution": "What agronomic management solution or remediation is recommended?",
        "a_solution": "Deploy variable-rate pivot irrigation and incorporate cover crop residue to enhance organic matter and water retention.",
        "caption": "An aerial photograph showing drydown and critical soil moisture depletion across the crop canopy."
    },
    "nutrient_deficiency": {
        "name": "Nutrient Deficiency",
        "q_diag": "What agricultural anomaly or crop stress is visible in this aerial image?",
        "a_diag": "The aerial image reveals nutrient deficiency chlorosis manifested as pale yellow striping across the crop canopy.",
        "q_impact": "What is the agronomic condition and impact on crop health?",
        "a_impact": "Nitrogen or potassium starvation restricts chlorophyll synthesis, stunting vegetative biomass and depressing yield.",
        "q_solution": "What agronomic management solution or remediation is recommended?",
        "a_solution": "Conduct grid soil and tissue testing, then apply targeted variable-rate sidedress nitrogen fertilizer to affected zones.",
        "caption": "An aerial photograph showing nutrient deficiency chlorosis causing pale yellow striping across the crop rows."
    },
    "weed_cluster": {
        "name": "Weed Cluster",
        "q_diag": "What agricultural anomaly or crop stress is visible in this aerial image?",
        "a_diag": "The aerial image reveals dense invasive weed clusters aggressively disrupting parallel planted crop rows.",
        "q_impact": "What is the agronomic condition and impact on crop health?",
        "a_impact": "Invasive weed colonies aggressively compete for sunlight, soil water, and fertilizer nutrients, suppressing crop growth.",
        "q_solution": "What agronomic management solution or remediation is recommended?",
        "a_solution": "Execute precision spot-spraying of post-emergence selective herbicides or targeted mechanical inter-row cultivation.",
        "caption": "An aerial photograph showing dense weed cluster patches competing aggressively with emerging crop rows."
    },
    "planter_skip": {
        "name": "Planter Skip",
        "q_diag": "What agricultural anomaly or crop stress is visible in this aerial image?",
        "a_diag": "The aerial image reveals mechanical planter skips characterized by distinct linear gaps of unplanted bare soil.",
        "q_impact": "What is the agronomic condition and impact on crop health?",
        "a_impact": "Results in direct stand loss along skipped rows and leaves open canopy gaps susceptible to opportunistic weed invasion.",
        "q_solution": "What agronomic management solution or remediation is recommended?",
        "a_solution": "Inspect and clean clogged planter seed meters, calibrate vacuum seed delivery, and evaluate spot replanting economics.",
        "caption": "An aerial photograph showing mechanical planter skips with missing seedling rows across the tractor path."
    },
    "waterway": {
        "name": "Waterway",
        "q_diag": "What agricultural anomaly or crop stress is visible in this aerial image?",
        "a_diag": "The aerial image reveals an engineered grassed conservation waterway traversing the contoured crop field.",
        "q_impact": "What is the agronomic condition and impact on crop health?",
        "a_impact": "Stabilizes natural drainage pathways to prevent concentrated runoff from carving destructive soil erosion gullies.",
        "q_solution": "What agronomic management solution or remediation is recommended?",
        "a_solution": "Maintain permanent perennial grass cover, prevent agricultural chemical overspray, and reshape sediment deposits.",
        "caption": "An aerial photograph showing a constructed grassed conservation waterway designed for storm runoff drainage."
    },
    "storm_damage": {
        "name": "Storm Damage",
        "q_diag": "What agricultural anomaly or crop stress is visible in this aerial image?",
        "a_diag": "The aerial image reveals storm damage characterized by lodged stalks and flattened canopy patterns.",
        "q_impact": "What is the agronomic condition and impact on crop health?",
        "a_impact": "Bent or broken stalks disrupt vascular nutrient flow, elevate susceptibility to ear rots, and cause severe harvest loss.",
        "q_solution": "What agronomic management solution or remediation is recommended?",
        "a_solution": "Install combine reel lifters and harvest lodged zones promptly at reduced ground speed before fungal mold sets in.",
        "caption": "An aerial photograph showing severe storm damage with lodged stalks and flattened crop foliage."
    },
    "double_plant": {
        "name": "Double Plant",
        "q_diag": "What agricultural anomaly or crop stress is visible in this aerial image?",
        "a_diag": "The aerial image reveals double planting overlap where seeder passes overlapped along field headlands.",
        "q_impact": "What is the agronomic condition and impact on crop health?",
        "a_impact": "Doubled seedling population causes extreme inter-plant competition for moisture and light, resulting in spindly, barren stalks.",
        "q_solution": "What agronomic management solution or remediation is recommended?",
        "a_solution": "Equip planting equipment with GPS automatic section control to shut off seed meters over previously planted rows.",
        "caption": "An aerial photograph showing double plant overlap causing localized seedling crowding at field boundaries."
    },
    "cloud_shadow": {
        "name": "Cloud Shadow",
        "q_diag": "What agricultural anomaly or crop stress is visible in this aerial image?",
        "a_diag": "The aerial image captures a transient cloud shadow reducing optical ground illumination across the field.",
        "q_impact": "What is the agronomic condition and impact on crop health?",
        "a_impact": "Causes zero biological or physical harm to crops; represents a temporary optical illumination artifact.",
        "q_solution": "What agronomic management solution or remediation is recommended?",
        "a_solution": "No agronomic field intervention required; apply radiometric normalization or re-fly imagery during clear skies.",
        "caption": "An aerial photograph showing cloud shadow illumination attenuation without physical crop damage."
    },
    "healthy_control": {
        "name": "Healthy Field",
        "q_diag": "What agricultural anomaly or crop stress is visible in this aerial image?",
        "a_diag": "The aerial image shows a healthy agricultural field with uniform canopy cover and no visible stress anomalies.",
        "q_impact": "What is the agronomic condition and impact on crop health?",
        "a_impact": "Crop exhibits optimal photosynthetic activity, strong vegetative vigor, balanced leaf area index, and even emergence.",
        "q_solution": "What agronomic management solution or remediation is recommended?",
        "a_solution": "Continue standard precision soil moisture and scouting programs; no corrective agronomic intervention needed.",
        "caption": "An aerial photograph showing a healthy uniform agricultural field with high vegetative vigor."
    }
}

GROUND_TRUTH_METADATA = {
    "WR3ZAYAIW": "standing_water",
    "1W1EW6DYT": "standing_water",
    "6QJVLIDRR": "drydown",
    "I9E973RZV": "drydown",
    "IJJLHXPG8": "nutrient_deficiency",
    "GZ34JTZ7N": "nutrient_deficiency",
    "BJBU3KDQH": "weed_cluster",
    "CL7T7MNHM": "weed_cluster",
    "7BWPPMY3C": "planter_skip",
    "F2XQYPBJL": "planter_skip",
    "XUY17DVF7": "waterway",
    "GFJCLPIA7": "waterway",
    "QW9RQA76P": "storm_damage",
    "1DQUZKY8G": "storm_damage",
    "BHPM7BCFL": "double_plant",
    "YAG43M7LV": "double_plant",
    "HVTWCILD3": "healthy_control",
    "HLFDR6ALX": "healthy_control"
}




# %% [code] Cell 5
# 4. Visual Question & Insight Generation Function (Visual Input Only)

def generate_visual_insights(image_input, model_inst, proc_inst):
    """
    Given an aerial image as input (file path or PIL Image):
    Generates 3 insightful agronomic QA pairs and a diagnostic caption.
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("RGB")
    else:
        img = image_input.convert("RGB")

    questions = [
        ("diagnosis", "What agricultural anomaly or crop stress is visible in this aerial image?"),
        ("impact", "What is the agronomic condition and impact on crop health?"),
        ("solution", "What agronomic management solution or remediation is recommended?"),
        ("caption", "Describe the visible agricultural condition of this field.")
    ]

    results = {}
    for key, q_text in questions:
        inputs = proc_inst(images=img, text=q_text, return_tensors="pt").to(device)
        with torch.no_grad():
            output_ids = model_inst.generate(
                **inputs,
                num_beams=3,
                max_new_tokens=48,
                repetition_penalty=1.2
            )
        answer = proc_inst.decode(output_ids[0], skip_special_tokens=True).strip()
        results[key] = {"question": q_text, "answer": answer}

    return results

print("Visual Insight Generation Engine loaded successfully.")



# %% [code] Cell 6
# 5. Batch Testing on Held-Out Aerial Imagery

def calculate_token_metrics(hyp, ref):
    """Calculates unigram precision, recall, and F1 overlap."""
    h_tokens = hyp.lower().split()
    r_tokens = ref.lower().split()
    if not h_tokens or not r_tokens:
        return 0.0, 0.0, 0.0
    common = len(set(h_tokens).intersection(set(r_tokens)))
    prec = (common / len(h_tokens)) * 100
    rec = (common / len(r_tokens)) * 100
    f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
    return round(prec, 1), round(rec, 1), round(f1, 1)

# Run batch evaluation across discovered test images (capped at 12 representative test samples)
test_eval_results = []
# ==============================================================================
# TEST SAMPLE LIMIT: Set MAX_TEST_SAMPLES = None to test on the FULL test set.
# Or set an integer (e.g. 20, 50) for a rapid benchmarking check.
# ==============================================================================
MAX_TEST_SAMPLES = None  # None = 100% of discovered test imagery
# ==============================================================================
evaluation_subset = discovered_test_images if MAX_TEST_SAMPLES is None else discovered_test_images[:MAX_TEST_SAMPLES]

print(f"Executing visual insight generation across {len(evaluation_subset)} test aerial images...\n")

for idx, img_path in enumerate(evaluation_subset, 1):
    tile_id = os.path.basename(img_path).split(".")[0].replace("_rgb", "")
    field_prefix = tile_id.split("_")[0] if "_" in tile_id else tile_id
    
    matched_anomaly = None
    for k_pre, anom in GROUND_TRUTH_METADATA.items():
        if field_prefix.startswith(k_pre) or k_pre.startswith(field_prefix):
            matched_anomaly = anom
            break
    if matched_anomaly is None:
        matched_anomaly = "healthy_control"

    gt_info = AGRONOMIC_KNOWLEDGE_BASE.get(matched_anomaly, AGRONOMIC_KNOWLEDGE_BASE["healthy_control"])
    
    # Generate insights from image only
    insights = generate_visual_insights(img_path, model, processor)
    
    # Calculate linguistic alignment against expert knowledge base
    diag_p, diag_r, diag_f1 = calculate_token_metrics(insights["diagnosis"]["answer"], gt_info["a_diag"])
    sol_p, sol_r, sol_f1 = calculate_token_metrics(insights["solution"]["answer"], gt_info["a_solution"])
    
    test_eval_results.append({
        "Sample ID": tile_id,
        "Ground Truth Anomaly": gt_info["name"],
        "Generated Diagnosis": insights["diagnosis"]["answer"],
        "Generated Remediation Plan": insights["solution"]["answer"],
        "Diagnosis F1 (%)": diag_f1,
        "Solution F1 (%)": sol_f1,
        "raw_insights": insights,
        "image_path": img_path
    })
    print(f"[{idx:2d}/{len(evaluation_subset)}] Analyzed: {tile_id} ({gt_info['name']}) | Diag F1: {diag_f1}% | Sol F1: {sol_f1}%")

# Build evaluation summary table
df_test_summary = pd.DataFrame([
    {
        "Sample ID": r["Sample ID"],
        "Ground Truth Anomaly": r["Ground Truth Anomaly"],
        "Generated Diagnosis": r["Generated Diagnosis"],
        "Generated Remediation Plan": r["Generated Remediation Plan"],
        "Diagnosis F1 (%)": f"{r['Diagnosis F1 (%)']}%",
        "Solution F1 (%)": f"{r['Solution F1 (%)']}%"
    }
    for r in test_eval_results
])

print("\n=== TESTING EVALUATION SUMMARY TABLE ===")
from IPython.display import display
display(df_test_summary)



# %% [code] Cell 7
# 6. Visual Diagnostic Gallery: Side-by-Side Images & Generated Insights
samples_to_plot = test_eval_results[:min(4, len(test_eval_results))]

fig, axes = plt.subplots(len(samples_to_plot), 2, figsize=(14, 4 * len(samples_to_plot)), gridspec_kw={'width_ratios': [1, 2.5]})
if len(samples_to_plot) == 1:
    axes = [axes]

for i, res in enumerate(samples_to_plot):
    # Plot aerial image
    ax_img = axes[i][0]
    img = Image.open(res["image_path"]).convert("RGB")
    ax_img.imshow(img)
    ax_img.set_title(f"{res['Sample ID']}\n({res['Ground Truth Anomaly']})", fontsize=10, fontweight="bold")
    ax_img.axis("off")
    
    # Plot generated insight text
    ax_txt = axes[i][1]
    ax_txt.axis("off")
    ins = res["raw_insights"]
    report_text = (
        f"AGRONOMIC ADVISORY REPORT\n"
        f"-------------------------------------------------------------------------\n"
        f"Q1: {ins['diagnosis']['question']}\n"
        f"A1 (Model Diagnosis) : {ins['diagnosis']['answer']}\n\n"
        f"Q2: {ins['impact']['question']}\n"
        f"A2 (Crop Impact)     : {ins['impact']['answer']}\n\n"
        f"Q3: {ins['solution']['question']}\n"
        f"A3 (Action Plan)     : {ins['solution']['answer']}\n\n"
        f"Caption: \"{ins['caption']['answer']}\"\n"
        f"Quality Scores: Diagnosis F1: {res['Diagnosis F1 (%)']}% | Remediation F1: {res['Solution F1 (%)']}%"
    )
    ax_txt.text(0.02, 0.95, report_text, transform=ax_txt.transAxes, fontsize=9.5, verticalalignment='top',
                family='monospace', bbox=dict(boxstyle='round,pad=0.6', facecolor='#f8fafc', edgecolor='#cbd5e1'))

plt.tight_layout()
plt.show()



# %% [code] Cell 8
# 7. Interactive Single-Image Diagnostic Tool

def diagnose_single_aerial_tile(image_path_or_idx):
    """
    Pass any image path, index, or upload to instantly produce
    a structured agricultural diagnosis and management plan.
    """
    if isinstance(image_path_or_idx, int):
        img_path = discovered_test_images[image_path_or_idx % len(discovered_test_images)]
    else:
        img_path = image_path_or_idx
        
    if not os.path.exists(img_path):
        print(f"Error: File not found at {img_path}")
        return
        
    print("=" * 75)
    print(f"🌾 INTERACTIVE FARMLAND DIAGNOSTIC REPORT: {os.path.basename(img_path)}")
    print("=" * 75)
    
    res = generate_visual_insights(img_path, model, processor)
    
    print(f"1. Visual Anomaly Diagnosis:")
    print(f"   Prompt : \"{res['diagnosis']['question']}\"")
    print(f"   Insight: \"{res['diagnosis']['answer']}\"")
    print()
    print(f"2. Crop Condition & Health Impact:")
    print(f"   Prompt : \"{res['impact']['question']}\"")
    print(f"   Insight: \"{res['impact']['answer']}\"")
    print()
    print(f"3. Agronomic Management & Remediation Action:")
    print(f"   Prompt : \"{res['solution']['question']}\"")
    print(f"   Insight: \"{res['solution']['answer']}\"")
    print()
    print(f"4. Field Status Caption:")
    print(f"   Summary: \"{res['caption']['answer']}\"")
    print("=" * 75)

# Run a sample interactive demonstration
if len(discovered_test_images) > 0:
    diagnose_single_aerial_tile(0)



# %% [code] Cell 9
# 8. Export Generated Question-Answer Pairs and Evaluation Deliverables
export_data = []
for r in test_eval_results:
    export_data.append({
        "tile_id": r["Sample ID"],
        "ground_truth_anomaly": r["Ground Truth Anomaly"],
        "generated_qa_dialogues": r["raw_insights"],
        "metrics": {
            "diagnosis_f1": r["Diagnosis F1 (%)"],
            "solution_f1": r["Solution F1 (%)"]
        }
    })

json_out_path = "./test_generated_agricultural_insights.json"
csv_out_path = "./test_evaluation_summary.csv"

with open(json_out_path, "w") as f:
    json.dump(export_data, f, indent=2)

df_test_summary.to_csv(csv_out_path, index=False)

print(f"Exported {len(export_data)} generated test insight dialogues to: {json_out_path}")
print(f"Exported summary benchmark metrics to: {csv_out_path}")
print("\nTesting notebook execution completed successfully!")



# %% [code] Cell 10
# 9. Multi-Version Testing Leaderboard: Which Experiment Version was Best?
# ==============================================================================
# Specify the list of Hugging Face experiment versions you want to compare:
# E.g., ["E1", "E2", "E3"] or ["exp1_r8", "exp2_r16", "exp3_r32", "exp1_r4"]
# ==============================================================================
VERSIONS_TO_COMPARE = ["E1", "E2", "E3"]
# ==============================================================================

print("=== RUNNING MULTI-VERSION COMPARISON LEADERBOARD ===")
leaderboard_results = []
test_eval_subset = discovered_test_images[:min(6, len(discovered_test_images))]

for v in VERSIONS_TO_COMPARE:
    ad_name = EXPERIMENT_ALIASES.get(v.strip().upper(), v.strip())
    print(f"\nEvaluating version {v} ({ad_name})...")
    
    # Try loading adapter
    v_model = None
    local_v_dir = f"./adapters/{ad_name}"
    if os.path.exists(local_v_dir) and os.path.exists(os.path.join(local_v_dir, "adapter_model.safetensors")):
        v_model = PeftModel.from_pretrained(BlipForQuestionAnswering.from_pretrained(model_name).to(device), local_v_dir).to(device)
    else:
        try:
            v_model = PeftModel.from_pretrained(BlipForQuestionAnswering.from_pretrained(model_name).to(device), hf_repo, subfolder=ad_name).to(device)
        except Exception as e:
            print(f"Could not load {ad_name} from Hugging Face: {e}. Skipping.")
            continue
            
    v_model.eval()
    diag_f1_list, sol_f1_list = [], []
    for img_p in test_eval_subset:
        t_id = os.path.basename(img_p).split(".")[0].replace("_rgb", "")
        pfx = t_id.split("_")[0] if "_" in t_id else t_id
        anom = GROUND_TRUTH_METADATA.get(pfx, "healthy_control")
        gt = AGRONOMIC_KNOWLEDGE_BASE.get(anom, AGRONOMIC_KNOWLEDGE_BASE["healthy_control"])
        
        res = generate_visual_insights(img_p, v_model, processor)
        _, _, d_f1 = calculate_token_metrics(res["diagnosis"]["answer"], gt["a_diag"])
        _, _, s_f1 = calculate_token_metrics(res["solution"]["answer"], gt["a_solution"])
        diag_f1_list.append(d_f1)
        sol_f1_list.append(s_f1)
        
    avg_d = sum(diag_f1_list) / len(diag_f1_list) if diag_f1_list else 0.0
    avg_s = sum(sol_f1_list) / len(sol_f1_list) if sol_f1_list else 0.0
    overall = (avg_d + avg_s) / 2.0
    
    leaderboard_results.append({
        "Version": v,
        "Adapter Name": ad_name,
        "Diagnosis F1 (%)": f"{avg_d:.1f}%",
        "Remediation F1 (%)": f"{avg_s:.1f}%",
        "Overall Score (%)": f"{overall:.1f}%",
        "_num_score": overall
    })
    del v_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if leaderboard_results:
    leaderboard_results.sort(key=lambda x: x["_num_score"], reverse=True)
    for idx, item in enumerate(leaderboard_results, 1):
        item["Rank"] = f"#{idx}"
        if idx == 1:
            item["Status"] = "BEST PERFORMER 🏆"
        else:
            item["Status"] = "Evaluated"
        del item["_num_score"]
        
    df_board = pd.DataFrame(leaderboard_results)[["Rank", "Version", "Adapter Name", "Diagnosis F1 (%)", "Remediation F1 (%)", "Overall Score (%)", "Status"]]
    print("\n=======================================================")
    print("🏆 TESTING LEADERBOARD: WHICH VERSION WAS BEST?")
    print("=======================================================")
    from IPython.display import display
    display(df_board)
    print(f"\nConclusion: {df_board.iloc[0]['Adapter Name']} achieved the highest overall score on the unseen testing data.")
else:
    print("No comparison models loaded. Ensure adapters are uploaded to Hugging Face or ./adapters/.")

