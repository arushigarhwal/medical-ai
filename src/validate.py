import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sentence_transformers import SentenceTransformer, util
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import os

# ============================================================
# 🔹 Load ground truth and predictions
# ============================================================
ground_truth = pd.read_csv("data/ground_truth.csv", engine="python", quotechar='"')
with open("data/predictions.json") as f:
    predictions = json.load(f)

# ============================================================
# 🔹 Initialize models and metrics
# ============================================================
model = SentenceTransformer("all-MiniLM-L6-v2")
scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
smooth = SmoothingFunction().method1

# Metric counters
total_tests, correct_values, correct_units, correct_names = 0, 0, 0, 0
summary_sims, report_sims, bleu_scores, rouge_scores = [], [], [], []

# ============================================================
# 🔹 Process each prediction
# ============================================================
for pred in predictions:
    rid = pred["Report_ID"]
    pred_text = pred["Prediction"]
    truth_rows = ground_truth[ground_truth["Report_ID"] == rid]

    if truth_rows.empty:
        continue

    for _, row in truth_rows.iterrows():
        total_tests += 1

        if str(row["True_Value"]) in pred_text:
            correct_values += 1
        if str(row["Unit"]) in pred_text:
            correct_units += 1
        if row["Test_Name"].lower() in pred_text.lower():
            correct_names += 1

    # Combine ground truth text for semantic comparison
    gt_summary = " ".join(truth_rows["True_Summary"].astype(str).unique())
    gt_full = " ".join(
        f"{r.Test_Name} {r.True_Value}{r.Unit}" for _, r in truth_rows.iterrows()
    )

    # Sentence embeddings
    emb_pred = model.encode(pred_text, convert_to_tensor=True)
    emb_gt_summary = model.encode(gt_summary, convert_to_tensor=True)
    emb_gt_full = model.encode(gt_full, convert_to_tensor=True)

    summary_sims.append(util.cos_sim(emb_pred, emb_gt_summary).item())
    report_sims.append(util.cos_sim(emb_pred, emb_gt_full).item())

    # Lexical metrics
    bleu = sentence_bleu([gt_summary.split()], pred_text.split(), smoothing_function=smooth)
    rouge = scorer.score(gt_summary, pred_text)["rougeL"].fmeasure
    bleu_scores.append(bleu)
    rouge_scores.append(rouge)

# ============================================================
# 🔹 Aggregate metrics
# ============================================================
def avg(lst):
    return sum(lst) / len(lst) if lst else 0

value_acc = (correct_values / total_tests) * 100
unit_acc = (correct_units / total_tests) * 100
name_acc = (correct_names / total_tests) * 100
table_acc = ((correct_values + correct_units + correct_names) / (3 * total_tests)) * 100

metrics = {
    "Test Name Accuracy (%)": round(name_acc, 2),
    "Value Accuracy (%)": round(value_acc, 2),
    "Unit Accuracy (%)": round(unit_acc, 2),
    "Table Extraction Accuracy (%)": round(table_acc, 2),
    "BLEU Score": round(avg(bleu_scores), 3),
    "ROUGE-L Score": round(avg(rouge_scores), 3),
    "Semantic Summary Similarity": round(avg(summary_sims), 3),
    "Report-Level Similarity": round(avg(report_sims), 3),
}

print("\n📊 DETAILED VALIDATION RESULTS")
for k, v in metrics.items():
    print(f"{k}: {v}")

# ============================================================
# 📈 Visualization Section (Figures 5.1–5.3)
# ============================================================
os.makedirs("results", exist_ok=True)

# ---------- Figure 5.1: Accuracy Comparison ----------
plt.figure(figsize=(8, 5))
sns.barplot(
    x=["Test Name", "Value", "Unit", "Table Extraction"],
    y=[name_acc, value_acc, unit_acc, table_acc],
    palette="Blues_d"
)
plt.title("Accuracy Comparison of Extracted Attributes", fontsize=14)
plt.ylabel("Accuracy (%)")
plt.tight_layout()
plt.savefig("results/figure5_1_accuracy_comparison.png", dpi=300)
plt.close()

# ---------- Figure 5.2: BLEU, ROUGE, Semantic Comparison ----------
plt.figure(figsize=(8, 5))
sns.barplot(
    x=["BLEU", "ROUGE-L", "Semantic Similarity", "Report-Level Similarity"],
    y=[avg(bleu_scores), avg(rouge_scores), avg(summary_sims), avg(report_sims)],
    palette="Greens_d"
)
plt.title("BLEU, ROUGE, and Semantic Similarity Comparison", fontsize=14)
plt.ylabel("Score (0–1)")
plt.tight_layout()
plt.savefig("results/figure5_2_text_similarity.png", dpi=300)
plt.close()

# ---------- Figure 5.3: Semantic Similarity Distribution ----------
plt.figure(figsize=(8, 5))
plt.scatter(range(len(report_sims)), report_sims, color="orange", alpha=0.7, label="Report-Level Similarity")
plt.axhline(y=avg(report_sims), color="red", linestyle="--", label=f"Average = {avg(report_sims):.3f}")
plt.title("Report-Level Semantic Similarity Distribution", fontsize=14)
plt.xlabel("Report Index")
plt.ylabel("Cosine Similarity")
plt.legend()
plt.tight_layout()
plt.savefig("results/figure5_3_semantic_distribution.png", dpi=300)
plt.close()

# ---------- Save summary CSV ----------
pd.DataFrame(list(metrics.items()), columns=["Metric", "Value"]).to_csv("results/validation_summary.csv", index=False)

print("\n✅ Figures and summary saved in 'results/' folder:")
print(" - figure5_1_accuracy_comparison.png")
print(" - figure5_2_text_similarity.png")
print(" - figure5_3_semantic_distribution.png")
print(" - validation_summary.csv")
