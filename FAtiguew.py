import os, pandas as pd, numpy as np, matplotlib.pyplot as plt, seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve, precision_recall_curve, auc
import shap
import datetime
import textwrap

log_path = "live_log.csv"
assert os.path.exists(log_path), "live_log.csv not found. Make sure you added logging to the streaming code and recorded some frames."


df_log = pd.read_csv(log_path)
print("Loaded log:", df_log.shape)
print(df_log.columns.tolist())


feat_cols = [c for c in df_log.columns if c.startswith("feat_")]
print("Detected features:", feat_cols)


df_log['prob'] = df_log['prob'].astype(float)
if 'smoothed_prob' in df_log.columns:
    df_log['smoothed_prob'] = df_log['smoothed_prob'].astype(float)
if 'ground_truth' in df_log.columns:
    df_log['ground_truth'] = df_log['ground_truth'].astype(int)

os.makedirs("report_figs", exist_ok=True)


plt.figure(figsize=(10,4))
plt.plot(df_log['frame_idx'], df_log['prob'], label='raw_prob', alpha=0.4)
if 'smoothed_prob' in df_log.columns:
    plt.plot(df_log['frame_idx'], df_log['smoothed_prob'], label='smoothed_prob', linewidth=2)
plt.xlabel("Frame index")
plt.ylabel("Predicted fatigue probability")
plt.title("Live Prediction Time-series")
plt.legend()
plt.grid(True)
ts_fig = "report_figs/time_series_probs.png"
plt.tight_layout(); plt.savefig(ts_fig, dpi=150); plt.close()


metrics_text = ""
if 'ground_truth' in df_log.columns:
    y_true = df_log['ground_truth'].values
    y_prob = df_log['smoothed_prob'].values if 'smoothed_prob' in df_log.columns else df_log['prob'].values
    y_pred = (y_prob >= 0.5).astype(int)

   
    crep = classification_report(y_true, y_pred, output_dict=False)
    print("Classification report:\n", crep)
    metrics_text += "## Classification Report\n\n```\n" + crep + "\n```\n\n"

    
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(4,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False)
    plt.xlabel("Predicted"); plt.ylabel("True")
    plt.title("Confusion Matrix")
    cm_fig = "report_figs/confusion_matrix.png"
    plt.tight_layout(); plt.savefig(cm_fig, dpi=150); plt.close()

   
    try:
        auc_score = roc_auc_score(y_true, y_prob)
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.figure(figsize=(4,4))
        plt.plot(fpr, tpr, label=f"ROC AUC={auc_score:.3f}")
        plt.plot([0,1],[0,1],'k--', alpha=0.5)
        plt.xlabel("FPR"); plt.ylabel("TPR")
        plt.title("ROC Curve")
        plt.legend()
        roc_fig = "report_figs/roc_curve.png"
        plt.tight_layout(); plt.savefig(roc_fig, dpi=150); plt.close()
        metrics_text += f"- ROC AUC: {auc_score:.3f}\n\n"
    except Exception as e:
        print("ROC/ AUC failed:", e)

 
    try:
        prec, rec, th = precision_recall_curve(y_true, y_prob)
        pr_auc = auc(rec, prec)
        plt.figure(figsize=(4,4))
        plt.plot(rec, prec, label=f"PR AUC={pr_auc:.3f}")
        plt.xlabel("Recall"); plt.ylabel("Precision")
        plt.title("Precision-Recall Curve")
        plt.legend()
        pr_fig = "report_figs/pr_curve.png"
        plt.tight_layout(); plt.savefig(pr_fig, dpi=150); plt.close()
        metrics_text += f"- PR AUC: {pr_auc:.3f}\n\n"
    except Exception as e:
        print("PR curve failed:", e)

  
    acc = (y_true == y_pred).mean()
    metrics_text = f"**Overall accuracy:** {acc*100:.2f}%\n\n" + metrics_text
else:
    metrics_text = "No ground-truth available in logs; only prediction traces will be reported.\n\n"


X = df_log[feat_cols].values

plt.figure(figsize=(8,4))
for i,c in enumerate(feat_cols):
    sns.kdeplot(df_log[c], label=c, fill=False)
plt.title("Feature distributions (live log)")
plt.legend()
dist_fig = "report_figs/feat_distributions.png"
plt.tight_layout(); plt.savefig(dist_fig, dpi=150); plt.close()


try:
    if len(X) >= 5:
        bg = X[np.random.choice(len(X), min(20, len(X)), replace=False)]
    else:
        bg = X

    def model_wrapper(z):
   
        out = []
        for row in z:
            out.append(predict_fn(row))
        return np.array(out)
    expl = shap.KernelExplainer(model_wrapper, bg)

    sample_for_shap = X[np.random.choice(len(X), min(50, len(X)), replace=False)]
    shap_vals = expl.shap_values(sample_for_shap, nsamples=50)
   
    if isinstance(shap_vals, list):
        sv = np.array(shap_vals[0])
    else:
        sv = np.array(shap_vals)
  
    plt.figure(figsize=(6,4))
    mean_abs = np.mean(np.abs(sv), axis=0)
    order = np.argsort(mean_abs)[::-1]
    names = [feat_cols[i] for i in order]
    vals = mean_abs[order]
    sns.barplot(x=vals, y=names)
    plt.title("Mean |SHAP value| per feature (live log subset)")
    shapbar_fig = "report_figs/shap_mean_bar.png"
    plt.tight_layout(); plt.savefig(shapbar_fig, dpi=150); plt.close()
    shap_ok = True
except Exception as e:
    print("SHAP summary failed:", e)
    shap_ok = False


report_md = []
report_md.append("# Real-time Wearable Fatigue Monitoring — Report\n")
report_md.append(f"**Generated:** {datetime.datetime.utcnow().isoformat()} UTC\n\n")
report_md.append("## 1. Summary of Stream\n")
report_md.append(f"- Total frames logged: **{len(df_log)}**\n")
if 'ground_truth' in df_log.columns:
    report_md.append(f"- Ground truth available: yes (column `{ 'ground_truth' }`)\n")
else:
    report_md.append("- Ground truth available: **no**\n")

report_md.append("\n## 2. Metrics\n")
report_md.append(metrics_text)

report_md.append("\n## 3. Visualizations\n")
report_md.append(f"- Time-series: ![]({ts_fig})\n")
if 'cm_fig' in locals():
    report_md.append(f"- Confusion matrix: ![]({cm_fig})\n")
if 'roc_fig' in locals():
    report_md.append(f"- ROC curve: ![]({roc_fig})\n")
if 'pr_fig' in locals():
    report_md.append(f"- Precision-Recall curve: ![]({pr_fig})\n")
report_md.append(f"- Feature distributions: ![]({dist_fig})\n")
if shap_ok:
    report_md.append(f"- SHAP mean absolute importance: ![]({shapbar_fig})\n")


report_md.append("\n## 4. Interpretation & Comparison with Literature\n")
report_md.append(textwrap.dedent("""\
Your live monitoring run produced robust predictive performance ))


report_md.append("\n## 5. Practical Implications\n")


with open("results_report.md", "w") as f:
    f.write("\n".join(report_md))

print("\n Report generated: results_report.md")
print("Figures saved to folder: report_figs")
