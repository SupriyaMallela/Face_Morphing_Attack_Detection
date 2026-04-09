import os
import glob
from predict_model import predict_image
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, matthews_corrcoef
import numpy as np

def main():
    test_dir = r"d:\face_morphing\test_images"
    morph_dir = os.path.join(test_dir, "morph")
    real_dir = os.path.join(test_dir, "real")

    if not os.path.exists(morph_dir) or not os.path.exists(real_dir):
        print(f"Error: Could not find 'morph' or 'real' directories in {test_dir}")
        return

    extensions = ('*.jpg', '*.jpeg', '*.png', '*.bmp')
    morph_images = []
    real_images = []
    
    for ext in extensions:
        morph_images.extend(glob.glob(os.path.join(morph_dir, ext)))
        real_images.extend(glob.glob(os.path.join(real_dir, ext)))

    print(f"Found {len(morph_images)} morphed images and {len(real_images)} real images.")
    
    y_true_str = []
    y_pred_str = []
    
    # For numeric metrics like ROC-AUC (REAL=1, MORPH=0)
    y_true_numeric = []
    y_scores = []

    print("\n--- Evaluating MORPHED images ---")
    for img_path in morph_images:
        try:
            print(f"\nProcessing: {os.path.basename(img_path)}")
            # Suppressing stdout here temporarily might be better to avoid a polluted console,
            # but since Research Logs were previously requested, we will leave them active.
            result, score = predict_image(img_path)
            y_true_str.append("MORPH")
            y_true_numeric.append(0)
            
            pred_label = "REAL" if "REAL" in result else "MORPH"
            y_pred_str.append(pred_label)
            y_scores.append(score)
        except Exception as e:
            print(f"Skipping {os.path.basename(img_path)} due to error: {e}")

    print("\n--- Evaluating REAL images ---")
    for img_path in real_images:
        try:
            print(f"\nProcessing: {os.path.basename(img_path)}")
            result, score = predict_image(img_path)
            y_true_str.append("REAL")
            y_true_numeric.append(1)
            
            pred_label = "REAL" if "REAL" in result else "MORPH"
            y_pred_str.append(pred_label)
            y_scores.append(score)
        except Exception as e:
            print(f"Skipping {os.path.basename(img_path)} due to error: {e}")

    print("\n" + "="*80)
    print("COMPREHENSIVE EVALUATION RESULTS (FOR RESEARCH PAPER)")
    print("="*80)
    
    if len(y_true_str) == 0:
        print("No images were successfully evaluated.")
        return

    labels = ["REAL", "MORPH"]
    cm = confusion_matrix(y_true_str, y_pred_str, labels=labels)
    
    # Parse confusion matrix logically
    tp_real = cm[0, 0] # Actual REAL, Predicted REAL 
    fn_real = cm[0, 1] # Actual REAL, Predicted MORPH
    fp_real = cm[1, 0] # Actual MORPH, Predicted REAL
    tn_real = cm[1, 1] # Actual MORPH, Predicted MORPH

    total_real = tp_real + fn_real
    total_morph = tn_real + fp_real
    
    correct_real = tp_real
    correct_morph = tn_real
    
    # Core Metrics
    acc_real = correct_real / total_real if total_real > 0 else 0
    acc_morph = correct_morph / total_morph if total_morph > 0 else 0
    acc_combined = (correct_real + correct_morph) / (total_real + total_morph)
    
    # Advanced Metrics
    try:
        roc_auc = roc_auc_score(y_true_numeric, y_scores)
    except Exception:
        roc_auc = float('nan')
        
    y_pred_numeric = [1 if p == "REAL" else 0 for p in y_pred_str]
    mcc = matthews_corrcoef(y_true_numeric, y_pred_numeric)

    print(f"\n1. Detection Results (Correct Classifications):")
    print(f"- Out of {total_morph} MORPHED faces exactly {correct_morph} were detected correctly.")
    print(f"- Out of {total_real} REAL faces exactly {correct_real} were detected correctly.")
    
    print(f"\n2. Accuracies:")
    print(f"- Individual Accuracy (MORPHED faces): {acc_morph:.2%} (TNR/Specificity)")
    print(f"- Individual Accuracy (REAL faces):    {acc_real:.2%} (TPR/Sensitivity)")
    print(f"- Combined Total Accuracy:             {acc_combined:.2%}")

    print(f"\n3. Advanced Statistical Metrics:")
    print(f"- ROC-AUC (Area Under Curve):          {roc_auc:.4f}")
    print(f"- Matthews Correlation Coefficient:    {mcc:.4f}")
    print(f"- False Positive Rate (FPR):           {fp_real/total_morph if total_morph > 0 else 0:.4f}")
    print(f"- False Negative Rate (FNR):           {fn_real/total_real if total_real > 0 else 0:.4f}")

    print("\n4. Classification Report (Precision, Recall, F1-Score):")
    print(classification_report(y_true_str, y_pred_str, labels=labels, zero_division=0))

    print("5. Confusion Matrix:")
    print(f"                 Predicted REAL | Predicted MORPH")
    print(f"Actual REAL    | {cm[0,0]:<14} | {cm[0,1]}")
    print(f"Actual MORPH   | {cm[1,0]:<14} | {cm[1,1]}\n")

    # --- GENERATING CHARTS FOR RESEARCH PAPER ---
    try:
        import matplotlib.pyplot as plt
        import seaborn as sns
        from sklearn.metrics import roc_curve, precision_recall_curve
        
        plots_dir = os.path.join(test_dir, "plots")
        os.makedirs(plots_dir, exist_ok=True)

        # 1. Confusion Matrix Heatmap
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
        plt.title('Face Morphing Detection - Confusion Matrix')
        plt.xlabel('Predicted Label')
        plt.ylabel('True Label')
        plt.tight_layout()
        plt.savefig(os.path.join(plots_dir, "confusion_matrix.png"), dpi=300, bbox_inches='tight')
        plt.close()

        # 2. ROC & Precision-Recall Curves
        if len(y_true_numeric) > 0 and not np.isnan(roc_auc):
            fpr, tpr, _ = roc_curve(y_true_numeric, y_scores)
            plt.figure(figsize=(6, 5))
            plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
            plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate')
            plt.ylabel('True Positive Rate')
            plt.title('Receiver Operating Characteristic (ROC)')
            plt.legend(loc="lower right")
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, "roc_curve.png"), dpi=300, bbox_inches='tight')
            plt.close()

            precision, recall, _ = precision_recall_curve(y_true_numeric, y_scores)
            plt.figure(figsize=(6, 5))
            plt.plot(recall, precision, color='blue', lw=2)
            plt.xlabel('Recall (Sensitivity)')
            plt.ylabel('Precision')
            plt.title('Precision-Recall Curve')
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(os.path.join(plots_dir, "precision_recall_curve.png"), dpi=300, bbox_inches='tight')
            plt.close()
            
        print(f"\n[RESEARCH PAPER] Visual charts successfully generated in: {plots_dir}")
        print(" - confusion_matrix.png (Heatmap)")
        print(" - roc_curve.png (ROC Curve & AUC)")
        print(" - precision_recall_curve.png (PR Curve)")
    except ImportError:
        print("\nNote: matplotlib or seaborn is not installed, so charts could not be generated.")
        print("Run 'pip install matplotlib seaborn' and rerun the script to get charts.")

if __name__ == "__main__":
    main()
