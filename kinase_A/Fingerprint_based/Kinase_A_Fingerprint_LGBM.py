import pandas as pd
import os
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV
from lightgbm import LGBMClassifier  # <-- 1. IMPORT LIGHTGBM
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score
import joblib

# === CONFIGURATION ===
input_folder = r'E:\AK\28_08_2025\2_AK_Github\kinase_A\Fingerprint_based'
output_dir = os.path.join(input_folder, 'Asheesh_Kinase_A_Hillul_LGBM_Final_Model')
os.makedirs(output_dir, exist_ok=True)

# === FILES TO PROCESS ===
try:
    target_files = [f for f in os.listdir(input_folder) if f.endswith('.csv')]
    if not target_files:
        print(f"Warning: No .csv files found in the directory: {input_folder}")
except FileNotFoundError:
    print(f"Error: The specified input folder does not exist: {input_folder}")
    target_files = []

for filename in target_files:
    if 'AtomPair_fingerprints_Kinase_A' not in filename:
        continue
    file_path = os.path.join(input_folder, filename)
    print(f"\n{'='*20}\n📄 Processing {filename} with LightGBM\n{'='*20}")

    # === STEP 0: READ DATA ===
    df = pd.read_csv(file_path)
    X = df.drop(['SMILES', 'Activity'], axis=1)
    y = df['Activity']

    # === STEP 1: Train/Test Split ===
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Data split: {len(X_train)} training samples, {len(X_test)} test samples.")

    # === STEP 2: HYPERPARAMETER TUNING ===
    model_base = LGBMClassifier(random_state=42)
    param_grid = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.1, 0.2],
        'num_leaves': [20, 31, 40],
        'max_depth': [5, 10, -1],
        'subsample': [0.7, 0.8, 1.0],
        'colsample_bytree': [0.7, 0.8, 1.0]
    }

    grid_search = GridSearchCV(
        estimator=model_base,
        param_grid=param_grid,
        cv=5,
        scoring='roc_auc',
        n_jobs=-1,
        verbose=1
    )

    print("\n🚀 Starting LightGBM hyperparameter tuning...")
    grid_search.fit(X_train, y_train)

    # === STEP 3: GET THE FINAL, BEST MODEL ===
    final_model = grid_search.best_estimator_
    best_params = grid_search.best_params_

    print(f"\n🏆 Tuning Complete. Best LightGBM parameters found: {best_params}")
    print(f"   Best cross-validated ROC AUC score was: {grid_search.best_score_:.4f}")

    # === STEP 4: FINAL EVALUATION ===
    print("\n🔬 Evaluating final LightGBM model on both Test and Train sets...")
    y_pred_test = final_model.predict(X_test)
    y_proba_test = final_model.predict_proba(X_test)[:, 1]
    report_dict_test = classification_report(y_test, y_pred_test, output_dict=True)
    report_text_test = classification_report(y_test, y_pred_test)
    roc_auc_test = roc_auc_score(y_test, y_proba_test)
    conf_matrix_test = confusion_matrix(y_test, y_pred_test)

    y_pred_train = final_model.predict(X_train)
    y_proba_train = final_model.predict_proba(X_train)[:, 1]
    report_dict_train = classification_report(y_train, y_pred_train, output_dict=True)
    report_text_train = classification_report(y_train, y_pred_train)
    roc_auc_train = roc_auc_score(y_train, y_proba_train)
    conf_matrix_train = confusion_matrix(y_train, y_pred_train)

    # === Stratified 5-Fold Cross Validation ===
    print("\n📊 Performing stratified 5-fold cross-validation with per-fold metrics...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train_fold, X_test_fold = X.iloc[train_idx], X.iloc[test_idx]
        y_train_fold, y_test_fold = y.iloc[train_idx], y.iloc[test_idx]

        model = LGBMClassifier(**best_params, random_state=42)
        model.fit(X_train_fold, y_train_fold)

        y_pred = model.predict(X_test_fold)
        y_proba = model.predict_proba(X_test_fold)[:, 1]

        fold_metrics.append({
            "Fold": fold,
            "Accuracy": accuracy_score(y_test_fold, y_pred),
            "Sensitivity": recall_score(y_test_fold, y_pred, pos_label=1),
            "Specificity": recall_score(y_test_fold, y_pred, pos_label=0),
            "ROC AUC": roc_auc_score(y_test_fold, y_proba),
            "F1-Score": f1_score(y_test_fold, y_pred, pos_label=1),
            "MCC": matthews_corrcoef(y_test_fold, y_pred)
        })

    # Convert to DataFrame
    cv_results_df = pd.DataFrame(fold_metrics)

    # Add mean row
    mean_row = cv_results_df.drop(columns=["Fold"]).mean().to_dict()
    mean_row["Fold"] = "Mean"
    cv_results_df = pd.concat([cv_results_df, pd.DataFrame([mean_row])], ignore_index=True)

    # Add mean ± std row
    std_row = cv_results_df.drop(columns=["Fold"]).std().to_dict()
    mean_std_row = {
        col: f"{mean:.4f} ± {std:.4f}"
        for col, mean, std in zip(mean_row.keys(), mean_row.values(), std_row.values())
        if col != "Fold"
    }
    mean_std_row["Fold"] = "Mean ± Std"
    cv_results_df = pd.concat([cv_results_df, pd.DataFrame([mean_std_row])], ignore_index=True)

    # === SAVE RESULTS ===
    base = os.path.splitext(filename)[0]
    summary_txt = os.path.join(output_dir, f'{base}_LGBM_Final_Report.txt')
    summary_excel = os.path.join(output_dir, f'{base}_LGBM_Final_Report.xlsx')
    model_path = os.path.join(output_dir, f'{base}_LGBM_Final_Model.pkl')

    with open(summary_txt, 'w', encoding='utf-8') as f:
        f.write(f"=== Final Model Report: LightGBM Classifier ===\n")
        f.write(f"📁 Source File: {filename}\n")
        f.write(f"📅 Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"--- Best Hyperparameters Found ---\n{best_params}\n\n")
        f.write("--- Model Performance Summary ---\n")
        f.write(f"ROC AUC Score (Test Set):  {roc_auc_test:.4f}\n")
        f.write(f"ROC AUC Score (Train Set): {roc_auc_train:.4f}\n\n")
        f.write("="*20 + " Test Set Performance (Unseen Data) " + "="*20 + "\n")
        f.write("Classification Report:\n" + report_text_test + "\n")
        f.write("Confusion Matrix:\n" + str(conf_matrix_test) + "\n\n")
        f.write("="*15 + " Training Set Performance (For Diagnosis) " + "="*15 + "\n")
        f.write("Classification Report:\n" + report_text_train + "\n")
        f.write("Confusion Matrix:\n" + str(conf_matrix_train) + "\n")

    # Save per-fold results to Excel
    with pd.ExcelWriter(summary_excel, mode="w", engine="openpyxl") as writer:
        cv_results_df.to_excel(writer, sheet_name="CV_PerFold_Results", index=False)

    # Save per-fold results to TXT
    with open(summary_txt, "a", encoding="utf-8") as f:
        f.write("\n\n=== Stratified 5-Fold Cross-Validation Per-Fold Results ===\n")
        f.write(cv_results_df.to_string(index=False))
        f.write("\n")

    joblib.dump(final_model, model_path)
    print(f"\n✅ Success! Comprehensive LightGBM report and final model saved for {filename}")

print("\n\nAll CSV files processed with LightGBM")
