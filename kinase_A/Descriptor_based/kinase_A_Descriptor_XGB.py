import pandas as pd
import os
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV
from xgboost import XGBClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score
import joblib

# === CONFIGURATION ===
input_folder = r'E:\AK\28_08_2025\2_AK_Github\kinase_A\Descriptor_based'
# 1. New output folder to avoid overwriting previous results
output_dir = os.path.join(input_folder, 'XGB_Final_Model_Regularized')
os.makedirs(output_dir, exist_ok=True)

# === FILES TO PROCESS ===
target_files = [
    'CDK_KinA_Selected_Features_Dataset.xlsx',
    'Mordred_KinA_Selected_Features_Dataset.xlsx',
    'RDKit_KinA_Selected_Features_Dataset.xlsx'
]

for filename in target_files:
    if 'CDK_KinA_Selected_Features_Dataset' not in filename:
        continue
    file_path = os.path.join(input_folder, filename)
    print(f"\n{'='*20}\n📄 Processing {filename} with Regularized XGBoost\n{'='*20}")

    # === STEP 0: READ DATA ===
    df = pd.read_excel(file_path)
    X = df.drop(['SMILES','Activity'], axis=1)
    y = df['Activity']

    # === STEP 1: THE GREAT DIVIDE (Train/Test Split) ===
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Data split: {len(X_train)} training samples, {len(X_test)} test samples.")

    # === STEP 2: HYPERPARAMETER TUNING WITH STRONGER REGULARIZATION ===
    model_base = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
    
    # 2. UPDATED PARAMETER GRID TO COMBAT OVERFITTING
    # This grid forces simpler models to be tested.
    param_grid = {
        'n_estimators': [100, 200],
        'max_depth': [3, 4, 5],             # Force shallower, less complex trees.
        'learning_rate': [0.05, 0.1],
        'subsample': [0.7, 0.8],
        'colsample_bytree': [0.7, 0.8],
        'gamma': [0, 0.1, 0.25],            # Regularization: minimum loss reduction to split.
        'reg_alpha': [0, 0.001, 0.005]       # L1 Regularization on weights.
    }
    
    grid_search = GridSearchCV(
        estimator=model_base, param_grid=param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=1
    )

    print("\n🚀 Starting REGULARIZED XGBoost hyperparameter tuning...")
    grid_search.fit(X_train, y_train)
    
    # === STEP 3: GET THE FINAL, BEST MODEL ===
    final_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    print(f"\n🏆 Tuning Complete. Best REGULARIZED XGBoost parameters found: {best_params}")
    print(f"   Best cross-validated ROC AUC score was: {grid_search.best_score_:.4f}")

    # === STEP 4: FINAL EVALUATION & DIAGNOSIS ===
    print("\n🔬 Evaluating final regularized XGBoost model on both Test and Train sets...")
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


    # Stratified 5 fold cross validation 
    print("\n📊 Performing stratified 5-fold cross-validation with per-fold metrics...")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model = XGBClassifier(random_state=42, use_label_encoder=False, eval_metric='logloss')
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]

        fold_metrics.append({
            "Fold": fold,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Sensitivity": recall_score(y_test, y_pred, pos_label=1),
            "Specificity": recall_score(y_test, y_pred, pos_label=0),
            "ROC AUC": roc_auc_score(y_test, y_proba),
            "F1-Score": f1_score(y_test, y_pred, pos_label=1),
            "MCC": matthews_corrcoef(y_test, y_pred)
        })

    # Convert to DataFrame
    cv_results_df = pd.DataFrame(fold_metrics)

    # Add mean row
    mean_row = cv_results_df.drop(columns=["Fold"]).mean().to_dict()
    mean_row["Fold"] = "Mean"
    cv_results_df = pd.concat([cv_results_df, pd.DataFrame([mean_row])], ignore_index=True)

    # Add mean ± std row
    std_row = cv_results_df.drop(columns=["Fold"]).std().to_dict()
    mean_std_row = {col: f"{mean:.4f} ± {std:.4f}" for col, mean, std in zip(mean_row.keys(), mean_row.values(), std_row.values()) if col != "Fold"}
    mean_std_row["Fold"] = "Mean ± Std"
    cv_results_df = pd.concat([cv_results_df, pd.DataFrame([mean_std_row])], ignore_index=True)

    # === SAVE RESULTS ===
    base = os.path.splitext(filename)[0]
    # 3. Updated filenames for new reports
    summary_txt = os.path.join(output_dir, f'{base}_XGB_Regularized_Report.txt')
    summary_excel = os.path.join(output_dir, f'{base}_XGB_Regularized_Report.xlsx')
    model_path = os.path.join(output_dir, f'{base}_XGB_Regularized_Model.pkl')
    
    # --- Write Comprehensive Text Summary ---
    with open(summary_txt, 'w', encoding='utf-8') as f:
        f.write(f"=== Final Model Report (Regularized): XGBoost Classifier ===\n")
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

    # --- Write Organized Excel Summary ---
    with pd.ExcelWriter(summary_excel) as writer:
        summary_df = pd.DataFrame({'Metric': ['ROC AUC', 'Accuracy', 'Precision (Class 1)', 'Recall (Class 1)', 'F1-Score (Class 1)'],'Test Set': [roc_auc_test,report_dict_test['accuracy'],report_dict_test['1']['precision'],report_dict_test['1']['recall'],report_dict_test['1']['f1-score']],'Train Set': [roc_auc_train,report_dict_train['accuracy'],report_dict_train['1']['precision'],report_dict_train['1']['recall'],report_dict_train['1']['f1-score']]})
        summary_df.to_excel(writer, sheet_name="Performance_Comparison", index=False)
        pd.DataFrame(report_dict_test).transpose().to_excel(writer, sheet_name="Test_Classification_Report")
        pd.DataFrame(report_dict_train).transpose().to_excel(writer, sheet_name="Train_Classification_Report")
        pd.DataFrame(conf_matrix_test, columns=["Pred_0", "Pred_1"], index=["True_0", "True_1"]).to_excel(writer, sheet_name="Test_Confusion_Matrix")
        pd.DataFrame(conf_matrix_train, columns=["Pred_0", "Pred_1"], index=["True_0", "True_1"]).to_excel(writer, sheet_name="Train_Confusion_Matrix")
    
    # Save per-fold results to Excel
    with pd.ExcelWriter(summary_excel, mode="a", engine="openpyxl", if_sheet_exists="replace") as writer:
        cv_results_df.to_excel(writer, sheet_name="CV_PerFold_Results", index=False)

    # Save per-fold results to TXT
    with open(summary_txt, "a", encoding="utf-8") as f:
        f.write("\n\n=== Stratified 5-Fold Cross-Validation Per-Fold Results ===\n")
        f.write(cv_results_df.to_string(index=False))
        f.write("\n")
        
    joblib.dump(final_model, model_path)
    print(f"\n✅ Success! Comprehensive REGULARIZED XGBoost report and final model saved for {filename}")
	