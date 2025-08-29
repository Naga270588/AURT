import pandas as pd
import os
from datetime import datetime
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, recall_score, f1_score, matthews_corrcoef, roc_auc_score
import joblib

# === CONFIGURATION (MODIFIED) ===
# 1. Updated the input folder to your new "Hillul" dataset location
input_folder = r'E:\AK\28_08_2025\2_AK_Github\kinase_B\Fingerprint_based'

# 2. Created a new, descriptive output folder to store these specific results
output_dir = os.path.join(input_folder, 'Asheesh_Kinase_B_ET_Hillul_Final_Models_from_Fingerprints')
os.makedirs(output_dir, exist_ok=True)

# === DYNAMIC FILE DISCOVERY (MODIFIED) ===
# 3. Automatically find all files in the input folder that end with .csv
try:
    target_files = [f for f in os.listdir(input_folder) if f.lower().endswith('.csv')]
    if not target_files:
        print(f"Error: No .csv files found in the directory: {input_folder}")
        exit() # Exit the script if no files are found
    print(f"Found {len(target_files)} CSV files to process: {target_files}")
except FileNotFoundError:
    print(f"Error: The specified input folder does not exist: {input_folder}")
    exit()

# === MAIN PROCESSING LOOP ===
for filename in target_files:
    if 'AtomPair_fingerprints_Kinase_B' not in filename:
        continue
    file_path = os.path.join(input_folder, filename)
    print(f"\n{'='*20}\n📄 Processing: {filename}\n{'='*20}")

    # === STEP 0: READ DATA (MODIFIED) ===
    # 4. Changed from pd.read_excel to pd.read_csv
    df = pd.read_csv(file_path)

    # --- IMPORTANT ASSUMPTION ---
    # The code below assumes your CSV is structured as:
    # [Column 0: Identifier, Column 1 to n-1: Features, Last Column: Target]
    # If your data is different, you must adjust the .iloc[] slicing below.
    # For example, if you have no identifier column: X = df.iloc[:, :-1]
    X = df.drop(['SMILES','Activity'], axis=1)
    y = df['Activity']
    # === STEP 1: THE GREAT DIVIDE (Train/Test Split) ===
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"Data split: {len(X_train)} training samples, {len(X_test)} test samples.")

    # === STEP 2: HYPERPARAMETER TUNING (with Regularization) ===
    model_base = ExtraTreesClassifier(random_state=42)
    
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [5, 8, 10, 15, 20], 
        'min_samples_split': [5, 10, 20],
        'min_samples_leaf': [2, 4, 6, 8],
        'class_weight': ['balanced', None]
    }
    
    grid_search = GridSearchCV(
        estimator=model_base, param_grid=param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=1
    )

    print("\n🚀 Starting REGULARIZED hyperparameter tuning...")
    grid_search.fit(X_train, y_train)
    
    # === STEP 3: GET THE FINAL, BEST MODEL ===
    final_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    
    print(f"\n🏆 Tuning Complete. Best REGULARIZED parameters found: {best_params}")
    print(f"   Best cross-validated ROC AUC score during tuning was: {grid_search.best_score_:.4f}")

    # === STEP 4: FINAL EVALUATION & DIAGNOSIS ===
    print("\n🔬 Evaluating final regularized model on both Test and Train sets...")
    
    # --- Performance on the UNSEEN TEST SET ---
    y_pred_test = final_model.predict(X_test)
    y_proba_test = final_model.predict_proba(X_test)[:, 1]
    
    # Added zero_division=0 to prevent warnings if a class has no predicted samples
    report_dict_test = classification_report(y_test, y_pred_test, output_dict=True, zero_division=0)
    report_text_test = classification_report(y_test, y_pred_test, zero_division=0)
    roc_auc_test = roc_auc_score(y_test, y_proba_test)
    conf_matrix_test = confusion_matrix(y_test, y_pred_test)

    # --- Performance on the TRAINING SET ---
    y_pred_train = final_model.predict(X_train)
    y_proba_train = final_model.predict_proba(X_train)[:, 1]

    report_dict_train = classification_report(y_train, y_pred_train, output_dict=True, zero_division=0)
    report_text_train = classification_report(y_train, y_pred_train, zero_division=0)
    roc_auc_train = roc_auc_score(y_train, y_proba_train)
    conf_matrix_train = confusion_matrix(y_train, y_pred_train)

    # Stratified 5 fold cross validation 
    print("\n📊 Performing stratified 5-fold cross-validation with per-fold metrics...")

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y), 1):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model = ExtraTreesClassifier(random_state=42)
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
    summary_txt = os.path.join(output_dir, f'{base}_Final_Report.txt')
    summary_excel = os.path.join(output_dir, f'{base}_Final_Report.xlsx')
    model_path = os.path.join(output_dir, f'{base}_Final_Model.pkl')
    
    # --- Write Comprehensive Text Summary ---
    with open(summary_txt, 'w', encoding='utf-8') as f:
        f.write(f"=== Final Model Report (Regularized): Extra Trees Classifier ===\n")
        f.write(f"📁 Source File: {filename}\n")
        f.write(f"📅 Report Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"--- Best Hyperparameters Found ---\n{best_params}\n\n")
        
        f.write("--- Model Performance Summary ---\n")
        f.write(f"ROC AUC Score (Test Set):  {roc_auc_test:.4f}  <-- Primary performance measure.\n")
        f.write(f"ROC AUC Score (Train Set): {roc_auc_train:.4f}  <-- Overfitting check.\n\n")
        
        f.write("="*20 + " Test Set Performance (Unseen Data) " + "="*20 + "\n")
        f.write("Classification Report:\n" + report_text_test + "\n")
        f.write("Confusion Matrix:\n" + str(conf_matrix_test) + "\n\n")

        f.write("="*15 + " Training Set Performance (For Diagnosis) " + "="*15 + "\n")
        f.write("Classification Report:\n" + report_text_train + "\n")
        f.write("Confusion Matrix:\n" + str(conf_matrix_train) + "\n")

    # --- Write Organized Excel Summary ---
    with pd.ExcelWriter(summary_excel) as writer:
        # Using .get() for safer dictionary access in case a class is missing in predictions
        summary_df = pd.DataFrame({
            'Metric': ['ROC AUC', 'Accuracy', 'Precision (Class 1)', 'Recall (Class 1)', 'F1-Score (Class 1)'],
            'Test Set': [
                roc_auc_test,
                report_dict_test['accuracy'],
                report_dict_test.get('1', {}).get('precision', 0),
                report_dict_test.get('1', {}).get('recall', 0),
                report_dict_test.get('1', {}).get('f1-score', 0)
            ],
            'Train Set': [
                roc_auc_train,
                report_dict_train['accuracy'],
                report_dict_train.get('1', {}).get('precision', 0),
                report_dict_train.get('1', {}).get('recall', 0),
                report_dict_train.get('1', {}).get('f1-score', 0)
            ]
        })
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
        

    # --- Save the Final Model ---
    joblib.dump(final_model, model_path)
    
    print(f"\n✅ Success! Comprehensive report and final REGULARIZED model saved for {filename}")

print("\n\n🎉 All files processed successfully!")
