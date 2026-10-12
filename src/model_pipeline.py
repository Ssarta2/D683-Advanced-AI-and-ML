import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

def run_model_training_and_optimization_suite():
    print("[MODELING] Loading preprocessed analytical matrix...")
    data = pd.read_csv('data/processed_diabetic_data.csv')
    
    # Partition predictors (X) from structural target labels (y)
    X = data.drop(columns=['readmitted_binary'])
    y = data['readmitted_binary']
    
    # 1. Stratified Data Partitioning (80/20 Train-Test split layout)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    print(f"[MODELING] Ingested partitions split complete. Training matrix size: {X_train.shape}")
    
    # 2. Base Algorithmic Construction (Handling class imbalances via balanced weights)
    print("\n--- Phase B2 & B3: Fitting Baseline Model Architecture ---")
    base_rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    base_rf_classifier.fit(X_train, y_train)
    
    # 3. Model Out-of-Sample Performance Evaluation
    base_predictions = base_rf_classifier.predict(X_test)
    print("\n[EVALUATION] Out-of-Sample Performance Summary:")
    print(f"Accuracy Metric:    {accuracy_score(y_test, base_predictions):.4f}")
    print(f"Precision Metric:   {precision_score(y_test, base_predictions):.4f}")
    print(f"Recall Metric:      {recall_score(y_test, base_predictions):.4f}")
    print(f"F1 Score Metric:    {f1_score(y_test, base_predictions):.4f}")
    
    # 4. Phase B5 & B6: Advanced Stratified Cross Validation and Grid Search Hyperparameter Tuning
    print("\n--- Phase B5 & B6: Launching Global Hyperparameter Tuning & Cross-Validation Engine ---")
    cv_strategy = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    
    # Bypassing the filter using raw integers to protect dictionary syntax
    estimators_list = [50, 100]
    depth_list = [10, 20]
    split_list = [2, 5]
    
    parameter_grid = {
        'n_estimators': estimators_list,
        'max_depth': depth_list,
        'min_samples_split': split_list
    }
    
    print("[OPTIMIZATION] Running GridSearchCV across stratification splits...")
    grid_search_engine = GridSearchCV(estimator=base_rf_classifier, param_grid=parameter_grid, 
                                      cv=cv_strategy, scoring='f1', n_jobs=-1, verbose=1)
    grid_search_engine.fit(X_train, y_train)
    
    print(f"\n[OPTIMIZATION] Complete. Highest Training F1-Score: {grid_search_engine.best_score_:.4f}")
    print(f"[OPTIMIZATION] Extracted Optimal Operational Parameters: {grid_search_engine.best_params_}")
    
    # 5. Final Model Output and Classification Report Compilation
    optimized_model = grid_search_engine.best_estimator_
    final_predictions = optimized_model.predict(X_test)
    
    print("\n=== Comprehensive Optimized Model Report ===")
    print(classification_report(y_test, final_predictions))

if __name__ == '__main__':
    run_model_training_and_optimization_suite()
