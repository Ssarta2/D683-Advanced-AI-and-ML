import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def execute_preprocessing_pipeline(input_path, output_path):
    print(f"[PREPROCESS] Reading clinical dataset from: {input_path}")
    df = pd.read_csv(input_path)
    
    # Standardize missing elements to NumPy NaN representation
    df.replace('?', np.nan, inplace=True)
    
    # 1. Structural Dimensionality Pruning (Drop features missing > 40% of records)
    columns_to_drop = ['Weight', 'Payer_Code', 'Medical_Specialty']
    df.drop(columns=[col for col in columns_to_drop if col in df.columns], inplace=True, errors='ignore')
    
    # 2. Impute Demographic Categoricals using statistical column mode
    if 'Race' in df.columns:
        df['Race'] = df['Race'].fillna(df['Race'].mode()[0])
        
    # 3. Categorical-to-Numerical Bracket Mapping (Converting strings to ordinal values)
    age_bins = {'[0-10)': 5, '[10-20)': 15, '[20-30)': 25, '[30-40)': 35, '[40-50)': 45,
                '[50-60)': 55, '[60-70)': 65, '[70-80)': 75, '[80-90)': 85, '[90-100)': 95}
    if 'Age' in df.columns:
        df['age_numeric'] = df['Age'].map(age_bins)
        df.drop(columns=['Age'], inplace=True)
        
    # 4. Target Label Collapsing into Binary Class Vector (1 = Readmitted within 30 days)
    if 'Readmitted' in df.columns:
        df['readmitted_binary'] = df['Readmitted'].apply(lambda x: 1 if str(x).strip() == '<30' else 0)
        df.drop(columns=['Readmitted'], inplace=True)
        
    # 5. One-Hot Vectorization for Nominal Features to block artificial numerical ranking
    nominal_features = ['Race', 'Gender', 'Change', 'DiabetesMed']
    nominal_features = [col for col in nominal_features if col in df.columns]
    df_encoded = pd.get_dummies(df[nominal_features], drop_first=True)
    
    # 6. High-Variance Feature Standardization via Standard Scaling (Z-Score)
    continuous_features = ['Time_In_Hospital', 'Num_Lab_Procedures', 'Num_Procedures', 
                           'Num_Medications', 'Number_Outpatient', 'Number_Emergency', 
                           'Number_Inpatient', 'Number_Diagnoses', 'age_numeric']
    continuous_features = [col for col in continuous_features if col in df.columns]
    
    scaler = StandardScaler()
    scaled_array = scaler.fit_transform(df[continuous_features])
    df_scaled = pd.DataFrame(scaled_array, columns=continuous_features)
    
    # Reassemble scaled attributes, dummy columns, and binary targets into a final matrix
    final_processed_dataset = pd.concat([df_scaled, df_encoded, df['readmitted_binary']], axis=1)
    
    # Export cleanly to repository database tracking partition
    final_processed_dataset.to_csv(output_path, index=False)
    print(f"[PREPROCESS] Complete. Preprocessed output successfully written to: {output_path}")

if __name__ == '__main__':
    execute_preprocessing_pipeline('data/diabetic_data.csv', 'data/processed_diabetic_data.csv')
