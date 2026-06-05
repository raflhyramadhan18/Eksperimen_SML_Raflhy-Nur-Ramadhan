import pandas as pd
import os
import mlflow
from sklearn.preprocessing import StandardScaler

def load_data(file_path):
    return pd.read_csv(file_path)

def preprocess_data(df):
    # 1. Menangani Tipe Data dan Missing Values
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df['TotalCharges'].fillna(df['TotalCharges'].median(), inplace=True)
    
    # 2. Menghapus Kolom Tidak Relevan
    if 'customerID' in df.columns:
        df.drop('customerID', axis=1, inplace=True)
        
    # 3. Binning Fitur 'tenure'
    if 'tenure' in df.columns:
        bins = [0, 12, 24, 36, 48, 60, 75]
        labels = ['0-1 Tahun', '1-2 Tahun', '2-3 Tahun', '3-4 Tahun', '4-5 Tahun', 'Lebih dari 5 Tahun']
        # Menerapkan cut dan menyimpannya di kolom baru
        df['tenure_group'] = pd.cut(df['tenure'], bins=bins, labels=labels, right=True)
        # Menghapus kolom tenure asli
        df.drop('tenure', axis=1, inplace=True)
        
    # 4. Encoding Data Kategorikal
    # Encoding target Churn menjadi numerik
    if 'Churn' in df.columns:
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
        
    # One-Hot Encoding untuk fitur kategorikal lainnya 
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # 5. Standarisasi Fitur Numerik
    num_cols = ['MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])
    
    return df

def save_data(df, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)

if __name__ == "__main__":
    # Menentukan path yang menyesuaikan dengan GitHub Actions
    RAW_PATH = "telco_raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
    PROCESSED_PATH = "preprocessing/telco_preprocessing/telco_preprocessed.csv"
    
    # Memastikan eksekusi berjalan tanpa error jika direktori tidak ada saat testing lokal
    if not os.path.exists(RAW_PATH):
        # Fallback jika dijalankan dari dalam folder preprocessing
        RAW_PATH = "../telco_raw/WA_Fn-UseC_-Telco-Customer-Churn.csv"
        PROCESSED_PATH = "telco_preprocessing/telco_preprocessed.csv"
    
    mlflow.set_experiment("Telco_Preprocessing_Experiment")
    
    with mlflow.start_run(run_name="Automated_Preprocessing_With_Binning"):
        print("Memuat data mentah...")
        data = load_data(RAW_PATH)
        mlflow.log_param("raw_row_count", len(data))
        
        print("Mengeksekusi pipeline preprocessing (termasuk Binning)...")
        cleaned_data = preprocess_data(data)
        
        # Log jumlah fitur baru yang dihasilkan setelah One-Hot Encoding
        mlflow.log_param("processed_row_count", len(cleaned_data))
        mlflow.log_param("processed_feature_count", len(cleaned_data.columns))
        
        print("Menyimpan hasil dataset...")
        save_data(cleaned_data, PROCESSED_PATH)
        
        mlflow.log_artifact(PROCESSED_PATH)
        
        print(f"Selesai! Data siap digunakan dan tersimpan di {PROCESSED_PATH}")