# audit_awal_model.py

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
import seaborn as sns

# 1. Missing Values (Sudah ada)
def cek_missing_values(df):
    print("\n📛 Missing Values:")
    missing = df.isnull().sum()
    for col in missing[missing > 0].index:
        print(f"⚠️  {col}: {missing[col]} nilai kosong")
        print(f"💡 Saran: df['{col}'].fillna(nilai) atau df.dropna(subset=['{col}'])")

# 2. Duplikasi Baris (Sudah ada)
def cek_duplikasi(df):
    total = df.duplicated().sum()
    print(f"\n🧾 Duplikat: {total} baris")
    if total > 0:
        print(f"💡 Saran: df.drop_duplicates(inplace=True)")

# 3. Format Datetime Tidak Konsisten (Sudah ada)
def cek_format_datetime(df):
    print("\n📅 Format Datetime:")
    for col in df.columns:
        if 'date' in col.lower() or 'time' in col.lower():
            try:
                df[col] = pd.to_datetime(df[col], errors='coerce')
                error = df[col].isnull().sum()
                if error > 0:
                    print(f"⚠️  {col}: {error} gagal parsing")
                    print(f"💡 Saran: df['{col}'] = pd.to_datetime(df['{col}'], errors='coerce')")
                else:
                    print(f"✅ {col} berhasil diparse")
            except:
                print(f"❌ {col}: format tidak konsisten")

# 4. Missing Values Tersembunyi (Sudah ada)
def cek_missing_tersembunyi(df):
    print("\n🙈 Missing Tersembunyi:")
    hidden = ['NA', 'na', '?', 'unknown', '', ' ']
    for col in df.select_dtypes('object'):
        if df[col].isin(hidden).any():
            print(f"⚠️  {col}: ada nilai placeholder tersembunyi")
            print(f"💡 Saran: df['{col}'].replace({hidden}, np.nan, inplace=True)")

# 5. Kolom Numerik sebagai Object (Sudah ada)
def cek_tipe_data(df):
    print("\n🔍 Tipe Data Tidak Sesuai:")
    for col in df.select_dtypes('object'):
        try:
            df[col].astype(float)
            print(f"⚠️  {col} seharusnya numerik")
            print(f"💡 Saran: df['{col}'] = df['{col}'].astype(float)")
        except:
            pass

# 6. Format Angka Mengandung Simbol (Sudah ada)
def cek_format_angka(df):
    print("\n💲 Format Angka Bermasalah:")
    simbol = ['Rp', '$', ',', '%']
    for col in df.select_dtypes('object'):
        if df[col].dropna().astype(str).str.contains('|'.join(simbol)).any():
            print(f"⚠️  {col} mengandung simbol → parsing error")
            print(f"💡 Saran: df['{col}'] = df['{col}'].replace('[^\d.]', '', regex=True).astype(float)")

# 7. Boolean sebagai String (Sudah ada)
def cek_boolean_string(df):
    print("\n🔘 Boolean String:")
    for col in df.select_dtypes('object'):
        vals = set(df[col].dropna().unique())
        if vals <= {'True', 'False', 'true', 'false'}:
            print(f"⚠️  {col} bertipe string tapi boolean")
            print(f"💡 Saran: df['{col}'] = df['{col}'].map({{'True': True, 'False': False}})")

# 8. Outlier Berdasarkan IQR (Sudah ada)
def cek_outlier(df):
    print("\n📈 Outlier IQR:")
    for col in df.select_dtypes('number'):
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lo = q1 - 1.5 * iqr
        hi = q3 + 1.5 * iqr
        outlier_count = ((df[col] < lo) | (df[col] > hi)).sum()
        if outlier_count > 0:
            print(f"⚠️  {col}: {outlier_count} outlier")
            print(f"💡 Saran: transformasi log atau df['{col}'] = df['{col}'].clip(lower, upper)")

# 9. String Kotor (Spasi dan Casing) (Sudah ada)
def cek_str_kotor(df):
    print("\n🔠 String Kotor:")
    for col in df.select_dtypes('object'):
        sample = df[col].dropna().astype(str).sample(min(5, len(df)))
        if any(x != x.strip() or x != x.lower() for x in sample):
            print(f"⚠️  {col}: label tidak seragam")
            print(f"💡 Saran: df['{col}'] = df['{col}'].str.lower().str.strip()")

# 10. Skala Fitur Tidak Seragam (Sudah ada)
def cek_skala_fitur(df):
    print("\n⚖️ Skala Fitur:")
    stats = df.describe().T
    for col in stats.index:
        if stats.loc[col, 'max'] > 1e3:
            print(f"⚠️  {col}: skala besar ({stats.loc[col, 'max']:.2f})")
            print(f"💡 Saran: df['{col}'] = StandardScaler().fit_transform(...)")

# 11. Multikolinearitas (Sudah ada)
def cek_korelasi_tinggi(df):
    print("\n📎 Korelasi Tinggi:")
    num = df.select_dtypes('number')
    corr = num.corr().abs()
    for i in corr.columns:
        for j in corr.columns:
            if i != j and corr.loc[i, j] > 0.95:
                print(f"⚠️  {i} dan {j} > 0.95")
                print("💡 Saran: drop salah satu fitur")

# 12. Variansi Rendah (Sudah ada)
def cek_variansi_rendah(df):
    print("\n🧯 Variansi Rendah:")
    for col in df.select_dtypes('number'):
        if df[col].std() < 0.001:
            print(f"⚠️  {col}: variansi sangat kecil")
            print("💡 Saran: drop fitur konstan")

# 13. Data Imbalance (Sudah ada)
def cek_imbalansi(df, target):
    print("\n⚖️ Distribusi Target:")
    distribusi = df[target].value_counts(normalize=True)
    for label, pct in distribusi.items():
        print(f"🔹 {label}: {pct:.2%}")
    if distribusi.min() < 0.1:
        print("⚠️  Data imbalance")
        print("💡 Saran: SMOTE, oversampling, stratified split")

# 14. Kategori Langka (Sudah ada)
def cek_kategori_langka(df):
    print("\n🧬 Kategori Langka:")
    for col in df.select_dtypes('object'):
        freq = df[col].value_counts()
        rare = freq[freq < 5]
        if not rare.empty:
            print(f"⚠️  {col}: kategori jarang → {list(rare.index)}")
            print(f"💡 Saran: df['{col}'].replace({list(rare.index)}, 'Other')")

# 15. Zona Waktu Tidak Seragam (Sudah ada)
def cek_timezone(df):
    print("\n🕒 Zona Waktu:")
    for col in df.columns:
        if 'date' in col.lower() or 'time' in col.lower():
            if hasattr(df[col].dt, 'tz'):
                print(f"⚠️  {col} punya timezone → {df[col].dt.tz}")
                print(f"💡 Saran: df['{col}'] = df['{col}'].dt.tz_convert('UTC')")

# 16. Nilai Negatif Tidak Logis (Sudah ada)
def cek_negatif(df):
    print("\n📉 Nilai Negatif:")
    for col in df.select_dtypes('number'):
        if df[col].min() < 0:
            print(f"⚠️  {col}: nilai negatif terdeteksi")
            print(f"💡 Saran: df['{col}'] = df['{col}'].clip(lower=0)")

# 17. Kolom ID (Sudah ada)
def cek_kolom_id(df):
    print("\n🆔 Kolom ID:")
    for col in df.columns:
        if df[col].nunique() == len(df):
            print(f"⚠️  {col} tampaknya ID unik")
            print("💡 Saran: drop kolom ID → tidak berguna untuk prediksi")

# 18. Encoding Tidak Sesuai
def cek_encoding_kategorikal(df):
    print("\n🔢 Encoding Kategorikal:")
    for col in df.select_dtypes('object'):
        unique_vals = df[col].nunique()
        if unique_vals > 2 and unique_vals < 10:
            print(f"⚠️  {col}: kemungkinan ordinal atau nominal ({unique_vals} kategori)")
            print(f"💡 Saran: LabelEncoder untuk ordinal, OneHotEncoder untuk nominal")
        elif unique_vals >= 10:
            print(f"⚠️  {col}: terlalu banyak kategori ({unique_vals})")
            print(f"💡 Saran: Pertimbangkan pengelompokan atau feature hashing")

# 19. Distribusi Skewed
def cek_skewness(df):
    print("\n📊 Distribusi Skewed:")
    for col in df.select_dtypes('number'):
        skew = df[col].skew()
        if abs(skew) > 1:
            print(f"⚠️  {col}: distribusi skewed ({skew:.2f})")
            print(f"💡 Saran: transformasi log atau power: np.log1p(df['{col}'])")

# 20. Kolom Non-Predictive
def cek_non_predictive(df):
    print("\n🚫 Kolom Non-Predictive:")
    for col in df.columns:
        if df[col].nunique() == 1:
            print(f"⚠️  {col}: nilai konstan")
            print(f"💡 Saran: df.drop(columns=['{col}'], inplace=True)")

# 21. Zero vs Null
def cek_zero_vs_null(df):
    print("\n🔄 Zero vs Null:")
    for col in df.select_dtypes('number'):
        zeros = (df[col] == 0).sum()
        nulls = df[col].isna().sum()
        if zeros > 0:
            print(f"⚠️  {col}: {zeros} nilai nol, {nulls} nilai null")
            print(f"💡 Saran: cek apakah nol adalah placeholder, df['{col}_is_zero'] = df['{col}'] == 0")

# 22. Index Duplikat
def cek_index_duplikat(df):
    print("\n🔢 Index Duplikat:")
    duplicates = df.index.duplicated().sum()
    if duplicates > 0:
        print(f"⚠️  {duplicates} index duplikat")
        print(f"💡 Saran: df.reset_index(drop=True) atau df.loc[~df.index.duplicated()]")

# 23. Data Dinamis dari API
def cek_struktur_dinamis(df, expected_cols):
    print("\n🌐 Struktur Data Dinamis:")
    missing_cols = [col for col in expected_cols if col not in df.columns]
    extra_cols = [col for col in df.columns if col not in expected_cols]
    if missing_cols:
        print(f"⚠️  Kolom hilang: {missing_cols}")
        print(f"💡 Saran: df['missing_col'] = np.nan")
    if extra_cols:
        print(f"⚠️  Kolom tambahan: {extra_cols}")
        print(f"💡 Saran: df.drop(columns={extra_cols}, inplace=True)")

# 24. Kategori Baru di Test
def cek_kategori_baru(train, test, cols):
    print("\n🆕 Kategori Baru di Test:")
    for col in cols:
        train_cats = set(train[col].unique())
        test_cats = set(test[col].unique())
        new_cats = test_cats - train_cats
        if new_cats:
            print(f"⚠️  {col}: kategori baru di test → {new_cats}")
            print(f"💡 Saran: test['{col}'] = test['{col}'].where(test['{col}'].isin(train['{col}']), 'unknown')")

# 25. Data Leakage
def cek_data_leakage(df, target):
    print("\n🔍 Data Leakage:")
    num_cols = df.select_dtypes('number').columns
    for col in num_cols:
        correlation = df[col].corr(df[target])
        if abs(correlation) > 0.9:
            print(f"⚠️  {col}: korelasi tinggi dengan target ({correlation:.2f})")
            print(f"💡 Saran: cek apakah {col} mengandung info target")

# 26. Target Leakage
def cek_target_leakage(df):
    print("\n🛑 Target Leakage:")
    future_cols = [col for col in df.columns if 'future' in col.lower() or 'post' in col.lower()]
    if future_cols:
        print(f"⚠️  Kolom berpotensi leakage: {future_cols}")
        print(f"💡 Saran: df.drop(columns={future_cols}, inplace=True)")

# Fungsi Utama untuk Audit
def audit_data(df, target=None, test=None, expected_cols=None):
    print("🔍 Mulai Audit Data...")
    cek_missing_values(df)
    cek_duplikasi(df)
    cek_format_datetime(df)
    cek_missing_tersembunyi(df)
    cek_tipe_data(df)
    cek_format_angka(df)
    cek_boolean_string(df)
    cek_outlier(df)
    cek_str_kotor(df)
    cek_skala_fitur(df)
    cek_korelasi_tinggi(df)
    cek_variansi_rendah(df)
    if target:
        cek_imbalansi(df, target)
        cek_data_leakage(df, target)
        cek_target_leakage(df)
    cek_kategori_langka(df)
    cek_timezone(df)
    cek_negatif(df)
    cek_kolom_id(df)
    cek_encoding_kategorikal(df)
    cek_skewness(df)
    cek_non_predictive(df)
    cek_zero_vs_null(df)
    cek_index_duplikat(df)
    if expected_cols:
        cek_struktur_dinamis(df, expected_cols)
    if test is not None:
        cek_kategori_baru(df, test, df.select_dtypes('object').columns)
    print("\n✅ Audit Selesai!")

# Fungsi Penanganan
class DataPreprocessor:
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='mean')
        self.label_encoders = {}
        self.pipeline = None

    def handle_missing_values(self, df):
        print("\n🛠️ Menangani Missing Values...")
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype in ['float64', 'int64']:
                    df[col] = self.imputer.fit_transform(df[[col]])
                else:
                    df[col] = df[col].fillna(df[col].mode()[0])
        return df

    def handle_duplicates(self, df):
        print("\n🛠️ Menangani Duplikasi...")
        return df.drop_duplicates()

    def handle_datetime(self, df):
        print("\n🛠️ Menangani Format Datetime...")
        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                df[col] = pd.to_datetime(df[col], errors='coerce')
        return df

    def handle_hidden_missing(self, df):
        print("\n🛠️ Menangani Missing Tersembunyi...")
        hidden = ['NA', 'na', '?', 'unknown', '', ' ']
        for col in df.select_dtypes('object'):
            df[col] = df[col].replace(hidden, np.nan)
        return df

    def handle_numeric_type(self, df):
        print("\n🛠️ Menangani Tipe Numerik...")
        for col in df.select_dtypes('object'):
            try:
                df[col] = df[col].astype(float)
            except:
                pass
        return df

    def handle_format_numeric(self, df):
        print("\n🛠️ Menangani Format Angka...")
        simbol = ['Rp', '$', ',', '%']
        for col in df.select_dtypes('object'):
            if df[col].dropna().astype(str).str.contains('|'.join(simbol)).any():
                df[col] = df[col].str.replace('[^\d.]', '', regex=True).astype(float, errors='ignore')
        return df

    def handle_boolean_string(self, df):
        print("\n🛠️ Menangani Boolean String...")
        for col in df.select_dtypes('object'):
            vals = set(df[col].dropna().unique())
            if vals <= {'True', 'False', 'true', 'false'}:
                df[col] = df[col].map({'True': True, 'False': False, 'true': True, 'false': False})
        return df

    def handle_outliers(self, df):
        print("\n🛠️ Menangani Outlier...")
        for col in df.select_dtypes('number'):
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lo = q1 - 1.5 * iqr
            hi = q3 + 1.5 * iqr
            df[col] = df[col].clip(lo, hi)
        return df

    def handle_string_kotor(self, df):
        print("\n🛠️ Menangani String Kotor...")
        for col in df.select_dtypes('object'):
            df[col] = df[col].str.lower().str.strip()
        return df

    def handle_feature_scaling(self, df):
        print("\n🛠️ Menangani Skala Fitur...")
        num_cols = df.select_dtypes('number').columns
        df[num_cols] = self.scaler.fit_transform(df[num_cols])
        return df

    def handle_multicollinearity(self, df):
        print("\n🛠️ Menangani Multikolinearitas...")
        num_cols = df.select_dtypes('number').columns
        corr = df[num_cols].corr().abs()
        to_drop = []
        for i in corr.columns:
            for j in corr.columns:
                if i != j and corr.loc[i, j] > 0.95 and i not in to_drop:
                    to_drop.append(j)
        return df.drop(columns=to_drop, errors='ignore')

    def handle_low_variance(self, df):
        print("\n🛠️ Menangani Variansi Rendah...")
        num_cols = df.select_dtypes('number').columns
        selector = VarianceThreshold(threshold=0.001)
        selector.fit(df[num_cols])
        return df[num_cols[selector.get_support()]]

    def handle_imbalance(self, X, y):
        from imblearn.over_sampling import SMOTE
        print("\n🛠️ Menangani Data Imbalance...")
        smote = SMOTE(random_state=42)
        X, y = smote.fit_resample(X, y)
        return X, y

    def handle_rare_categories(self, df):
        print("\n🛠️ Menangani Kategori Langka...")
        for col in df.select_dtypes('object'):
            freq = df[col].value_counts()
            rare = freq[freq < 5].index
            df[col] = df[col].where(~df[col].isin(rare), 'Other')
        return df

    def handle_timezone(self, df):
        print("\n🛠️ Menangani Zona Waktu...")
        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                if hasattr(df[col].dt, 'tz'):
                    df[col] = df[col].dt.tz_convert('UTC')
        return df

    def handle_negative_values(self, df):
        print("\n🛠️ Menangani Nilai Negatif...")
        for col in df.select_dtypes('number'):
            df[col] = df[col].clip(lower=0)
        return df

    def handle_id_columns(self, df):
        print("\n🛠️ Menangani Kolom ID...")
        id_cols = [col for col in df.columns if df[col].nunique() == len(df)]
        return df.drop(columns=id_cols, errors='ignore')

    def handle_categorical_encoding(self, df):
        print("\n🛠️ Menangani Encoding Kategorikal...")
        for col in df.select_dtypes('object'):
            unique_vals = df[col].nunique()
            if unique_vals > 2 and unique_vals < 10:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col])
                self.label_encoders[col] = le
        return df

    def handle_skewness(self, df):
        print("\n🛠️ Menangani Distribusi Skewed...")
        for col in df.select_dtypes('number'):
            if abs(df[col].skew()) > 1 and (df[col] > 0).all():
                df[col] = np.log1p(df[col])
        return df

    def handle_non_predictive(self, df):
        print("\n🛠️ Menangani Kolom Non-Predictive...")
        constant_cols = [col for col in df.columns if df[col].nunique() == 1]
        return df.drop(columns=constant_cols, errors='ignore')

    def handle_zero_vs_null(self, df):
        print("\n🛠️ Menangani Zero vs Null...")
        for col in df.select_dtypes('number'):
            df[f'{col}_is_zero'] = df[col] == 0
            df[f'{col}_is_null'] = df[col].isna()
        return df

    def handle_index_duplicates(self, df):
        print("\n🛠️ Menangani Index Duplikat...")
        return df.loc[~df.index.duplicated()].reset_index(drop=True)

    def handle_dynamic_structure(self, df, expected_cols):
        print("\n🛠️ Menangani Struktur Dinamis...")
        for col in expected_cols:
            if col not in df.columns:
                df[col] = np.nan
        return df[expected_cols]

    def handle_new_categories(self, train, test, cols):
        print("\n🛠️ Menangani Kategori Baru di Test...")
        for col in cols:
            train_cats = set(train[col].unique())
            test[col] = test[col].where(test[col].isin(train_cats), 'unknown')
        return train, test

    def handle_data_leakage(self, df, target):
        print("\n🛠️ Menangani Data Leakage...")
        num_cols = df.select_dtypes('number').columns
        to_drop = []
        for col in num_cols:
            if abs(df[col].corr(df[target])) > 0.9:
                to_drop.append(col)
        return df.drop(columns=to_drop, errors='ignore')

    def handle_target_leakage(self, df):
        print("\n🛠️ Menangani Target Leakage...")
        future_cols = [col for col in df.columns if 'future' in col.lower() or 'post' in col.lower()]
        return df.drop(columns=future_cols, errors='ignore')

    def preprocess(self, df, target=None, test=None, expected_cols=None):
        print("\n🚀 Memulai Preprocessing...")
        df = self.handle_hidden_missing(df)
        df = self.handle_missing_values(df)
        df = self.handle_duplicates(df)
        df = self.handle_datetime(df)
        df = self.handle_numeric_type(df)
        df = self.handle_format_numeric(df)
        df = self.handle_boolean_string(df)
        df = self.handle_outliers(df)
        df = self.handle_string_kotor(df)
        df = self.handle_feature_scaling(df)
        df = self.handle_multicollinearity(df)
        df = self.handle_low_variance(df)
        df = self.handle_rare_categories(df)
        df = self.handle_timezone(df)
        df = self.handle_negative_values(df)
        df = self.handle_id_columns(df)
        df = self.handle_categorical_encoding(df)
        df = self.handle_skewness(df)
        df = self.handle_non_predictive(df)
        df = self.handle_zero_vs_null(df)
        df = self.handle_index_duplicates(df)
        if expected_cols:
            df = self.handle_dynamic_structure(df, expected_cols)
        if target:
            df = self.handle_data_leakage(df, target)
            df = self.handle_target_leakage(df)
        if test is not None:
            train, test = self.handle_new_categories(df, test, df.select_dtypes('object').columns)
            return train, test
        return df

# Contoh penggunaan
if __name__ == "__main__":
    df = pd.read_csv('data.csv')
    preprocessor = DataPreprocessor()
    audit_data(df, target='target', expected_cols=df.columns)
    df_processed = preprocessor.preprocess(df, target='target')
    print("\n✅ Preprocessing Selesai!")