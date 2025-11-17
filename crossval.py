import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
import statsmodels.api as sm


# ===========================
# 1. Ambil dataset
# ===========================
# Pastikan data.xlsx ada di lokasi yang benar
try:
    xls = pd.ExcelFile("data.xlsx")
    print("Sheet yang tersedia:", xls.sheet_names)
    df = pd.read_excel("data.xlsx", sheet_name="Sheet2")
except FileNotFoundError:
    print("ERROR: File 'data.xlsx' tidak ditemukan. Pastikan nama dan lokasi file sudah benar.")
    exit()

# ===========================

# konversi Inf ke NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Tentukan semua kolom yang akan digunakan dalam SEMUA model dan target
all_cols = ["Y_energy_kWh", "X1_income_juta", "X2_area_m2", "X3_occupants", "X4_apartment_1_yes"]

# HAPUS semua baris yang memiliki nilai NaN di salah satu kolom yang relevan
df_cleaned = df.dropna(subset=all_cols)

# Pastikan Y dan X menggunakan DataFrame yang sudah dibersihkan
y = df_cleaned["Y_energy_kWh"]
features = {
    "Model_1": ["X1_income_juta"],
    "Model_2": ["X1_income_juta", "X2_area_m2"],
    "Model_3": ["X1_income_juta", "X2_area_m2", "X3_occupants"],
    "Model_4": ["X1_income_juta", "X2_area_m2", "X3_occupants", "X4_apartment_1_yes"]
}

# ===========================
# 2. K-Fold setup
# ===========================
k = 5
kf = KFold(n_splits=k, shuffle=True, random_state=42)

# ===========================
# 3. Cross validation untuk tiap model
# ===========================
cv_results = {}

for model_name, cols in features.items():
    mse_list = []

    # Pastikan X mengambil dari data yang sudah dibersihkan (df_cleaned)
    X = df_cleaned[cols]

    # Cek untuk menghindari error jika X kosong setelah cleaning
    if X.empty:
        print(f"Model {model_name}: Data kosong setelah cleaning. Melewati.")
        continue

    for train_idx, test_idx in kf.split(X):
        # sm.add_constant() DILAKUKAN di dalam loop CV
        X_train = sm.add_constant(X.iloc[train_idx])
        X_test  = sm.add_constant(X.iloc[test_idx])
        y_train = y.iloc[train_idx]
        y_test  = y.iloc[test_idx]

        # Fit model OLS
        model = sm.OLS(y_train, X_train).fit()

        # Prediksi
        y_pred = model.predict(X_test)

        # Hitung MSE
        mse = mean_squared_error(y_test, y_pred)
        mse_list.append(mse)

    # Simpan hasil rata-rata dan standard deviasi
    cv_results[model_name] = {
        "MSE per fold": mse_list,
        "Mean MSE": np.mean(mse_list),
        "Std MSE": np.std(mse_list)
    }

# ===========================
# 5. Tampilkan hasil
# ===========================
print("\n=================================================")
print("HASIL CROSS-VALIDATION (K=5)")
print("=================================================")
for m in cv_results:
    print(f"\n=== {m} ===")
    print(f"Mean MSE     : {cv_results[m]['Mean MSE']:.4f}")
    print(f"Std MSE      : ± {cv_results[m]['Std MSE']:.4f}")
    # print("MSE per fold :", [f"{mse:.4f}" for mse in cv_results[m]["MSE per fold"]])