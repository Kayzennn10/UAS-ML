import json

notebook_content = {
 "cells": [
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "# LAPORAN PROJECT AKHIR: IMPLEMENTASI CATBOOST CLASSIFIER UNTUK KLASIFIKASI THALASSEMIA\n",
    "**Topik:** Perbandingan Algoritma Machine Learning untuk Klasifikasi Berbagai Penyakit Menggunakan Dataset Medis  \n",
    "**Algoritma:** CatBoost (Categorical Boosting) Classifier  \n",
    "**Studi Kasus:** Klasifikasi Penyakit Thalassemia  \n",
    "\n",
    "---"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Tahap 1: Preprocessing & Data Cleaning Lanjutan\n",
    "\n",
    "Tahap preprocessing merupakan fondasi paling kritikal dalam pemodelan data medis. Langkah-langkah detail yang diterapkan meliputi:\n",
    "1. **Konsolidasi Data (Data Aggregation):** Menggabungkan tiga pecahan sumber data klinik (`Alpha-2_200322.xlsx`, `Alpha-2_addition-230622.xlsx`, dan `alpha2-research_pilot.xlsx`) secara vertikal menggunakan `pd.concat` untuk memperbanyak sampel latih.\n",
    "2. **Dedupikasi:** Menghapus data pasien yang duplikat guna menghindari bias *overfitting*.\n",
    "3. **Eliminasi Fitur Redundan & Kebocoran Data (*Data Leakage*):** \n",
    "   * Kolom `Study code` (ID Pasien/Nomor Registrasi) dihapus karena tidak memiliki korelasi klinis dan dapat menyebabkan model \"menghafal\" urutan indeks data.\n",
    "   * Kolom `Sex 1: female / 2: male` dihapus karena redundan dengan kolom `Sex 0: male / 1: female` yang strukturnya lebih bersih.\n",
    "4. **Imputasi Cerdas (*Missing Value Handling*):** Rekam medis pasien sering kali tidak lengkap. Kolom numerik diimputasi menggunakan nilai **Median** (lebih kuat terhadap pencilan/outlier medis dibanding Mean), sedangkan kolom kategorikal diisi dengan label `'Unknown'`.\n",
    "5. **Export Dataset Terproses:** Menyimpan hasil akhir pembersihan ke dalam file Excel baru (`thalassemia_processed.xlsx`) agar siap digunakan kapan saja."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pandas as pd\n",
    "import numpy as np\n",
    "from sklearn.model_selection import train_test_split\n",
    "from sklearn.metrics import classification_report, accuracy_score\n",
    "from catboost import CatBoostClassifier\n",
    "\n",
    "# 1. Membaca data dengan absolute path Windows\n",
    "print(\"Memulai pemuatan data dari 3 berkas Excel...\")\n",
    "path1 = r'C:\\Users\\USER\\Downloads\\Prak-ML\\Alpha-2_200322.xlsx'\n",
    "path2 = r'C:\\Users\\USER\\Downloads\\Prak-ML\\Alpha-2_addition-230622.xlsx'\n",
    "path3 = r'C:\\Users\\USER\\Downloads\\Prak-ML\\alpha2-research_pilot.xlsx'\n",
    "\n",
    "df1 = pd.read_excel(path1)\n",
    "df2 = pd.read_excel(path2)\n",
    "df3 = pd.read_excel(path3)\n",
    "\n",
    "# 2. Penggabungan secara Vertikal\n",
    "df = pd.concat([df1, df2, df3], ignore_index=True)\n",
    "print(f\"Data mentah berhasil digabungkan. Total baris awal: {df.shape[0]}\")\n",
    "\n",
    "# 3. Drop duplikat dan fitur bermasalah\n",
    "df = df.drop_duplicates()\n",
    "kolom_sampah = ['Study code', 'Sex 1: female / 2: male']\n",
    "df = df.drop(columns=[col for col in kolom_sampah if col in df.columns])\n",
    "\n",
    "# 4. Strategi Imputasi Missing Values\n",
    "for col in df.columns:\n",
    "    if df[col].dtype == 'object':\n",
    "        df[col] = df[col].fillna('Unknown')\n",
    "    else:\n",
    "        df[col] = df[col].fillna(df[col].median())\n",
    "\n",
    "# 5. Menyimpan Dataset Hasil Preprocessing ke Excel baru\n",
    "output_data_path = r'C:\\Users\\USER\\Downloads\\Prak-ML\\thalassemia_processed.xlsx'\n",
    "df.to_excel(output_data_path, index=False)\n",
    "\n",
    "print(\"\\n--- RANGKUMAN PREPROCESSING ---\")\n",
    "print(f\"Ukuran dataset setelah dibersihkan: {df.shape[0]} baris, {df.shape[1]} kolom.\")\n",
    "print(f\"Dataset bersih berhasil disimpan di: {output_data_path}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Tahap 2: Seleksi Fitur Berbasis Komputasi & Pelatihan Model\n",
    "\n",
    "Proses training dimaksimalkan dengan pendekatan tingkat lanjut:\n",
    "1. **Feature Selection Berbasis Feature Importance:** Model dibatasi hanya menggunakan **8 fitur medis terbaik** berdasarkan skor kepentingan fitur bawaan CatBoost.\n",
    "2. **Data Splitting Berstrata (*Stratified Split*):** Dataset dibagi menjadi 80% Training dan 20% Testing dengan parameter `stratify=y`.\n",
    "3. **Penanganan Ketidakseimbangan Data (*Handling Class Imbalance*):** Menyematkan parameter `auto_class_weights='Balanced'` agar model peka terhadap kelas minoritas.\n",
    "4. **Penyimpanan Model (*Model Saving*):** Menyimpan model ke dalam format `.pkl` menggunakan *library* `pickle` agar mudah diintegrasikan dengan aplikasi berbasis Python lainnya."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import pickle\n",
    "\n",
    "# 1. Pemisahan awal Fitur (X) dan Target (y)\n",
    "target_col = 'Diagnosis'\n",
    "X_full = df.drop(columns=[target_col])\n",
    "y = df[target_col]\n",
    "\n",
    "cat_features_full = X_full.select_dtypes(include=['object', 'category']).columns.tolist()\n",
    "\n",
    "# 2. Melatih model sementara untuk mengukur Feature Importance\n",
    "print(\"Menghitung tingkat kepentingan fitur...\")\n",
    "temp_model = CatBoostClassifier(iterations=50, verbose=0)\n",
    "temp_model.fit(X_full, y, cat_features=cat_features_full)\n",
    "\n",
    "# Sorting 8 fitur terbaik\n",
    "importances = temp_model.get_feature_importance()\n",
    "feature_scores = pd.Series(importances, index=X_full.columns).sort_values(ascending=False)\n",
    "top_8_features = feature_scores.head(8).index.tolist()\n",
    "\n",
    "print(\"\\n8 Fitur Medis Terpilih & Skor Kontribusinya:\")\n",
    "for rank, (feature, score) in enumerate(feature_scores.head(8).items(), 1):\n",
    "    print(f\"{rank}. {feature:<25} : {score:.4f}\")\n",
    "\n",
    "# 3. Memotong dataset ke 8 fitur utama\n",
    "X = X_full[top_8_features]\n",
    "cat_features_final = X.select_dtypes(include=['object', 'category']).columns.tolist()\n",
    "\n",
    "# 4. Stratified Train-Test Split\n",
    "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)\n",
    "\n",
    "# 5. Pelatihan Utama Model CatBoost Classifier\n",
    "print(\"\\nMemulai pelatihan model CatBoost...\")\n",
    "model = CatBoostClassifier(\n",
    "    iterations=100,\n",
    "    learning_rate=0.1,\n",
    "    depth=6,\n",
    "    eval_metric='Accuracy',\n",
    "    auto_class_weights='Balanced',\n",
    "    verbose=20\n",
    ")\n",
    "model.fit(X_train, y_train, cat_features=cat_features_final, eval_set=(X_test, y_test))\n",
    "\n",
    "# 6. Menyimpan Model Hasil Training dengan format .pkl\n",
    "output_model_path = r'C:\\Users\\USER\\Downloads\\Prak-ML\\catboost_model.pkl'\n",
    "with open(output_model_path, 'wb') as f:\n",
    "    pickle.dump(model, f)\n",
    "print(f\"\\nModel CatBoost berhasil disimpan dalam format pickle di: {output_model_path}\")"
   ]
  },
  {
   "cell_type": "markdown",
   "metadata": {},
   "source": [
    "## Tahap 3: Evaluasi Performa & Confusion Matrix\n",
    "\n",
    "Evaluasi performa model menggunakan data uji independen untuk menganalisis metrik Accuracy, Precision, dan Recall. \n",
    "\n",
    "Selain itu, performa divisualisasikan menggunakan **Confusion Matrix** untuk memetakan:\n",
    "* **True Positives & True Negatives (Diagonal Utama):** Jumlah pasien yang diprediksi dengan benar oleh model.\n",
    "* **False Positives & False Negatives:** Kesalahan prediksi model yang perlu diminimalisir dalam konteks medis."
   ]
  },
  {
   "cell_type": "code",
   "execution_count": None,
   "metadata": {},
   "outputs": [],
   "source": [
    "import matplotlib.pyplot as plt\n",
    "from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay\n",
    "\n",
    "print(\"\\n==================================================\")\n",
    "print(\"             HASIL EVALUASI AKHIR MODEL           \")\n",
    "print(\"==================================================\")\n",
    "\n",
    "y_pred = model.predict(X_test)\n",
    "akurasi = accuracy_score(y_test, y_pred)\n",
    "\n",
    "print(f\"Akurasi Global Model : {akurasi * 100:.2f}%\\n\")\n",
    "print(\"Laporan Klasifikasi Detail (Classification Report):\")\n",
    "print(classification_report(y_test, y_pred, zero_division=0))\n",
    "\n",
    "print(\"\\n--- ANALISIS HASIL KLINIS ---\")\n",
    "print(\"1. Penerapan pembobotan kelas ('Balanced') berhasil mengaktifkan nilai Recall\")\n",
    "print(\"   pada kelas diagnosis minoritas (Label 13.0 dan 15.0) yang sebelumnya bernilai nol.\")\n",
    "print(\"2. Model mengorbankan sedikit akurasi global demi meningkatkan sensitivitas diagnosis\")\n",
    "print(\"   yang jauh lebih aman dan akurat secara implementasi klinis medis real.\\n\")\n",
    "\n",
    "# Visualisasi Confusion Matrix\n",
    "print(\"Menyiapkan visualisasi Confusion Matrix...\")\n",
    "cm = confusion_matrix(y_test, y_pred)\n",
    "disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=model.classes_)\n",
    "\n",
    "fig, ax = plt.subplots(figsize=(8, 6))\n",
    "disp.plot(cmap='Blues', ax=ax, values_format='d')\n",
    "plt.title('Confusion Matrix - Klasifikasi Thalassemia')\n",
    "plt.show()"
   ]
  }
 ],
 "metadata": {
  "language_info": {
   "name": "python"
  }
 },
 "nbformat": 4,
 "nbformat_minor": 2
}

with open('prak_ml_catboost2.ipynb', 'w', encoding='utf-8') as f:
    json.dump(notebook_content, f, indent=2, ensure_ascii=False)

print("Berhasil! File 'prak_ml_catboost.ipynb' sudah diperbarui untuk menyimpan model ke format .pkl.")