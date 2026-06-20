import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from catboost import CatBoostClassifier

# ---------------------------------------------------------
# 1. LOAD & GABUNGKAN DATA
# ---------------------------------------------------------
print("Membaca dan menggabungkan data...")
df1 = pd.read_excel(r'C:\Users\USER\Downloads\Prak-ML\Alpha-2_200322.xlsx')
df2 = pd.read_excel(r'C:\Users\USER\Downloads\Prak-ML\Alpha-2_addition-230622.xlsx')
df3 = pd.read_excel(r'C:\Users\USER\Downloads\Prak-ML\alpha2-research_pilot.xlsx')

df = pd.concat([df1, df2, df3], ignore_index=True)

# ---------------------------------------------------------
# 2. ADVANCED PREPROCESSING (CLEANING LEBIH DALAM)
# ---------------------------------------------------------
df = df.drop_duplicates()

# a. Membuang kolom yang tidak relevan (ID Pasien) & kolom gender yang dobel
kolom_sampah = ['Study code', 'Sex 1: female / 2: male']
df = df.drop(columns=[col for col in kolom_sampah if col in df.columns])

# b. Menangani Missing Values
for col in df.columns:
    if df[col].dtype == 'object':
        df[col] = df[col].fillna('Unknown')
    else:
        df[col] = df[col].fillna(df[col].median())

target_col = 'Diagnosis' 
X_full = df.drop(columns=[target_col])
y = df[target_col]

cat_features_full = X_full.select_dtypes(include=['object', 'category']).columns.tolist()

# ---------------------------------------------------------
# 3. FEATURE SELECTION (MENCARI 8 FITUR TERBAIK YANG MASUK AKAL)
# ---------------------------------------------------------
print("\nMencari 8 fitur paling penting (setelah data kotor dibuang)...")
temp_model = CatBoostClassifier(iterations=50, verbose=0)
temp_model.fit(X_full, y, cat_features=cat_features_full)

importances = temp_model.get_feature_importance()
feature_scores = pd.Series(importances, index=X_full.columns).sort_values(ascending=False)

top_8_features = feature_scores.head(8).index.tolist()

print("-" * 40)
print("8 FITUR TERPILIH DAN SKORNYA:")
print(feature_scores.head(8))
print("-" * 40)

X = X_full[top_8_features]
cat_features = X.select_dtypes(include=['object', 'category']).columns.tolist()

# ---------------------------------------------------------
# 4. SPLIT DATA & TRAINING (DENGAN CLASS WEIGHTS)
# ---------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print("\nMemulai training model CatBoost (Hanya dengan 8 Fitur & Balanced Weights)...")
# PENAMBAHAN auto_class_weights='Balanced' UNTUK MENGATASI DATA IMBALANCE
model = CatBoostClassifier(
    iterations=100, 
    learning_rate=0.1, 
    depth=6, 
    eval_metric='Accuracy',
    auto_class_weights='Balanced', 
    verbose=20
)
model.fit(X_train, y_train, cat_features=cat_features, eval_set=(X_test, y_test))

# ---------------------------------------------------------
# 5. EVALUASI AKHIR
# ---------------------------------------------------------
print("\n======================================")
print("HASIL EVALUASI MODEL (PREPROCESSING LANJUTAN)")
print("======================================")
y_pred = model.predict(X_test)
print(f"Akurasi: {accuracy_score(y_test, y_pred) * 100:.2f}%\n")
print("Classification Report:")
print(classification_report(y_test, y_pred, zero_division=0))