# model/train_model.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils import resample
import joblib
import os

# === 1. Cargar datos ===
# El parámetro 'comment' indica que ignore cualquier línea que empiece con '#'.
df = pd.read_csv("data/kepler.csv", sep=",", comment="#")
print("Columnas disponibles:", df.columns.tolist()[:15])

# === 2. Seleccionar columnas útiles ===
cols = ['koi_period', 'koi_duration', 'koi_prad', 'koi_teq', 'koi_depth']
target = 'koi_disposition'

df = df[cols + [target]].dropna()
df = df[df[target].isin(['CONFIRMED', 'FALSE POSITIVE'])]

# === 3. Balancear clases ===
print("Distribución original de clases:\n", df[target].value_counts())

# Solo tomamos las clases principales
df = df[df[target].isin(['CONFIRMED', 'FALSE POSITIVE'])]

df_majority = df[df[target] == 'CONFIRMED']
df_minority = df[df[target] == 'FALSE POSITIVE']

df_minority_upsampled = resample(
    df_minority,
    replace=True,
    n_samples=len(df_majority),
    random_state=42
)

df_balanced = pd.concat([df_majority, df_minority_upsampled])

print("Distribución balanceada:\n", df_balanced[target].value_counts())

# === 4. Escalado ===
scaler = StandardScaler()
X = scaler.fit_transform(df_balanced[cols])
y = df_balanced[target]

# === 5. Entrenar modelo ===
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# === 6. Evaluar modelo ===
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# === 7. Guardar modelo y scaler ===
os.makedirs("model", exist_ok=True)
joblib.dump(model, "model/exoplanet_model.pkl")
joblib.dump(scaler, "model/scaler.pkl")

print("✅ Modelo guardado como 'model/exoplanet_model.pkl'")
