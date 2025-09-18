from sklearn.preprocessing import LabelEncoder   # Importa LabelEncoder para convertir variables categóricas (ej: 'M', 'F') a valores numéricos que la IA pueda procesar
import pickle                                    # Permite guardar y cargar objetos en disco (ej: guardar el modelo entrenado en un archivo .pkl)
import pandas as pd                              # Importa pandas para manejar y procesar datos en forma de tablas (DataFrames)
from sklearn.model_selection import train_test_split  # Herramienta para dividir los datos en conjunto de entrenamiento y conjunto de prueba
from sklearn.naive_bayes import GaussianNB            # Algoritmo de Machine Learning (Naive Bayes Gaussiano), útil para clasificación médica de enfermedades
from sklearn.metrics import classification_report     # Función para generar métricas (precisión, recall, f1-score) que evalúan el rendimiento del modelo

# Leer el Excel
df = pd.read_excel("modelofinal.xlsx")                 # Carga el archivo Excel "modelofinal.xlsx" en un DataFrame de pandas (tabla con filas y columnas)
df.columns = df.columns.str.strip()                    # Elimina espacios en blanco al inicio o al final de los nombres de las columnas (evita errores al referirse a ellas)

df['variable_auxiliar'] = df['variable_auxiliar'].fillna("Ninguna").astype(str)  
# Toma la columna "variable_auxiliar":
# 1) fillna("Ninguna") → reemplaza los valores vacíos (NaN) por el texto "Ninguna"
# 2) astype(str) → convierte todos los valores de esa columna a tipo cadena (string), asegurando consistencia en los datos

# NORMALIZAR STRINGS (Evita problemas con "Sí", "si", "SI", etc.)
df = df.applymap(lambda x: str(x).strip().capitalize() if isinstance(x, str) else x)

# Separar variables
X = df.drop(["diagnostico_final", "diagnostico_medico", "diagnostico_gastro", "diagnostico_nutri", "porcentaje"], axis=1)
y = df["diagnostico_final"]

# Codificar columnas categóricas
encoders = {}
for col in X.columns:
    if X[col].dtype == 'object':
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

# Codificar la variable objetivo también
le_y = LabelEncoder()
y = le_y.fit_transform(y)
encoders["diagnostico_final"] = le_y

# Entrenar modelo
# 🔴 CAMBIO: usar stratify=y para que train/test tengan la misma proporción de cada enfermedad
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,         # ← mantiene proporciones por clase
    random_state=42     # ← hace que sea reproducible
)

modelo = GaussianNB()
modelo.fit(X_train, y_train)

# 🔴 Guardar también el orden de columnas
feature_columns = X.columns.tolist()

# Guardar modelo + encoders + columnas
with open("modelo_diagnostico_final.pkl", "wb") as f:
    pickle.dump((modelo, encoders, feature_columns), f)

print("✅ Modelo y encoders entrenados y guardados correctamente.")
print("Encoders guardados:", list(encoders.keys()))

y_pred = modelo.predict(X_test)
print("\n✅ Predicciones realizadas.")

print("\n📊 Classification Report:")
print(classification_report(
    y_test,
    y_pred,
    labels=le_y.transform(le_y.classes_),
    target_names=le_y.classes_,
    zero_division=0
))