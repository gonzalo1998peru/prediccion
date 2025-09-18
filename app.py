from flask import Flask, request, jsonify            # Importa Flask para crear la API, request para leer datos enviados y jsonify para responder en JSON
from flask_cors import CORS                          # Importa CORS para permitir que tu API sea consumida desde otros dominios (como tu frontend)
import pandas as pd                                  # Importa pandas para manipular datos en tablas (DataFrames)
import pickle                                        # Importa pickle para cargar el modelo y encoders previamente entrenados y guardados

app = Flask(__name__)                                # Crea la aplicación Flask
CORS(app)  # <-- Habilita CORS para toda la API       # Habilita CORS en toda la aplicación para evitar bloqueos desde el frontend

# ============================
# Cargar modelo y encoders
# ============================
with open("modelo_diagnostico_final.pkl", "rb") as f: # Abre el archivo pickle que contiene el modelo entrenado y los encoders
    modelo, encoders, feature_columns = pickle.load(f)  # 🔴 CAMBIO: ahora cargamos también feature_columns
    print("🔑 Columnas codificadas en el modelo:")
    print(list(encoders.keys()))
    print("📐 Orden de columnas (feature_columns) cargado con el modelo:")
    print(feature_columns)

# Cargar el Excel completo (para obtener diagnósticos extra)
df_original = pd.read_excel("modelofinal.xlsx")       # Carga el Excel original con datos clínicos y diagnósticos
df_original.columns = df_original.columns.str.strip() # Limpia espacios en blanco en nombres de columnas
df_original = df_original.applymap(lambda x: str(x).strip().capitalize() if isinstance(x, str) else x)
# Aplica a cada celda: si es texto lo convierte a string, le quita espacios y pone la primera letra en mayúscula

@app.route("/")
def home():
    return "✅ API de predicción de enfermedades gastrointestinales activa."

# ============================
# NUEVO: Catálogos de labels
# ============================
def encoder_classes(col):
    enc = encoders.get(col)
    if enc is None or not hasattr(enc, "classes_"):
        return None
    return enc.classes_.tolist()

@app.get("/catalogo")
def catalogo_todo():
    try:
        cols = [k for k, v in encoders.items() if hasattr(v, "classes_")]
        return jsonify({"ok": True, "columnas": cols})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.get("/catalogo/<columna>")
def catalogo_columna(columna):
    try:
        clases = encoder_classes(columna)
        if clases is None:
            return jsonify({"ok": False, "error": f"No hay encoder para la columna '{columna}'."}), 404
        return jsonify({"ok": True, "columna": columna, "clases": clases})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# Atajo específico pedido para variable_auxiliar
@app.get("/catalogo/variable_auxiliar")
def catalogo_variable_auxiliar():
    try:
        clases = encoder_classes("variable_auxiliar")
        if clases is None:
            return jsonify({"ok": False, "error": "No hay encoder para 'variable_auxiliar'."}), 404
        return jsonify({"ok": True, "clases": clases})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

# ============================
# Predicción
# ============================
@app.post("/predecir")
def predecir():
    try:
        datos = request.get_json()                # Recibe datos JSON enviados por el frontend
        entrada_df = pd.DataFrame([datos])        # Convierte los datos a DataFrame (fila de paciente)

        # 🔒 Normalizar igual que en el entrenamiento (mismo tratamiento de strings)
        entrada_df = entrada_df.applymap(lambda x: str(x).strip().capitalize() if isinstance(x, str) else x)
        if "variable_auxiliar" in entrada_df.columns:
            entrada_df["variable_auxiliar"] = entrada_df["variable_auxiliar"].fillna("Ninguna").astype(str)

        print("🔍 Valores finales enviados al modelo:")
        print(entrada_df)

        print("🚫 Valores faltantes o desconocidos:")
        print(entrada_df.isnull().sum())

        # Aplicar los encoders SOLO donde corresponda
        for col in entrada_df.columns:
            if col in encoders and hasattr(encoders[col], "transform"):
                entrada_df[col] = encoders[col].transform(entrada_df[col].astype(str))

        print("👉 Datos después de codificación:")
        print(entrada_df.dtypes)
        print(entrada_df.head())

        # 🔧 🔴 CAMBIO MÍNIMO CLAVE: asegurar MISMAS COLUMNAS y MISMO ORDEN que al entrenar
        # - Si falta alguna columna, se crea con 0 (fill_value=0).
        # - Reordenamos exactamente a feature_columns.
        entrada_df = entrada_df.reindex(columns=feature_columns, fill_value=0)

        # Comprobación útil (opcional): avisa si faltaba alguna
        faltantes = set(feature_columns) - set(datos.keys())
        if faltantes:
            print(f"⚠️ Faltaron columnas en el payload, se rellenaron con 0: {sorted(list(faltantes))}")

        # Verificar NaN antes de predecir
        if entrada_df.isnull().values.any():
            return jsonify({
                "error": "❌ Faltan datos o hay campos vacíos en el JSON. Revisa cada campo enviado.",
                "datos_recibidos": entrada_df.to_dict(orient="records")
            }), 400

        # Predecir
        prediccion = modelo.predict(entrada_df)  # Hace predicción con el modelo
        resultado = encoders['diagnostico_final'].inverse_transform([prediccion[0]])[0]

        # Diagnósticos adicionales (desde df_original)
        fila_match = df_original[df_original['diagnostico_final'].str.upper() == resultado.upper()].head(1)
        if fila_match.empty:
            return jsonify({
                "diagnostico_final": resultado,
                "advertencia": "No se encontraron diagnósticos adicionales."
            })

        diagnostico_medico = fila_match['diagnostico_medico'].values[0]
        diagnostico_gastro = fila_match['diagnostico_gastro'].values[0]
        diagnostico_nutri = fila_match['diagnostico_nutri'].values[0]
        porcentaje = fila_match['porcentaje'].values[0]

        return jsonify({
            "diagnostico_final": resultado,
            "diagnostico_medico": diagnostico_medico,
            "diagnostico_gastro": diagnostico_gastro,
            "diagnostico_nutri": diagnostico_nutri,
            "porcentaje": porcentaje
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':      # Punto de entrada de la aplicación
    # Cambia host/puerto si lo necesitas
    app.run(debug=True, host="0.0.0.0", port=5000)   # Ejecuta la API en el puerto 5000, accesible desde cualquier host
