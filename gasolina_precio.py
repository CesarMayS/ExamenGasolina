import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# ---- Configuración de la app ----
st.set_page_config(
    page_title="⛽ Predicción Precio Gasolina",
    page_icon="⛽",
    layout="wide"
)

# ---- Encabezado principal ----
st.title("⛽ Predicción del precio de gasolina")
st.markdown(
    "Esta aplicación utiliza **regresión lineal** para predecir el precio de la gasolina "
    "en función del **estado, año y mes**.\n"
)

DATA_PATH = "gasolina_precios.csv"

# ---- Carga de datos con cache ----
try:
    cache_func = st.cache_data
except AttributeError:
    cache_func = st.cache

@cache_func
def load_data():
    tries = [
        dict(sep=",", encoding="utf-8"),
        dict(sep=";", encoding="utf-8"),
        dict(sep=",", encoding="latin-1"),
    ]
    last_err = None
    df = None
    for kw in tries:
        try:
            tmp = pd.read_csv(DATA_PATH, **kw)
            tmp.columns = [c.strip().lower() for c in tmp.columns]
            if "anio" in tmp.columns and "año" not in tmp.columns:
                tmp = tmp.rename(columns={"anio": "año"})
            if {"estado", "año", "mes", "precio"}.issubset(tmp.columns):
                df = tmp[["estado", "año", "mes", "precio"]].copy()
                break
        except Exception as e:
            last_err = e
    if df is None:
        raise RuntimeError(f"No se pudo leer el CSV. Último error: {last_err}")
    df["estado"] = df["estado"].astype(str)
    df["año"] = pd.to_numeric(df["año"], errors="coerce")
    df["mes"] = pd.to_numeric(df["mes"], errors="coerce")
    df["precio"] = pd.to_numeric(df["precio"], errors="coerce")
    df = df.dropna(subset=["estado", "año", "mes", "precio"]).reset_index(drop=True)
    return df

df = load_data()

# ---- Vista de los datos ----
with st.expander("📊 Ver muestra del dataset"):
    st.dataframe(df.head(20))

# ---- Preparación del modelo ----
X = df[["estado", "año", "mes"]]
y = df["precio"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

preprocess = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), ["estado"])
    ],
    remainder="passthrough"
)

model = Pipeline(steps=[
    ("prep", preprocess),
    ("reg", LinearRegression())
])

model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = float(np.sqrt(mse))
r2 = r2_score(y_test, y_pred)

# ---- Métricas del modelo ----
st.subheader("📈 Desempeño del modelo")
col1, col2 = st.columns(2)
col1.metric("RMSE (Error cuadrático medio)", f"{rmse:,.4f}")
col2.metric("R² (Coef. de determinación)", f"{r2:,.4f}")

# ---- Predicción interactiva ----
st.header("🔮 Predicción de un nuevo caso")
st.markdown("Selecciona las características y obtén el **precio estimado**:")

estados = sorted(df["estado"].unique().tolist())
colA, colB, colC = st.columns(3)

with colA:
    estado_in = st.selectbox("🌎 Estado", estados, index=0)
with colB:
    anio_in = st.number_input(
        "📅 Año",
        min_value=int(df["año"].min()),
        value=int(df["año"].max()),
        step=1
    )
with colC:
    mes_in = st.number_input(
        "📆 Mes",
        min_value=1,
        max_value=12,
        value=int(df["mes"].median()),
        step=1
    )

input_df = pd.DataFrame([{
    "estado": estado_in,
    "año": int(anio_in),
    "mes": int(mes_in)
}])

st.markdown("---")
if st.button("🚀 Predecir precio"):
    pred = model.predict(input_df)[0]
    st.success(f"💰 Precio estimado: **{pred:,.4f}**")
# ---- Footer ----
st.markdown(
    """
    <style>
    .footer {
        position: fixed;
        bottom: 10px;
        right: 20px;
        color: #888;
        font-size: 14px;
    }
    </style>
    <div class="footer">Cesar May</div>
    """,
    unsafe_allow_html=True
)
