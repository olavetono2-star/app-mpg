import joblib
import pandas as pd
import altair as alt
import streamlit as st

st.set_page_config(page_title="Predicción de rendimiento (MPG)", page_icon="🚗", layout="wide")

# 1 milla por galón = 0,425 kilómetros por litro
MPG_A_KML = 0.425144


@st.cache_resource
def cargar_modelo():
    modelo = joblib.load("modelo_mpg.joblib")
    config = joblib.load("configuracion_mpg.joblib")
    return modelo, config


@st.cache_data
def cargar_datos():
    # Mismos datos que en el notebook: seaborn los publica en GitHub
    return pd.read_csv("https://raw.githubusercontent.com/mwaskom/seaborn-data/master/mpg.csv")


modelo, config = cargar_modelo()
datos = cargar_datos()
columnas = config["num_cols"] + config["cat_cols"]

st.title("🚗 Predicción del rendimiento de combustible")
st.write(
    "Esta aplicación usa el modelo entrenado con el dataset *Auto MPG* para predecir cuántas millas por galón "
    f"rinde un carro según sus características. El modelo desplegado es una **{config['modelo'].lower()}** "
    "(Ridge) dentro de un pipeline que imputa, escala y codifica los datos igual que en el entrenamiento."
)

tab_pred, tab_lote, tab_datos, tab_modelo = st.tabs(
    ["Predecir un carro", "Predecir varios carros", "Explorar los datos", "Sobre el modelo"]
)

# ---------------------------------------------------------------------------
with tab_pred:
    col_entrada, col_salida = st.columns([1, 1.4])

    with col_entrada:
        st.subheader("Características del carro")
        cilindros = st.selectbox("Cilindros", [3, 4, 5, 6, 8], index=1)
        peso = st.slider("Peso (libras)", 1600, 5200, 2800, step=50)
        aceleracion = st.slider("Aceleración de 0 a 60 mph (segundos)", 8.0, 25.0, 15.5, step=0.1)
        anio = st.slider("Año del modelo", 1970, 1982, 1976)
        origen = st.radio("Origen", ["usa", "europe", "japan"],
                          format_func={"usa": "Estados Unidos", "europe": "Europa", "japan": "Japón"}.get,
                          horizontal=True)

    carro = pd.DataFrame([{
        "cylinders": cilindros,
        "weight": peso,
        "acceleration": aceleracion,
        "model_year": anio - 1900,   # el modelo se entrenó con el año en dos cifras (70 a 82)
        "origin": origen,
    }])[columnas]
    mpg = float(modelo.predict(carro)[0])

    with col_salida:
        st.subheader("Resultado")
        a, b = st.columns(2)
        a.metric("Millas por galón", f"{mpg:.1f}")
        b.metric("Kilómetros por litro", f"{mpg * MPG_A_KML:.1f}")
        st.caption("El error típico del modelo en el conjunto de prueba es de unas 3,1 mpg (RMSE).")

        # El carro ingresado comparado con los carros reales del dataset
        base = alt.Chart(datos).mark_circle(opacity=0.45, size=45).encode(
            x=alt.X("weight", title="Peso (libras)"),
            y=alt.Y("mpg", title="Millas por galón"),
            color=alt.Color("origin", title="Origen"),
            tooltip=["name", "mpg", "weight", "cylinders", "model_year", "origin"],
        )
        punto = alt.Chart(pd.DataFrame({"weight": [peso], "mpg": [mpg]})).mark_point(
            shape="diamond", size=300, filled=True, color="black"
        ).encode(x="weight", y="mpg", tooltip=[alt.Tooltip("mpg", title="mpg predicho", format=".1f")])
        st.altair_chart((base + punto).properties(height=360), width="stretch")
        st.caption("Los puntos son los 398 carros del dataset y el rombo negro es el carro que ingresaste.")

# ---------------------------------------------------------------------------
with tab_lote:
    st.subheader("Predecir un archivo de carros")
    st.write(
        "Sube un archivo CSV con las columnas `cylinders`, `weight`, `acceleration`, `model_year` "
        "(en dos cifras, de 70 a 82) y `origin` (usa, europe o japan). La aplicación agrega la predicción "
        "a cada fila. Si no tienes un archivo, puedes probar con una muestra del dataset."
    )
    archivo = st.file_uploader("Archivo CSV", type="csv")
    usar_muestra = st.checkbox("Usar 10 carros de muestra del dataset")

    lote = None
    if archivo is not None:
        lote = pd.read_csv(archivo)
    elif usar_muestra:
        lote = datos.sample(10, random_state=1).reset_index(drop=True)

    if lote is not None:
        faltan = [c for c in columnas if c not in lote.columns]
        if faltan:
            st.error(f"Al archivo le faltan estas columnas: {', '.join(faltan)}")
        else:
            resultado = lote.copy()
            resultado["mpg_predicho"] = modelo.predict(lote[columnas]).round(1)
            resultado["km_por_litro"] = (resultado["mpg_predicho"] * MPG_A_KML).round(1)
            st.dataframe(resultado, width="stretch")
            if "mpg" in resultado.columns:
                error = (resultado["mpg"] - resultado["mpg_predicho"]).abs().mean()
                st.info(f"El archivo trae el mpg real: el error promedio de estas predicciones es {error:.2f} mpg.")
            st.download_button("Descargar resultados", resultado.to_csv(index=False).encode("utf-8"),
                               "predicciones_mpg.csv", "text/csv")

# ---------------------------------------------------------------------------
with tab_datos:
    st.subheader("Datos de entrenamiento (Auto MPG)")
    f1, f2, f3 = st.columns(3)
    origenes = f1.multiselect("Origen", sorted(datos["origin"].unique()), default=sorted(datos["origin"].unique()))
    cilindros_f = f2.multiselect("Cilindros", sorted(datos["cylinders"].unique()),
                                 default=sorted(datos["cylinders"].unique()))
    anios = f3.slider("Años del modelo", 70, 82, (70, 82))

    filtrados = datos[datos["origin"].isin(origenes) & datos["cylinders"].isin(cilindros_f)
                      & datos["model_year"].between(*anios)]

    m1, m2, m3 = st.columns(3)
    m1.metric("Carros", len(filtrados))
    m2.metric("mpg promedio", f"{filtrados['mpg'].mean():.1f}" if len(filtrados) else "—")
    m3.metric("Peso promedio (lb)", f"{filtrados['weight'].mean():,.0f}" if len(filtrados) else "—")

    st.dataframe(filtrados, width="stretch", height=300)
    st.download_button("Descargar datos filtrados", filtrados.to_csv(index=False).encode("utf-8"),
                       "mpg_filtrado.csv", "text/csv")

    g1, g2 = st.columns(2)
    with g1:
        st.altair_chart(
            alt.Chart(filtrados).mark_bar().encode(
                x=alt.X("mpg", bin=alt.Bin(maxbins=25), title="Millas por galón"),
                y=alt.Y("count()", title="Carros"),
            ).properties(title="Distribución de mpg", height=300),
            width="stretch",
        )
    with g2:
        promedio_anio = filtrados.groupby(["model_year", "origin"], as_index=False)["mpg"].mean()
        st.altair_chart(
            alt.Chart(promedio_anio).mark_line(point=True).encode(
                x=alt.X("model_year:O", title="Año del modelo (19xx)"),
                y=alt.Y("mpg", title="mpg promedio"),
                color=alt.Color("origin", title="Origen"),
            ).properties(title="Rendimiento promedio por año", height=300),
            width="stretch",
        )

# ---------------------------------------------------------------------------
with tab_modelo:
    st.subheader("Cómo se construyó el modelo")
    st.markdown(
        """
- **Datos:** 398 carros del dataset *Auto MPG*. Se separó 70 % para entrenar y 30 % para probar.
- **Variables:** cilindros, peso, aceleración, año del modelo y origen. La cilindrada y la potencia salieron
  por ser redundantes con el peso, y el nombre por ser un identificador.
- **Pipeline:** imputación con la mediana y escalado de las numéricas, One Hot para el origen y regresión Ridge.
  Todo se ajustó solo con el entrenamiento para evitar fuga de datos.
- **Selección:** se compararon 4 modelos clásicos y 3 ensambles con validación cruzada de 5 pliegues.
  Solo la regresión lineal y la red neuronal no sobreajustaron, y el ANOVA no mostró diferencia entre ellas,
  así que se eligió la más sencilla.
"""
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("R² en prueba", "0,831")
    c2.metric("RMSE en prueba", "3,1 mpg")
    c3.metric("MAE en prueba", "2,4 mpg")

    st.markdown("**Coeficientes de la regresión** (las numéricas están estandarizadas)")
    preparar = modelo.named_steps["preparar"]
    nombres = config["num_cols"] + list(preparar.named_transformers_["cat"].get_feature_names_out(config["cat_cols"]))
    coef = pd.DataFrame({"variable": nombres, "coeficiente": modelo.named_steps["modelo"].coef_})
    st.altair_chart(
        alt.Chart(coef).mark_bar().encode(
            x=alt.X("coeficiente", title="Cambio en mpg"),
            y=alt.Y("variable", sort="-x", title=None),
            color=alt.condition(alt.datum.coeficiente > 0, alt.value("seagreen"), alt.value("firebrick")),
        ).properties(height=260),
        width="stretch",
    )
    st.caption("Verde sube el rendimiento y rojo lo baja. El peso es la variable que más pesa.")
