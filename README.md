# Predicción del rendimiento de combustible (MPG)

Aplicación de Streamlit que despliega el modelo entrenado en el notebook `Modelo_MPG.ipynb` con el dataset *Auto MPG*.

## Archivos

| Archivo | Qué es |
|---|---|
| `app.py` | La interfaz gráfica |
| `modelo_mpg.joblib` | Pipeline completo serializado (imputar, escalar, codificar y regresión Ridge) |
| `configuracion_mpg.joblib` | Lista de variables que espera el modelo |
| (datos) | La app lee el dataset Auto MPG de seaborn, el mismo que usa el notebook |
| `requirements.txt` | Librerías con las versiones exactas con las que se entrenó el modelo |

## Correr en el computador

```
pip install -r requirements.txt
streamlit run app.py
```

## Despliegue

El repositorio está conectado a Streamlit Community Cloud (share.streamlit.io), que lee `requirements.txt`, instala esas versiones y publica `app.py` en una URL fija. Cada vez que se sube un cambio a GitHub, la aplicación se actualiza sola.
