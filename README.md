# 🎓 UPIE — Dashboard de alerta temprana

Aplicación interactiva desarrollada con **Streamlit + Plotly** para el entregable 3 del TAF de Machine Learning for Business.

## Alcance

- Mapa de calor de riesgo por carrera, ciclo y cohorte.
- Scores individuales y cola priorizada de intervención.
- Sentimiento NLP de foros por semana.
- Monitoreo de drift y confidence.
- Filtros por facultad, carrera, ciclo, cohorte y segmento.
- Prevención de leakage mediante población accionable: estudiantes activos o en reserva.

> El score 0–100 es el percentil de `V067_RiesgoDesercionPCA1`; no es una probabilidad calibrada de deserción.

## Estructura

```text
.
├── app.py
├── upie_dashboard.csv
├── requirements.txt
├── README.md
├── .streamlit/
│   └── config.toml
├── data/
│   ├── UPIE_dataset.csv
│   └── UPIE_diccionario.xlsx
├── scripts/
│   └── preparar_datos.py
└── notebooks/
    └── UPIE_Dashboard_Alerta_Temprana_Colab.ipynb
```

## Ejecutar localmente

Requiere Python 3.11 o una versión compatible.

```bash
python -m venv .venv
```

Activar el entorno:

```bash
# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

Instalar y ejecutar:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Regenerar la base procesada

La aplicación utiliza `upie_dashboard.csv`. Para volver a generarlo desde los archivos originales:

```bash
python scripts/preparar_datos.py
```

El script valida las 78 variables, IDs únicos, columnas obligatorias y tipos numéricos antes de producir el archivo final.

## Publicar gratis con GitHub y Streamlit Community Cloud

1. Crear un repositorio nuevo en GitHub.
2. Subir todo el contenido de esta carpeta a la rama `main`.
3. Ingresar a Streamlit Community Cloud con la cuenta de GitHub.
4. Crear una aplicación seleccionando:
   - Repositorio: el repositorio recién creado.
   - Rama: `main`.
   - Archivo principal: `app.py`.
5. Ejecutar el despliegue.

No se necesitan variables secretas ni una base de datos externa.

## Subir con Git desde terminal

Dentro de la carpeta del proyecto:

```bash
git init
git add .
git commit -m "Dashboard UPIE de alerta temprana"
git branch -M main
git remote add origin URL_DE_TU_REPOSITORIO.git
git push -u origin main
```

## Consideración metodológica

El dataset contiene el sentimiento `V054`, pero no incluye una fecha o semana histórica. Para demostrar el componente semanal solicitado, el procesamiento crea una semana simulada 1–16 a partir del ID del estudiante. Los valores reales de sentimiento no se modifican y el dashboard presenta esta limitación de manera explícita.

## Datos

Los datos del caso UPIE son sintéticos y se emplean exclusivamente con fines académicos.
