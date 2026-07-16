from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

st.set_page_config(
    page_title="UPIE | Alerta temprana",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = Path(__file__).resolve().parent / "upie_dashboard.csv"
DRIFT_THRESHOLD = 0.20
RISK_THRESHOLD = 70.0

st.markdown(
    """
    <style>
      .block-container {padding-top: 1.3rem; padding-bottom: 2rem;}
      /* Tarjetas KPI compatibles con el tema oscuro */
      [data-testid="stMetric"] {
        background: linear-gradient(145deg, #172033 0%, #111827 100%) !important;
        border: 1px solid #334155 !important;
        border-left: 4px solid #38bdf8 !important;
        border-radius: 14px !important;
        padding: 14px 16px !important;
        min-height: 108px;
        box-shadow: 0 6px 18px rgba(0, 0, 0, .22);
      }

      /* Título pequeño del indicador */
      [data-testid="stMetricLabel"],
      [data-testid="stMetricLabel"] p {
        color: #cbd5e1 !important;
        font-size: .82rem !important;
        font-weight: 600 !important;
      }

      /* Valor principal */
      [data-testid="stMetricValue"],
      [data-testid="stMetricValue"] div {
        color: #f8fafc !important;
        font-weight: 750 !important;
      }

      /* Variación o texto inferior */
      [data-testid="stMetricDelta"],
      [data-testid="stMetricDelta"] div {
        color: #86efac !important;
        font-weight: 600 !important;
      }

      [data-testid="stMetricDelta"] svg {
        fill: #86efac !important;
      }

      /* Pestañas con mejor contraste */
      button[data-baseweb="tab"] {
        color: #cbd5e1 !important;
      }

      button[data-baseweb="tab"][aria-selected="true"] {
        color: #38bdf8 !important;
        font-weight: 700 !important;
      }
      .upie-card {
        background: linear-gradient(135deg,#0f2747 0%,#164e63 100%);
        padding: 22px 26px; border-radius: 18px; color: white; margin-bottom: 16px;
        box-shadow: 0 8px 24px rgba(15,39,71,.18);
      }
      .upie-card h1 {margin: 0; font-size: 2rem;}
      .upie-card p {margin: 6px 0 0; opacity: .88;}
      .small-note {font-size: .86rem; color: #cbd5e1;}
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_data
def load_data(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            "No se encontró upie_dashboard.csv. Ejecuta primero la celda de preparación de datos."
        )
    df = pd.read_csv(path, encoding="utf-8-sig")
    bool_cols = ["PoblacionAccionable", "AlertaDrift", "AlertaConfianza", "SemanaEsSimulada"]
    for col in bool_cols:
        if col in df.columns:
            if df[col].dtype == object:
                df[col] = df[col].astype(str).str.lower().map({"true": True, "false": False})
            df[col] = df[col].fillna(False).astype(bool)
    return df

def cohort_sort_key(value: str):
    text = str(value)
    try:
        year, semester = text.split("-")
        return int(year), 0 if semester == "I" else 1
    except Exception:
        return 9999, text

def apply_multiselect_filter(df: pd.DataFrame, column: str, values):
    if values:
        return df[df[column].isin(values)]
    return df

def descriptive_risk_domains(row: pd.Series) -> pd.DataFrame:
    academic = np.mean([
        np.clip((20 - row["V017_PPA"]) / 15 * 100, 0, 100),
        np.clip((100 - row["V031_TasaAsistenciaPct"]) / 80 * 100, 0, 100),
        np.clip((100 - row["V035_TareasEntregadasPct"]) / 90 * 100, 0, 100),
    ])
    financial = np.mean([
        np.clip(row["V026_MoraPensionDias"] / 180 * 100, 0, 100),
        np.clip(row["V027_DeudaPendienteMatricula"] / 15000 * 100, 0, 100),
    ])
    wellbeing = np.mean([
        np.clip((100 - row["V041_IndiceBienestarMental"]), 0, 100),
        np.clip(row["V045_IndiceEstresPercibido"], 0, 100),
    ])
    digital = np.mean([
        np.clip((22.1 - row["V033_HorasLMS_Semana"]) / 22.1 * 100, 0, 100),
        np.clip((26 - row["V034_AccesosLMS_Semana"]) / 24 * 100, 0, 100),
        np.clip((600 - row["V052_MinutosVideo_Semana"]) / 592.2 * 100, 0, 100),
    ])
    sentiment = np.clip((0.50 - row["V054_SentimientoForoNLP"]) / 0.93 * 100, 0, 100)
    return pd.DataFrame({
        "Dimensión": ["Académica", "Financiera", "Bienestar", "Digital", "Sentimiento"],
        "Señal de riesgo": [academic, financial, wellbeing, digital, sentiment],
    })

try:
    data = load_data(DATA_PATH)
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.markdown(
    """
    <div class="upie-card">
      <h1>🎓 UPIE — Dashboard de alerta temprana</h1>
      <p>Riesgo por carrera, ciclo y cohorte · scores individuales · sentimiento NLP · drift y confidence</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# -------------------------
# Sidebar y filtros
# -------------------------
st.sidebar.header("Filtros de monitoreo")
only_actionable = st.sidebar.checkbox(
    "Solo población accionable",
    value=True,
    help="Incluye estudiantes Activos y en Reserva. Excluye Desertor, Egresado y Separado del monitoreo temprano.",
)

working = data.copy()
if only_actionable:
    working = working[working["PoblacionAccionable"]]

faculties = sorted(working["V012_Facultad"].dropna().unique().tolist())
selected_faculties = st.sidebar.multiselect("Facultad", faculties)
working = apply_multiselect_filter(working, "V012_Facultad", selected_faculties)

careers = sorted(working["V013_Carrera"].dropna().unique().tolist())
selected_careers = st.sidebar.multiselect("Carrera", careers)
working = apply_multiselect_filter(working, "V013_Carrera", selected_careers)

cycles = sorted(working["V014_CicloActual"].dropna().astype(int).unique().tolist())
selected_cycles = st.sidebar.multiselect("Ciclo", cycles)
working = apply_multiselect_filter(working, "V014_CicloActual", selected_cycles)

cohorts = sorted(
    working["V003_CohorteIngreso"].dropna().unique().tolist(),
    key=cohort_sort_key,
)
selected_cohorts = st.sidebar.multiselect("Cohorte", cohorts)
working = apply_multiselect_filter(working, "V003_CohorteIngreso", selected_cohorts)

segments = sorted(working["V077_SegmentoRetencion"].dropna().unique().tolist())
selected_segments = st.sidebar.multiselect("Segmento de retención", segments)
working = apply_multiselect_filter(working, "V077_SegmentoRetencion", selected_segments)

min_risk = st.sidebar.slider("Score mínimo de riesgo", 0, 100, 0, 5)
working = working[working["ScoreRiesgoRelativo"] >= min_risk]

if working.empty:
    st.warning("No existen registros para la combinación de filtros seleccionada.")
    st.stop()

# -------------------------
# KPI principales
# -------------------------
full_dropout_rate = data["V075_DesercionBinario"].mean() * 100
high_risk = working["NivelRiesgo"].isin(["Alto", "Crítico"]).sum()
drift_alert_pct = working["AlertaDrift"].mean() * 100
avg_confidence = working["V072_ConfidenceScoreDesercion"].mean() * 100
avg_sentiment = working["V054_SentimientoForoNLP"].mean()
avg_risk = working["ScoreRiesgoRelativo"].mean()

k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Estudiantes monitoreados", f"{len(working):,}")
k2.metric("Score de riesgo medio", f"{avg_risk:.1f}/100")
k3.metric("Riesgo alto o crítico", f"{high_risk:,}", f"{high_risk/len(working)*100:.1f}%")
k4.metric("Alerta de drift", f"{drift_alert_pct:.1f}%", f"umbral > {DRIFT_THRESHOLD:.2f}")
k5.metric("Confidence promedio", f"{avg_confidence:.1f}%")
k6.metric("Deserción histórica", f"{full_dropout_rate:.1f}%")

st.caption(
    "El score mostrado es un índice relativo (percentil de V067 PCA1), no una probabilidad individual de deserción."
)

heat_tab, student_tab, sentiment_tab, mlops_tab, method_tab = st.tabs([
    "🔥 Mapa de riesgo",
    "👤 Scores individuales",
    "💬 Sentimiento NLP",
    "📈 Drift y confidence",
    "🧭 Metodología",
])

# -------------------------
# Tab 1: Mapa de calor
# -------------------------
with heat_tab:
    st.subheader("Mapa de calor de riesgo")
    view = st.radio(
        "Cruce del mapa",
        ["Carrera × ciclo", "Carrera × cohorte"],
        horizontal=True,
    )

    if view == "Carrera × ciclo":
        pivot = working.pivot_table(
            index="V013_Carrera",
            columns="V014_CicloActual",
            values="ScoreRiesgoRelativo",
            aggfunc="mean",
        )
        pivot = pivot.reindex(sorted(pivot.columns), axis=1)
        pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
        x_title = "Ciclo actual"
    else:
        pivot = working.pivot_table(
            index="V013_Carrera",
            columns="V003_CohorteIngreso",
            values="ScoreRiesgoRelativo",
            aggfunc="mean",
        )
        ordered_cols = sorted(pivot.columns.tolist(), key=cohort_sort_key)
        pivot = pivot.reindex(ordered_cols, axis=1)
        pivot = pivot.loc[pivot.mean(axis=1).sort_values(ascending=False).index]
        x_title = "Cohorte de ingreso"

    if pivot.empty:
        st.info("No hay suficiente información para construir el mapa con estos filtros.")
    else:
        fig_heat = px.imshow(
            pivot,
            text_auto=".0f",
            aspect="auto",
            color_continuous_scale="RdYlGn_r",
            zmin=0,
            zmax=100,
            labels={"x": x_title, "y": "Carrera", "color": "Riesgo"},
        )
        fig_heat.update_layout(height=max(520, len(pivot.index) * 28), margin=dict(l=10, r=10, t=20, b=10))
        fig_heat.update_xaxes(side="top")
        st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown("#### Resumen por facultad")
    faculty_summary = (
        working.groupby("V012_Facultad", as_index=False)
        .agg(
            Estudiantes=("V001_StudentID", "count"),
            Riesgo_promedio=("ScoreRiesgoRelativo", "mean"),
            Riesgo_alto_critico=("NivelRiesgo", lambda s: s.isin(["Alto", "Crítico"]).mean() * 100),
            Drift_promedio=("V070_DriftScoreCohorte", "mean"),
            Confidence_promedio=("V072_ConfidenceScoreDesercion", "mean"),
        )
        .sort_values("Riesgo_promedio", ascending=False)
    )
    faculty_summary.columns = ["Facultad", "Estudiantes", "Riesgo promedio", "% alto/crítico", "Drift promedio", "Confidence promedio"]
    st.dataframe(
        faculty_summary.style.format({
            "Riesgo promedio": "{:.1f}",
            "% alto/crítico": "{:.1f}%",
            "Drift promedio": "{:.3f}",
            "Confidence promedio": "{:.1%}",
        }),
        use_container_width=True,
        hide_index=True,
    )

# -------------------------
# Tab 2: Scores individuales
# -------------------------
with student_tab:
    st.subheader("Detalle individual y cola de intervención")
    label_map = {
        row["V001_StudentID"]: (
            f'{row["V001_StudentID"]} | {row["V013_Carrera"]} | '
            f'Ciclo {int(row["V014_CicloActual"])} | Riesgo {row["ScoreRiesgoRelativo"]:.1f}'
        )
        for _, row in working.iterrows()
    }
    selected_student_id = st.selectbox(
        "Buscar estudiante",
        options=working.sort_values("ScoreRiesgoRelativo", ascending=False)["V001_StudentID"].tolist(),
        format_func=lambda value: label_map.get(value, value),
    )
    student = working.loc[working["V001_StudentID"] == selected_student_id].iloc[0]

    left, right = st.columns([1, 2])
    with left:
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=float(student["ScoreRiesgoRelativo"]),
            number={"suffix": "/100", "font": {"size": 36}},
            title={"text": f'Nivel: {student["NivelRiesgo"]}'},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": "#0f2747"},
                "steps": [
                    {"range": [0, 40], "color": "#dcfce7"},
                    {"range": [40, 70], "color": "#fef3c7"},
                    {"range": [70, 85], "color": "#fed7aa"},
                    {"range": [85, 100], "color": "#fecaca"},
                ],
                "threshold": {"line": {"color": "#991b1b", "width": 4}, "value": RISK_THRESHOLD},
            },
        ))
        fig_gauge.update_layout(height=330, margin=dict(l=25, r=25, t=60, b=10))
        st.plotly_chart(fig_gauge, use_container_width=True)

    with right:
        a, b, c, d = st.columns(4)
        a.metric("PPA", f'{student["V017_PPA"]:.2f}')
        b.metric("Mora", f'{student["V026_MoraPensionDias"]:.0f} días')
        c.metric("Asistencia", f'{student["V031_TasaAsistenciaPct"]:.1f}%')
        d.metric("Tutorías recomendadas", f'{student["V078_TutoriasRecomendadas"]:.0f}')
        e, f, g, h = st.columns(4)
        e.metric("Confidence", f'{student["V072_ConfidenceScoreDesercion"]:.1%}')
        f.metric("Drift", f'{student["V070_DriftScoreCohorte"]:.3f}')
        g.metric("Sentimiento", f'{student["V054_SentimientoForoNLP"]:.3f}')
        h.metric("Segmento", str(student["V077_SegmentoRetencion"]))

        st.markdown(f"**Motivos de alerta:** {student['MotivoAlerta']}")
        st.markdown(f"**Intervención sugerida:** {student['AccionRecomendada']}")

        domains = descriptive_risk_domains(student)
        fig_domains = px.bar(
            domains,
            x="Señal de riesgo",
            y="Dimensión",
            orientation="h",
            range_x=[0, 100],
            text="Señal de riesgo",
            color="Señal de riesgo",
            color_continuous_scale="YlOrRd",
        )
        fig_domains.update_traces(texttemplate="%{text:.0f}", textposition="outside")
        fig_domains.update_layout(height=270, coloraxis_showscale=False, margin=dict(l=10, r=20, t=10, b=10))
        st.plotly_chart(fig_domains, use_container_width=True)

    st.markdown("#### Cola priorizada de alertas")
    top_n = st.slider("Número de estudiantes a mostrar", 10, 100, 30, 10)
    alert_queue = (
        working[working["ScoreRiesgoRelativo"] >= RISK_THRESHOLD]
        .sort_values(["ScoreRiesgoRelativo", "V072_ConfidenceScoreDesercion"], ascending=[False, False])
        .head(top_n)
        [[
            "V001_StudentID", "V012_Facultad", "V013_Carrera", "V014_CicloActual",
            "ScoreRiesgoRelativo", "NivelRiesgo", "V072_ConfidenceScoreDesercion",
            "V070_DriftScoreCohorte", "V054_SentimientoForoNLP", "V017_PPA",
            "V026_MoraPensionDias", "V031_TasaAsistenciaPct", "MotivoAlerta",
            "AccionRecomendada", "V078_TutoriasRecomendadas",
        ]]
        .rename(columns={
            "V001_StudentID": "Estudiante", "V012_Facultad": "Facultad", "V013_Carrera": "Carrera",
            "V014_CicloActual": "Ciclo", "ScoreRiesgoRelativo": "Score riesgo",
            "NivelRiesgo": "Nivel", "V072_ConfidenceScoreDesercion": "Confidence",
            "V070_DriftScoreCohorte": "Drift", "V054_SentimientoForoNLP": "Sentimiento",
            "V017_PPA": "PPA", "V026_MoraPensionDias": "Mora días",
            "V031_TasaAsistenciaPct": "Asistencia %", "MotivoAlerta": "Motivo",
            "AccionRecomendada": "Acción sugerida", "V078_TutoriasRecomendadas": "Tutorías",
        })
    )
    st.dataframe(alert_queue, use_container_width=True, hide_index=True, height=420)
    st.download_button(
        "⬇️ Descargar cola de alertas",
        data=alert_queue.to_csv(index=False).encode("utf-8-sig"),
        file_name="UPIE_cola_alertas.csv",
        mime="text/csv",
    )

# -------------------------
# Tab 3: Sentimiento NLP
# -------------------------
with sentiment_tab:
    st.subheader("Sentimiento NLP de foros por semana")
    if working.get("SemanaEsSimulada", pd.Series([False])).any():
        st.warning(
            "El dataset entregado no contiene fecha ni número de semana. Para mostrar el componente semanal exigido, "
            "se creó una semana de monitoreo simulada (1–16) usando el ID del estudiante. Los valores de sentimiento "
            "V054 no fueron modificados. Reemplaza esta variable cuando exista un histórico semanal real."
        )

    weekly = (
        working.groupby("SemanaMonitoreo", as_index=False)
        .agg(
            Sentimiento_medio=("V054_SentimientoForoNLP", "mean"),
            Sentimiento_mediano=("V054_SentimientoForoNLP", "median"),
            Porcentaje_negativo=("V054_SentimientoForoNLP", lambda s: (s < 0).mean() * 100),
            Estudiantes=("V001_StudentID", "count"),
        )
        .sort_values("SemanaMonitoreo")
    )

    c1, c2 = st.columns(2)
    with c1:
        fig_week = go.Figure()
        fig_week.add_trace(go.Scatter(
            x=weekly["SemanaMonitoreo"], y=weekly["Sentimiento_medio"],
            mode="lines+markers", name="Media",
        ))
        fig_week.add_trace(go.Scatter(
            x=weekly["SemanaMonitoreo"], y=weekly["Sentimiento_mediano"],
            mode="lines+markers", name="Mediana",
        ))
        fig_week.add_hline(y=0, line_dash="dash", annotation_text="Neutral")
        fig_week.update_layout(
            title="Evolución semanal del sentimiento",
            xaxis_title="Semana de monitoreo",
            yaxis_title="Sentimiento V054 (-1 a 1)",
            height=390,
        )
        st.plotly_chart(fig_week, use_container_width=True)

    with c2:
        fig_negative = px.bar(
            weekly,
            x="SemanaMonitoreo",
            y="Porcentaje_negativo",
            text_auto=".1f",
            labels={"SemanaMonitoreo": "Semana", "Porcentaje_negativo": "% sentimiento negativo"},
            title="Proporción de sentimiento negativo",
        )
        fig_negative.update_layout(height=390, yaxis_range=[0, max(10, weekly["Porcentaje_negativo"].max() * 1.2)])
        st.plotly_chart(fig_negative, use_container_width=True)

    sentiment_pivot = working.pivot_table(
        index="V012_Facultad",
        columns="SemanaMonitoreo",
        values="V054_SentimientoForoNLP",
        aggfunc="mean",
    )
    fig_sentiment_heat = px.imshow(
        sentiment_pivot,
        text_auto=".2f",
        aspect="auto",
        color_continuous_scale="RdYlGn",
        zmin=-1,
        zmax=1,
        labels={"x": "Semana", "y": "Facultad", "color": "Sentimiento"},
        title="Mapa semanal de sentimiento por facultad",
    )
    fig_sentiment_heat.update_xaxes(side="top")
    fig_sentiment_heat.update_layout(height=430)
    st.plotly_chart(fig_sentiment_heat, use_container_width=True)

# -------------------------
# Tab 4: Drift y confidence
# -------------------------
with mlops_tab:
    st.subheader("Monitoreo de estabilidad del sistema")
    confidence_baseline = data["V072_ConfidenceScoreDesercion"].mean()
    confidence_threshold = confidence_baseline - 0.05

    cohort_monitor = (
        working.groupby("V003_CohorteIngreso", as_index=False)
        .agg(
            Drift_promedio=("V070_DriftScoreCohorte", "mean"),
            Confidence_promedio=("V072_ConfidenceScoreDesercion", "mean"),
            Riesgo_promedio=("ScoreRiesgoRelativo", "mean"),
            Estudiantes=("V001_StudentID", "count"),
        )
    )
    cohort_monitor["orden"] = cohort_monitor["V003_CohorteIngreso"].map(cohort_sort_key)
    cohort_monitor = cohort_monitor.sort_values("orden").drop(columns="orden")

    c1, c2 = st.columns(2)
    with c1:
        fig_drift = px.line(
            cohort_monitor,
            x="V003_CohorteIngreso",
            y="Drift_promedio",
            markers=True,
            labels={"V003_CohorteIngreso": "Cohorte", "Drift_promedio": "Drift promedio"},
            title="Drift por cohorte",
        )
        fig_drift.add_hline(y=DRIFT_THRESHOLD, line_dash="dash", line_color="red", annotation_text="Umbral 0.20")
        fig_drift.update_layout(height=390)
        st.plotly_chart(fig_drift, use_container_width=True)

    with c2:
        fig_conf = px.line(
            cohort_monitor,
            x="V003_CohorteIngreso",
            y="Confidence_promedio",
            markers=True,
            labels={"V003_CohorteIngreso": "Cohorte", "Confidence_promedio": "Confidence promedio"},
            title="Confidence por cohorte",
        )
        fig_conf.add_hline(
            y=confidence_threshold,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Baseline - 5 pp ({confidence_threshold:.2f})",
        )
        fig_conf.update_yaxes(tickformat=".0%")
        fig_conf.update_layout(height=390)
        st.plotly_chart(fig_conf, use_container_width=True)

    scatter_sample = working.sample(min(len(working), 2500), random_state=42)
    fig_scatter = px.scatter(
        scatter_sample,
        x="V070_DriftScoreCohorte",
        y="V072_ConfidenceScoreDesercion",
        color="NivelRiesgo",
        size="ScoreRiesgoRelativo",
        hover_data=["V001_StudentID", "V012_Facultad", "V013_Carrera", "V003_CohorteIngreso"],
        category_orders={"NivelRiesgo": ["Bajo", "Medio", "Alto", "Crítico"]},
        labels={
            "V070_DriftScoreCohorte": "Drift score",
            "V072_ConfidenceScoreDesercion": "Confidence score",
            "NivelRiesgo": "Nivel de riesgo",
        },
        title="Matriz de monitoreo individual: drift vs. confidence",
    )
    fig_scatter.add_vline(x=DRIFT_THRESHOLD, line_dash="dash", line_color="red")
    fig_scatter.add_hline(y=confidence_threshold, line_dash="dash", line_color="red")
    fig_scatter.update_layout(height=530)
    st.plotly_chart(fig_scatter, use_container_width=True)

    cohort_alerts = cohort_monitor[
        (cohort_monitor["Drift_promedio"] > DRIFT_THRESHOLD)
        | (cohort_monitor["Confidence_promedio"] < confidence_threshold)
    ].copy()
    if cohort_alerts.empty:
        st.success("No se detectan cohortes con alerta agregada bajo los umbrales configurados.")
    else:
        st.markdown("#### Cohortes con alerta MLOps")
        cohort_alerts["Alerta"] = np.where(
            (cohort_alerts["Drift_promedio"] > DRIFT_THRESHOLD)
            & (cohort_alerts["Confidence_promedio"] < confidence_threshold),
            "Drift alto + confidence baja",
            np.where(cohort_alerts["Drift_promedio"] > DRIFT_THRESHOLD, "Drift alto", "Confidence baja"),
        )
        st.dataframe(cohort_alerts, use_container_width=True, hide_index=True)

# -------------------------
# Tab 5: Metodología
# -------------------------
with method_tab:
    st.subheader("Criterios metodológicos del dashboard")
    st.markdown(
        """
        **1. Población accionable.** El tablero inicia con estudiantes en estado **Activo** o **Reserva**. Los estados
        Desertor y Egresado permanecen disponibles solo para análisis histórico, evitando convertir un resultado ya
        ocurrido en una falsa señal temprana.

        **2. Score individual.** `ScoreRiesgoRelativo` es el percentil 0–100 de `V067_RiesgoDesercionPCA1`.
        Se interpreta como posición relativa de riesgo dentro de la base, no como probabilidad calibrada.

        **3. Mapa de riesgo.** Se utiliza el promedio del score relativo en los cruces carrera–ciclo y carrera–cohorte.

        **4. Alertas operativas.** Las recomendaciones combinan señales académicas, financieras, de bienestar,
        engagement digital y sentimiento. Son reglas de priorización para tutores, no diagnósticos clínicos.

        **5. Drift y confidence.** Se alerta cuando `V070 > 0.20`. Para confidence se compara cada cohorte contra
        la media global menos 5 puntos porcentuales, porque la base no contiene una serie mensual histórica.

        **6. Sentimiento semanal.** El dataset contiene `V054` pero no una fecha o semana real. El prototipo crea
        una semana simulada únicamente para demostrar el componente visual solicitado; debe reemplazarse al integrar
        datos históricos del LMS.
        """
    )

    quality = pd.DataFrame({
        "Control": [
            "Filas", "Columnas originales", "Valores faltantes", "IDs únicos",
            "Tasa histórica de deserción", "Población accionable",
        ],
        "Resultado": [
            f"{len(data):,}",
            "78 variables V001–V078",
            f"{int(data.filter(regex=r'^V\d{3}_').isna().sum().sum()):,}",
            f"{data['V001_StudentID'].nunique():,}",
            f"{data['V075_DesercionBinario'].mean():.1%}",
            f"{data['PoblacionAccionable'].mean():.1%}",
        ],
    })
    st.dataframe(quality, use_container_width=True, hide_index=True)
