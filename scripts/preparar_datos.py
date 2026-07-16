"""Prepara el dataset que consume el dashboard Streamlit de UPIE.

Uso desde la raíz del repositorio:
    python scripts/preparar_datos.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "data" / "UPIE_dataset.csv"
DICTIONARY_PATH = ROOT / "data" / "UPIE_diccionario.xlsx"
OUTPUT_PATH = ROOT / "upie_dashboard.csv"

REQUIRED_COLUMNS = [
    "V001_StudentID",
    "V003_CohorteIngreso",
    "V007_Genero",
    "V009_NivelSocioeconomico",
    "V012_Facultad",
    "V013_Carrera",
    "V014_CicloActual",
    "V017_PPA",
    "V022_EstadoMatricula",
    "V026_MoraPensionDias",
    "V027_DeudaPendienteMatricula",
    "V031_TasaAsistenciaPct",
    "V033_HorasLMS_Semana",
    "V034_AccesosLMS_Semana",
    "V035_TareasEntregadasPct",
    "V041_IndiceBienestarMental",
    "V045_IndiceEstresPercibido",
    "V052_MinutosVideo_Semana",
    "V054_SentimientoForoNLP",
    "V067_RiesgoDesercionPCA1",
    "V070_DriftScoreCohorte",
    "V072_ConfidenceScoreDesercion",
    "V075_DesercionBinario",
    "V076_RiesgoAcademicoAlto",
    "V077_SegmentoRetencion",
    "V078_TutoriasRecomendadas",
]

NUMERIC_COLUMNS = [
    "V014_CicloActual",
    "V017_PPA",
    "V026_MoraPensionDias",
    "V027_DeudaPendienteMatricula",
    "V031_TasaAsistenciaPct",
    "V033_HorasLMS_Semana",
    "V034_AccesosLMS_Semana",
    "V035_TareasEntregadasPct",
    "V041_IndiceBienestarMental",
    "V045_IndiceEstresPercibido",
    "V052_MinutosVideo_Semana",
    "V054_SentimientoForoNLP",
    "V067_RiesgoDesercionPCA1",
    "V070_DriftScoreCohorte",
    "V072_ConfidenceScoreDesercion",
    "V075_DesercionBinario",
    "V076_RiesgoAcademicoAlto",
    "V078_TutoriasRecomendadas",
]


def ordered_unique(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))


def motivos_y_acciones(row: pd.Series) -> pd.Series:
    motivos: list[str] = []
    acciones: list[str] = []

    if row["V017_PPA"] < 11:
        motivos.append("PPA menor a 11")
        acciones.append("Tutoría académica prioritaria")

    if row["V031_TasaAsistenciaPct"] < 70:
        motivos.append("Asistencia menor a 70%")
        acciones.append("Seguimiento de asistencia")

    if row["V035_TareasEntregadasPct"] < 70:
        motivos.append("Baja entrega de tareas")
        acciones.append("Plan de recuperación académica")

    if row["V026_MoraPensionDias"] > 30 or row["V027_DeudaPendienteMatricula"] > 0:
        motivos.append("Mora o deuda pendiente")
        acciones.append("Orientación financiera")

    if row["V041_IndiceBienestarMental"] < 50 or row["V045_IndiceEstresPercibido"] > 70:
        motivos.append("Alerta de bienestar/estrés")
        acciones.append("Derivación a Bienestar Universitario")

    if row["V033_HorasLMS_Semana"] < 4 or row["V034_AccesosLMS_Semana"] < 8:
        motivos.append("Bajo engagement LMS")
        acciones.append("Contacto de reenganche digital")

    if row["V054_SentimientoForoNLP"] < 0:
        motivos.append("Sentimiento negativo en foros")
        acciones.append("Contacto preventivo del tutor")

    if not motivos:
        motivos = ["Sin señal crítica específica"]
        acciones = ["Monitoreo preventivo"]

    return pd.Series(
        {
            "MotivoAlerta": " | ".join(ordered_unique(motivos)),
            "AccionRecomendada": " | ".join(ordered_unique(acciones)),
        }
    )


def validate_dictionary() -> None:
    if not DICTIONARY_PATH.exists():
        raise FileNotFoundError(f"No se encontró el diccionario: {DICTIONARY_PATH}")

    dictionary = pd.read_excel(DICTIONARY_PATH, sheet_name="Diccionario", header=1)
    if "Código" not in dictionary.columns:
        raise ValueError("La hoja Diccionario no contiene la columna 'Código'.")

    dictionary_codes = set(dictionary["Código"].dropna().astype(str))
    required_codes = {column.split("_", maxsplit=1)[0] for column in REQUIRED_COLUMNS}
    missing_codes = sorted(required_codes - dictionary_codes)
    if missing_codes:
        raise ValueError(f"El diccionario no documenta estas variables: {missing_codes}")


def prepare_data() -> pd.DataFrame:
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"No se encontró el dataset: {DATASET_PATH}")

    validate_dictionary()
    df = pd.read_csv(DATASET_PATH, encoding="utf-8-sig")

    if df.shape[1] != 78:
        raise ValueError(
            f"Se esperaban 78 columnas V001–V078 y se encontraron {df.shape[1]}."
        )

    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Faltan columnas obligatorias: {missing_columns}")

    if df["V001_StudentID"].duplicated().any():
        raise ValueError("Existen IDs de estudiante duplicados.")

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    numeric_errors = df[NUMERIC_COLUMNS].isna().sum()
    numeric_errors = numeric_errors[numeric_errors > 0]
    if not numeric_errors.empty:
        raise ValueError(f"Se detectaron valores no numéricos:\n{numeric_errors}")

    # V067 es un componente PCA de riesgo. Se convierte a percentil 0–100
    # para una lectura operativa; no representa una probabilidad calibrada.
    df["ScoreRiesgoRelativo"] = (
        df["V067_RiesgoDesercionPCA1"].rank(method="average", pct=True) * 100
    ).round(1)

    df["NivelRiesgo"] = pd.cut(
        df["ScoreRiesgoRelativo"],
        bins=[-0.01, 40, 70, 85, 100.01],
        labels=["Bajo", "Medio", "Alto", "Crítico"],
        include_lowest=True,
    ).astype(str)

    # Población con posibilidad de intervención temprana.
    df["PoblacionAccionable"] = df["V022_EstadoMatricula"].isin(
        ["Activo", "Reserva"]
    )

    df["AlertaDrift"] = df["V070_DriftScoreCohorte"] > 0.20
    confidence_threshold = df["V072_ConfidenceScoreDesercion"].mean() - 0.05
    df["AlertaConfianza"] = (
        df["V072_ConfidenceScoreDesercion"] < confidence_threshold
    )

    df["CategoriaSentimiento"] = pd.cut(
        df["V054_SentimientoForoNLP"],
        bins=[-np.inf, 0, 0.25, np.inf],
        labels=["Negativo", "Neutral", "Positivo"],
    ).astype(str)

    # El caso no incluye una fecha/semana histórica. Esta dimensión simulada
    # permite demostrar el gráfico semanal sin alterar V054.
    student_number = pd.to_numeric(
        df["V001_StudentID"].astype(str).str.extract(r"(\d+)", expand=False),
        errors="coerce",
    )
    fallback = pd.Series(np.arange(1, len(df) + 1), index=df.index)
    student_number = student_number.fillna(fallback)
    df["SemanaMonitoreo"] = ((student_number.astype(int) - 1) % 16) + 1
    df["SemanaEsSimulada"] = True

    alertas = df.apply(motivos_y_acciones, axis=1)
    return pd.concat([df, alertas], axis=1)


def main() -> None:
    df = prepare_data()
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"Archivo generado: {OUTPUT_PATH}")
    print(f"Dimensión final: {df.shape[0]:,} filas × {df.shape[1]} columnas")
    print(f"Deserción histórica: {df['V075_DesercionBinario'].mean():.1%}")
    print(f"Población accionable: {df['PoblacionAccionable'].mean():.1%}")
    print(f"Alertas de drift: {df['AlertaDrift'].mean():.1%}")


if __name__ == "__main__":
    main()
