"""Tablero de mando ejecutivo en Streamlit — Caso Coffee Shop (AN74202, Grupo 1, Avance 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import firebase_admin
from firebase_admin import credentials, firestore
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.metrics import precision_score, recall_score, roc_auc_score
import streamlit as st


# =============================================================================
# 1. CONFIGURACIÓN DE PÁGINA Y CONSTANTES DE DISEÑO UNITEC
# =============================================================================
st.set_page_config(
    page_title="Tablero Ejecutivo — Coffee Shop (AN74202)",
    page_icon=":material/coffee:",
    layout="wide",
)

COLOR_AZUL = "#002D72"
COLOR_CYAN = "#00FFFF"
FONDO_BLANCO = "#FFFFFF"


def aplicar_estilo_plotly(
    fig: go.Figure,
    titulo: str,
    titulo_x: str,
    titulo_y: str,
    altura: int = 520,
) -> go.Figure:
    """Aplica el estándar gráfico UNITEC: #002D72/#00FFFF, fondo blanco, sin grilla, 18 pt negrita."""
    fig.update_layout(
        title={
            "text": f"<b>{titulo}</b>",
            "font": {"size": 18, "color": COLOR_AZUL, "family": "Arial"},
            "x": 0.02,
            "xanchor": "left",
        },
        plot_bgcolor=FONDO_BLANCO,
        paper_bgcolor=FONDO_BLANCO,
        font={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
        height=altura,
        margin={"l": 70, "r": 50, "t": 75, "b": 70},
        legend={
            "font": {"size": 18, "color": COLOR_AZUL, "family": "Arial"},
            "bgcolor": FONDO_BLANCO,
            "bordercolor": COLOR_AZUL,
            "borderwidth": 1,
        },
    )
    fig.update_xaxes(
        title_text=f"<b>{titulo_x}</b>",
        title_font={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
        tickfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
        tickprefix="<b>",
        ticksuffix="</b>",
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor=COLOR_AZUL,
        linewidth=2,
    )
    fig.update_yaxes(
        title_text=f"<b>{titulo_y}</b>",
        title_font={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
        tickfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
        tickprefix="<b>",
        ticksuffix="</b>",
        showgrid=False,
        zeroline=False,
        showline=True,
        linecolor=COLOR_AZUL,
        linewidth=2,
    )
    return fig


# =============================================================================
# 2. CONEXIÓN SEGURA A CLOUD FIRESTORE Y LECTURAS EN CACHÉ (TTL = 3600 s)
# =============================================================================
@st.cache_resource
def obtener_cliente_firestore() -> firestore.Client:
    """Inicializa Firebase Admin usando st.secrets['firebase'] o credencial local."""
    if not firebase_admin._apps:
        try:
            tiene_secreto = "firebase" in st.secrets
        except Exception:
            tiene_secreto = False

        if tiene_secreto:
            cred = credentials.Certificate(dict(st.secrets["firebase"]))
        else:
            ruta_local = Path(__file__).resolve().parent / "credenciales" / "CREDENCIALES.json"
            if not ruta_local.is_file():
                raise FileNotFoundError(
                    "No se encontró st.secrets['firebase'] ni credenciales/CREDENCIALES.json."
                )
            cred = credentials.Certificate(str(ruta_local))
        firebase_admin.initialize_app(cred)
    return firestore.client()


@st.cache_data(ttl=3600)
def leer_documento(coleccion: str, documento: str) -> dict[str, Any]:
    """Lee un documento puntual desde Cloud Firestore."""
    db = obtener_cliente_firestore()
    snap = db.collection(coleccion).document(documento).get()
    return snap.to_dict() or {}


@st.cache_data(ttl=3600)
def leer_tabla_avance3(documento: str) -> pd.DataFrame:
    """Lee un documento de la colección 'avance3' y devuelve su lista 'filas' como DataFrame."""
    data = leer_documento("avance3", documento)
    return pd.DataFrame(data.get("filas", []))


@st.cache_data(ttl=3600)
def leer_coleccion_bloques(coleccion: str, clave_lista: str = "clientes") -> pd.DataFrame:
    """Lee todos los bloques de una colección (ignorando '_init') y concatena sus registros."""
    db = obtener_cliente_firestore()
    registros: list[dict[str, Any]] = []
    for snap in db.collection(coleccion).stream():
        if snap.id == "_init":
            continue
        data = snap.to_dict() or {}
        registros.extend(data.get(clave_lista, []))
    return pd.DataFrame(registros)


# =============================================================================
# 3. PESTAÑA 1: AUDITORÍA Y DIAGNÓSTICO
# =============================================================================
def render_tab_auditoria() -> None:
    """Muestra trazabilidad SHA-256, calidad de datos, fuga y churn por ciudad."""
    aud1 = leer_documento("auditoria", "avance1_gobernanza")
    aud2 = leer_documento("auditoria", "avance2_modelo")
    aud3 = leer_documento("auditoria", "avance3_operacionalizacion")
    df_hist = leer_coleccion_bloques("historico", "clientes")

    st.subheader("Trazabilidad criptográfica (SHA-256) y gobernanza")
    hashes_av2 = aud2.get("hashes", {})
    df_hashes = pd.DataFrame(
        [
            {"Artefacto": "CSV crudo de entrenamiento (Avance 1)", "SHA-256": aud1.get("sha256_training_csv", "N/D")},
            {"Artefacto": "Parquet gobernado (Avance 1)", "SHA-256": aud1.get("sha256_dato_gobernado_parquet", "N/D")},
            {"Artefacto": "Modelo congelado GBT Escenario B", "SHA-256": aud3.get("sha256_modelo", hashes_av2.get("modelo_final_joblib_sha256", "N/D"))},
        ]
    )
    st.dataframe(df_hashes, width="stretch", hide_index=True)

    c1, c2, c3 = st.columns(3)
    c1.metric("Tasa base de churn", f"{float(aud1.get('tasa_base_churn_pct', 20.56)):.2f} %")
    c2.metric("Filas gobernadas", f"{int(aud1.get('filas_despues', 29809)):,}")
    c3.metric("Imputación ganadora", str(aud1.get("estrategia_imputacion_ganadora", "N/D")))

    col_izq, col_der = st.columns(2)
    with col_izq:
        st.subheader("Pérdida oculta / nulidad por variable")
        perdida_dict = aud1.get("porcentaje_perdida_por_variable", {})
        df_perdida = pd.DataFrame(
            [{"Variable": k, "Pérdida (%)": round(float(v), 2)} for k, v in perdida_dict.items()]
        ).sort_values("Pérdida (%)", ascending=False)
        st.dataframe(df_perdida, width="stretch", hide_index=True)

    with col_der:
        st.subheader("Veredictos de fuga de información")
        fuga_dict = aud1.get("veredictos_fuga", {})
        df_fuga = pd.DataFrame(
            [{"Variable / Regla": k, "Veredicto": str(v)} for k, v in fuga_dict.items()]
        )
        st.dataframe(df_fuga, width="stretch", hide_index=True)

    st.subheader("Tasa real de churn por ciudad (datos históricos gobernados)")
    df_ciudad_hist = (
        df_hist.groupby("city", as_index=False)
        .agg(clientes=("custid", "count"), churn_pct=("churn", lambda s: float(s.mean()) * 100.0))
        .sort_values("churn_pct", ascending=False)
    )
    fig = go.Figure(
        go.Bar(
            x=df_ciudad_hist["city"],
            y=df_ciudad_hist["churn_pct"],
            marker={"color": COLOR_AZUL, "line": {"color": COLOR_CYAN, "width": 2}},
            text=[f"<b>{v:.2f} %</b>" for v in df_ciudad_hist["churn_pct"]],
            textposition="outside",
            textfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
            cliponaxis=False,
        )
    )
    fig.update_yaxes(range=[0, float(df_ciudad_hist["churn_pct"].max()) * 1.22])
    fig = aplicar_estilo_plotly(fig, "Tasa real de churn por ciudad (%)", "Ciudad", "Tasa de churn (%)")
    st.plotly_chart(fig, width="stretch")


# =============================================================================
# 4. PESTAÑA 2: INTELIGENCIA DEL MODELO
# =============================================================================
def render_tab_inteligencia() -> None:
    """Muestra métricas del modelo congelado, motores, simulación de palancas e hipótesis."""
    mod = leer_documento("modelos", "gbt_escenario_B_v1")
    met = mod.get("metricas_test", {})
    cal = mod.get("calibracion", {})

    st.subheader("Desempeño del modelo congelado en prueba (GBT Escenario B)")
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("AUC-ROC", f"{float(met.get('roc_auc', 0.0)):.4f}")
    k2.metric("Recall", f"{float(met.get('recall', 0.0)) * 100:.2f} %")
    k3.metric("Precisión", f"{float(met.get('precision', 0.0)) * 100:.2f} %")
    k4.metric("F1-Score", f"{float(met.get('f1', 0.0)):.4f}")
    k5.metric("Brier calibrado", f"{float(cal.get('brier_calibrado', 0.0)):.4f}")

    df_motores = leer_tabla_avance3("motores_estrategicos").sort_values("pct_total", ascending=True)
    colores_barras = [COLOR_CYAN if t == "palanca" else COLOR_AZUL for t in df_motores["tipo_motor"]]

    fig_mot = go.Figure(
        go.Bar(
            x=df_motores["pct_total"],
            y=df_motores["nombre_es"],
            orientation="h",
            marker={"color": colores_barras, "line": {"color": COLOR_AZUL, "width": 1.8}},
            text=[f"<b>{v:.2f} %</b>" for v in df_motores["pct_total"]],
            textposition="outside",
            textfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
            cliponaxis=False,
        )
    )
    fig_mot.update_xaxes(range=[0, float(df_motores["pct_total"].max()) * 1.20])
    fig_mot = aplicar_estilo_plotly(
        fig_mot,
        "Motores del abandono: señales (azul marino) vs. palancas (cyan)",
        "Participación en importancia por permutación (%)",
        "Variable",
        altura=560,
    )
    st.plotly_chart(fig_mot, width="stretch")

    st.subheader("Simulación asociativa de palancas (activación de 0 a 1 en prueba)")
    df_whatif = leer_tabla_avance3("palancas_whatif")
    fig_wi = go.Figure()
    fig_wi.add_trace(
        go.Bar(
            name="<b>Antes (palanca = 0)</b>",
            x=df_whatif["nombre_es"],
            y=df_whatif["prob_media_antes_pct"],
            marker={"color": COLOR_AZUL, "line": {"color": COLOR_AZUL, "width": 1.5}},
            text=[f"<b>{v:.2f} %</b>" for v in df_whatif["prob_media_antes_pct"]],
            textposition="outside",
            textfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
            cliponaxis=False,
        )
    )
    fig_wi.add_trace(
        go.Bar(
            name="<b>Después (palanca = 1)</b>",
            x=df_whatif["nombre_es"],
            y=df_whatif["prob_media_despues_pct"],
            marker={"color": COLOR_CYAN, "line": {"color": COLOR_AZUL, "width": 1.8}},
            text=[
                f"<b>{d:.2f} % ({c:+.2f} pp)</b>"
                for d, c in zip(df_whatif["prob_media_despues_pct"], df_whatif["cambio_medio_pp"])
            ],
            textposition="outside",
            textfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
            cliponaxis=False,
        )
    )
    fig_wi.update_layout(barmode="group")
    fig_wi.update_yaxes(range=[0, float(df_whatif["prob_media_antes_pct"].max()) * 1.25])
    fig_wi = aplicar_estilo_plotly(
        fig_wi,
        "Impacto asociativo de activar cada palanca",
        "Palanca accionable",
        "Probabilidad media de churn (%)",
    )
    st.plotly_chart(fig_wi, width="stretch")
    st.dataframe(df_whatif, width="stretch", hide_index=True)

    st.subheader("Cierre de hipótesis H1 a H8")
    df_hip = leer_tabla_avance3("cierre_hipotesis")
    st.dataframe(df_hip, width="stretch", hide_index=True)


# =============================================================================
# 5. PESTAÑA 3: MONETIZACIÓN Y PRESCRIPCIÓN
# =============================================================================
def render_tab_monetizacion(
    df_mon: pd.DataFrame,
    df_plan: pd.DataFrame,
    df_presc: pd.DataFrame,
) -> None:
    """Muestra exposición financiera, deciles, sensibilidad, segmentos y tabla de prescripción."""
    r_mon = df_mon.iloc[0]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Revenue at Risk mensual", f"USD {float(r_mon['revenue_at_risk_mensual_usd']):,.2f}")
    m2.metric("Revenue at Risk anual", f"USD {float(r_mon['revenue_at_risk_anual_usd']):,.2f}")
    m3.metric("LTV expuesto (Blattberg)", f"USD {float(r_mon['ltv_expuesto_usd']):,.2f}")
    m4.metric("% LTV expuesto", f"{float(r_mon['pct_ltv_expuesto']):.2f} %")

    # Deciles y ciudad
    df_dec = leer_tabla_avance3("deciles_riesgo").sort_values("decil_riesgo")
    df_ciu = leer_tabla_avance3("riesgo_ciudad").sort_values("revenue_at_risk_mensual_usd", ascending=False)

    # Deciles y ciudad a lo ancho completo para que las etiquetas en USD no se encimen
    col_d, col_c = st.container(), st.container()
    with col_d:
        fig_dec = go.Figure()
        fig_dec.add_trace(
            go.Bar(
                name="<b>RaR mensual (USD)</b>",
                x=[f"D{int(d)}" for d in df_dec["decil_riesgo"]],
                y=df_dec["revenue_at_risk_mensual_usd"],
                marker={"color": COLOR_AZUL, "line": {"color": COLOR_AZUL, "width": 1.2}},
                text=[f"<b>${v / 1000:,.1f}k</b>" for v in df_dec["revenue_at_risk_mensual_usd"]],
                textposition="outside",
                textfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
                cliponaxis=False,
            )
        )
        fig_dec.add_trace(
            go.Scatter(
                name="<b>Tasa real prueba (%)</b>",
                x=[f"D{int(d)}" for d in df_dec["decil_riesgo"]],
                y=df_dec["tasa_real_churn_test_pct"],
                yaxis="y2",
                mode="lines+markers",
                line={"color": COLOR_CYAN, "width": 3},
                marker={"color": COLOR_CYAN, "size": 9, "line": {"color": COLOR_AZUL, "width": 2}},
            )
        )
        fig_dec.update_layout(
            yaxis={"range": [0, float(df_dec["revenue_at_risk_mensual_usd"].max()) * 1.28]},
            yaxis2={"overlaying": "y", "side": "right"},
        )
        fig_dec = aplicar_estilo_plotly(fig_dec, "Deciles de riesgo y tasa real en prueba", "Decil", "RaR mensual (USD)")
        # El eje derecho se configura después del estilo para que conserve su propio título.
        # Su escala llega al doble de la tasa máxima para que la línea pase por dentro de las barras
        # y no tape las etiquetas en USD; solo se muestran marcas hasta 80 %.
        fig_dec.update_layout(
            yaxis2={
                "title": {"text": "<b>Tasa real prueba (%)</b>", "font": {"size": 18, "color": COLOR_AZUL, "family": "Arial"}},
                "tickfont": {"size": 18, "color": COLOR_AZUL, "family": "Arial"},
                "tickprefix": "<b>",
                "ticksuffix": " %</b>",
                "tickvals": [0, 20, 40, 60, 80],
                "range": [0, float(df_dec["tasa_real_churn_test_pct"].max()) * 2.0],
                "showgrid": False,
                "zeroline": False,
                "showline": True,
                "linecolor": COLOR_AZUL,
                "linewidth": 2,
            },
            legend={"x": 0.55, "y": 0.98},
        )
        fig_dec.update_traces(constraintext="none", selector={"type": "bar"})
        st.plotly_chart(fig_dec, width="stretch")

    with col_c:
        fig_ciu = go.Figure(
            go.Bar(
                x=df_ciu["city"],
                y=df_ciu["revenue_at_risk_mensual_usd"],
                marker={"color": COLOR_AZUL, "line": {"color": COLOR_CYAN, "width": 2}},
                text=[f"<b>USD {v:,.0f}</b>" for v in df_ciu["revenue_at_risk_mensual_usd"]],
                textposition="outside",
                textfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
                cliponaxis=False,
            )
        )
        fig_ciu.update_yaxes(range=[0, float(df_ciu["revenue_at_risk_mensual_usd"].max()) * 1.22])
        fig_ciu = aplicar_estilo_plotly(fig_ciu, "Revenue at Risk mensual por ciudad", "Ciudad", "RaR mensual (USD)")
        st.plotly_chart(fig_ciu, width="stretch")

    # ROI del plan final y sensibilidad interactiva
    col_roi, col_sens = st.columns(2)
    with col_roi:
        colores_plan = [COLOR_CYAN if "Híbrida" in str(r) else COLOR_AZUL for r in df_plan["regla"]]
        etiquetas_cortas = [
            "Plan final (híbrida)" if "Híbrida" in str(r)
            else ("Por probabilidad" if str(r).startswith("b.") else "Por pérdida esperada")
            for r in df_plan["regla"]
        ]
        fig_plan = go.Figure(
            go.Bar(
                x=etiquetas_cortas,
                y=df_plan["roi_margen_anual_pct"],
                marker={"color": colores_plan, "line": {"color": COLOR_AZUL, "width": 2}},
                text=[f"<b>{v:.2f} %</b>" for v in df_plan["roi_margen_anual_pct"]],
                textposition="outside",
                textfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
                cliponaxis=False,
            )
        )
        fig_plan.update_yaxes(range=[0, float(df_plan["roi_margen_anual_pct"].max()) * 1.22])
        fig_plan = aplicar_estilo_plotly(fig_plan, "ROI conservador (margen anual) por regla", "Regla de contacto", "ROI (%)")
        st.plotly_chart(fig_plan, width="stretch")

    with col_sens:
        st.subheader("Simulador de sensibilidad del ROI")
        st.caption("Calculado sobre la regla por pérdida esperada (script 17); ajustá la efectividad y el costo por contacto.")
        df_sens = leer_tabla_avance3("sensibilidad")
        ef_opciones = sorted(df_sens["efectividad_pct"].unique().tolist())
        cp_opciones = sorted(df_sens["costo_proporcional_usd"].unique().tolist())

        ef_sel = st.select_slider("Efectividad de retención (%)", options=ef_opciones, value=25.0)
        cp_sel = st.select_slider("Costo proporcional por contacto (USD)", options=cp_opciones, value=12.0)

        fila_s = df_sens.loc[
            (df_sens["efectividad_pct"] == ef_sel) & (df_sens["costo_proporcional_usd"] == cp_sel)
        ].iloc[0]
        s1, s2 = st.columns(2)
        s1.metric("ROI margen anual", f"{float(fila_s['roi_margen_anual_pct']):.2f} %")
        s2.metric("ROI LTV Blattberg", f"{float(fila_s['roi_ltv_pct']):.2f} %")
        s3, s4 = st.columns(2)
        s3.metric("Costo total campaña", f"USD {float(fila_s['costo_total_usd']):,.2f}")
        s4.metric("Equilibrio (margen anual)", f"{float(fila_s['efectividad_equilibrio_margen_pct']):.2f} %")

    # Segmentos y catálogo de tácticas
    st.subheader("Segmentos de riesgo y catálogo de tácticas")
    df_seg = leer_tabla_avance3("resumen_segmentos")
    fig_seg = go.Figure()
    fig_seg.add_trace(
        go.Bar(
            name="<b>% de clientes</b>",
            x=df_seg["segmento"],
            y=df_seg["pct_cartera"],
            marker={"color": COLOR_AZUL, "line": {"color": COLOR_AZUL, "width": 1.5}},
            text=[f"<b>{v:.2f} %</b>" for v in df_seg["pct_cartera"]],
            textposition="outside",
            textfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
            cliponaxis=False,
        )
    )
    fig_seg.add_trace(
        go.Bar(
            name="<b>% del Revenue at Risk</b>",
            x=df_seg["segmento"],
            y=df_seg["pct_rar_cartera"],
            marker={"color": COLOR_CYAN, "line": {"color": COLOR_AZUL, "width": 1.8}},
            text=[f"<b>{v:.2f} %</b>" for v in df_seg["pct_rar_cartera"]],
            textposition="outside",
            textfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
            cliponaxis=False,
        )
    )
    fig_seg.update_layout(barmode="group")
    fig_seg.update_yaxes(range=[0, float(max(df_seg["pct_cartera"].max(), df_seg["pct_rar_cartera"].max())) * 1.24])
    fig_seg = aplicar_estilo_plotly(fig_seg, "Segmentos: % de clientes vs. % de Revenue at Risk", "Segmento", "Participación (%)")
    st.plotly_chart(fig_seg, width="stretch")

    df_cat = leer_tabla_avance3("catalogo_tacticas")
    st.dataframe(df_cat, width="stretch", hide_index=True)

    # Tabla de prescripción por cliente con filtros y descarga
    st.subheader("Prescripción accionable por cliente")
    f1, f2, f3, f4, f5 = st.columns(5)
    seg_filtro = f1.multiselect("Segmento", sorted(df_presc["segmento"].unique().tolist()), default=[])
    ciu_filtro = f2.multiselect("Ciudad", sorted(df_presc["city"].unique().tolist()), default=[])
    val_filtro = f3.multiselect("Nivel de valor", sorted(df_presc["nivel_valor"].unique().tolist()), default=[])
    cont_filtro = f4.selectbox("Contactar campaña", ["Todos", "Sí (1)", "No (0)"])
    busq_custid = f5.text_input("Buscar custid", value="").strip()

    df_filt = df_presc.copy()
    if seg_filtro:
        df_filt = df_filt.loc[df_filt["segmento"].isin(seg_filtro)]
    if ciu_filtro:
        df_filt = df_filt.loc[df_filt["city"].isin(ciu_filtro)]
    if val_filtro:
        df_filt = df_filt.loc[df_filt["nivel_valor"].isin(val_filtro)]
    if cont_filtro == "Sí (1)":
        df_filt = df_filt.loc[df_filt["contactar_campana"] == 1]
    elif cont_filtro == "No (0)":
        df_filt = df_filt.loc[df_filt["contactar_campana"] == 0]
    if busq_custid:
        df_filt = df_filt.loc[df_filt["custid"].astype(str).str.contains(busq_custid, case=False, na=False)]

    df_filt = df_filt.sort_values("prioridad", ascending=True)
    st.caption(f"Mostrando {len(df_filt):,} de {len(df_presc):,} clientes | Contactados en campaña: {int(df_filt['contactar_campana'].sum()):,}")
    st.dataframe(df_filt.head(500), width="stretch", hide_index=True)

    csv_bytes = df_filt.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Descargar lista filtrada (CSV)",
        data=csv_bytes,
        file_name="prescripcion_filtrada.csv",
        mime="text/csv",
        width="content",
    )


# =============================================================================
# 6. PESTAÑA 4: PREDICCIONES CIEGAS
# =============================================================================
def calcular_psi(ref_probs: np.ndarray, cur_probs: np.ndarray, n_bins: int = 10) -> float:
    """Calcula el Population Stability Index (PSI) con 10 deciles de la referencia."""
    cuantiles = np.linspace(0.0, 1.0, n_bins + 1)
    bordes = np.unique(np.quantile(ref_probs, cuantiles))
    bordes[0] = -np.inf
    bordes[-1] = np.inf

    ref_cnt, _ = np.histogram(ref_probs, bins=bordes)
    cur_cnt, _ = np.histogram(cur_probs, bins=bordes)

    eps = 1e-6
    ref_pct = np.maximum(ref_cnt / max(len(ref_probs), 1), eps)
    cur_pct = np.maximum(cur_cnt / max(len(cur_probs), 1), eps)
    return float(np.sum((cur_pct - ref_pct) * np.log(cur_pct / ref_pct)))


def render_tab_predicciones_ciegas() -> None:
    """Monitorea la prueba ciega de la defensa frente a la distribución de referencia."""
    df_ref = leer_coleccion_bloques("puntajes", "clientes")
    # Lectura sin caché: la prueba ciega se carga en vivo durante la defensa
    if st.button("Actualizar predicciones ciegas"):
        st.rerun()
    db = obtener_cliente_firestore()
    registros_ciegos: list[dict[str, Any]] = []
    for snap in db.collection("predicciones_ciegas").stream():
        if snap.id == "_init":
            continue
        registros_ciegos.extend((snap.to_dict() or {}).get("clientes", []))
    df_ciegas = pd.DataFrame(registros_ciegos)

    if df_ciegas.empty:
        st.info("Vista pendiente, se activa en la prueba ciega de la defensa.")
        st.subheader("Distribución de referencia de probabilidad calibrada en prueba (n = 5,962)")
        cuentas, bordes = np.histogram(df_ref["probabilidad"].astype(float), bins=10, range=(0.0, 1.0))
        etiquetas = [f"{int(bordes[i]*100)}–{int(bordes[i+1]*100)}%" for i in range(len(cuentas))]
        fig_ref = go.Figure(
            go.Bar(
                x=etiquetas,
                y=cuentas,
                marker={"color": COLOR_AZUL, "line": {"color": COLOR_CYAN, "width": 1.8}},
                text=[f"<b>{int(c):,}</b>" for c in cuentas],
                textposition="outside",
                textfont={"size": 18, "color": COLOR_AZUL, "family": "Arial"},
                cliponaxis=False,
            )
        )
        fig_ref.update_yaxes(range=[0, float(cuentas.max()) * 1.22])
        fig_ref = aplicar_estilo_plotly(
            fig_ref,
            "Distribución de referencia de probabilidad en prueba",
            "Tramo de probabilidad calibrada",
            "Clientes",
        )
        st.plotly_chart(fig_ref, width="stretch")
        return

    # Cuando existan predicciones ciegas
    col_prob = "probabilidad" if "probabilidad" in df_ciegas.columns else "prob_churn"
    probs_ciegas = df_ciegas[col_prob].astype(float).to_numpy()
    probs_ref = df_ref["probabilidad"].astype(float).to_numpy()

    psi = calcular_psi(probs_ref, probs_ciegas, n_bins=10)
    estado_psi = "Estable (< 0.10)" if psi < 0.10 else ("Vigilancia (0.10–0.25)" if psi <= 0.25 else "Alerta (> 0.25)")
    churn_esperado = float(probs_ciegas.sum())
    tasa_estimada = float(probs_ciegas.mean()) * 100.0

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Clientes ciegos", f"{len(df_ciegas):,}")
    c2.metric("PSI vs. prueba", f"{psi:.4f}", delta=estado_psi)
    c3.metric("Churn esperado", f"{churn_esperado:,.1f}")
    c4.metric("Tasa estimada", f"{tasa_estimada:.2f} %")

    seg_ciego = np.where(probs_ciegas >= 0.50, "Crítico", np.where(probs_ciegas >= 0.20, "Vulnerable", "Leal"))
    df_seg_c = pd.Series(seg_ciego).value_counts().reset_index()
    df_seg_c.columns = ["Segmento", "Clientes"]
    st.dataframe(df_seg_c, width="stretch", hide_index=True)

    col_real = next((c for c in ("churn", "churn_real") if c in df_ciegas.columns), None)
    if col_real is not None and not df_ciegas[col_real].isna().all():
        y_true = df_ciegas[col_real].astype(int).to_numpy()
        auc_c = roc_auc_score(y_true, probs_ciegas)
        # La clase oficial sale de modelo_clasificacion (umbral 0.50), igual que en el Avance 2
        if "clase_predicha" in df_ciegas.columns:
            y_pred = df_ciegas["clase_predicha"].astype(int).to_numpy()
        else:
            y_pred = (probs_ciegas >= 0.50).astype(int)
        rec_c = recall_score(y_true, y_pred) * 100.0
        prec_c = precision_score(y_true, y_pred, zero_division=0) * 100.0
        m1, m2, m3 = st.columns(3)
        m1.metric("AUC-ROC en prueba ciega", f"{auc_c:.4f}")
        m2.metric("Recall (umbral 0.50)", f"{rec_c:.2f} %")
        m3.metric("Precisión (umbral 0.50)", f"{prec_c:.2f} %")


# =============================================================================
# 7. ORQUESTACIÓN PRINCIPAL DEL TABLERO
# =============================================================================
def main() -> None:
    """Renderiza el encabezado ejecutivo, los 4 KPI y las 4 pestañas de análisis."""
    st.title("Tablero de mando ejecutivo, Coffee Shop (Retail/Loyalty)")
    st.caption("Proyecto final AN74202 | Grupo 1 | Avance 3 | Fuente exclusiva: Cloud Firestore")

    df_mon = leer_tabla_avance3("monetizacion_resumen")
    df_plan = leer_tabla_avance3("plan_final_roi")
    df_presc = leer_coleccion_bloques("prescripcion", "clientes")
    aud1 = leer_documento("auditoria", "avance1_gobernanza")

    r_mon = df_mon.iloc[0]
    fila_hib = df_plan.loc[df_plan["regla"].str.contains("Híbrida", na=False)].iloc[0]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Clientes en cartera", f"{int(r_mon['total_clientes']):,}")
    k2.metric("Tasa de churn", f"{float(aud1.get('tasa_base_churn_pct', 20.56)):.2f} %")
    k3.metric("Revenue at Risk mensual", f"USD {float(r_mon['revenue_at_risk_mensual_usd']):,.2f}")
    k4.metric("ROI conservador plan final", f"{float(fila_hib['roi_margen_anual_pct']):.2f} %")

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Auditoría y diagnóstico",
            "Inteligencia del modelo",
            "Monetización y prescripción",
            "Predicciones ciegas",
        ]
    )

    with tab1:
        render_tab_auditoria()
    with tab2:
        render_tab_inteligencia()
    with tab3:
        render_tab_monetizacion(df_mon, df_plan, df_presc)
    with tab4:
        render_tab_predicciones_ciegas()


if __name__ == "__main__":
    main()
