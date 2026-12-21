import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import joblib
import os
import math
from datetime import date
from streamlit_gsheets import GSheetsConnection

# =============================================================================
# 1. إعدادات الصفحة
# =============================================================================
st.set_page_config(
    page_title="ASA-PREDICTION MODEL 3",
    page_icon="🏗️",
    layout="wide"
)

# =============================================================================
# 2. الأسعار الافتراضية ومعاملات LCA
# السعر: EGP/kg | الكربون: kgCO2e/kg | الطاقة: MJ/kg
# أسعار أكتوبر 2026 هي القيم الافتراضية، ويمكن تعديلها من الواجهة.
# المواد ذات القيم الصفرية تحتاج إدخال سعرها ومعاملاتها قبل استخدامها.
# =============================================================================
DEFAULT_MATERIAL_DATA = pd.DataFrame([
    ["Cement",            4.000, 0.8600, 4.6000],
    ["Water",             0.055, 0.0003, 0.0014],
    ["NCA",               0.290, 0.0050, 0.0800],
    ["NFA",               0.130, 0.0050, 0.0800],
    ["RCA",               0.280, 0.0030, 0.0400],
    ["MRCA",              0.440, 0.0040, 0.0600],
    ["RFA",               0.220, 0.0030, 0.0400],
    ["Fly_Ash",           1.650, 0.0200, 0.2500],
    ["Silica_Fume",       0.000, 0.0000, 0.0000],
    ["Metakaolin",       16.500, 0.3300, 3.2500],
    ["GGBFS",             2.750, 0.0520, 0.1000],
    ["RHA",               0.000, 0.0000, 0.0000],
    ["Nylon_Fiber",       0.000, 0.0000, 0.0000],
    ["Basalt_Fiber",      0.000, 0.0000, 0.0000],
    ["Natural_Fiber",     0.000, 0.0000, 0.0000],
    ["SP",              110.000, 0.7200, 40.0000],
], columns=["Material", "Price_EGP_per_kg", "CO2_kg_per_kg", "Energy_MJ_per_kg"])

BASALT_DENSITY = 2650.0  # kg/m3

# =============================================================================
# 3. تسجيل الدخول
# =============================================================================
def check_login():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if not st.session_state.logged_in:
        col_left, col_mid, col_right = st.columns([1, 2, 1])

        with col_left:
            st.image(
                "https://raw.githubusercontent.com/ayasanad14799-coder/ASA-PREDICTION-MODEL3-/main/OIP.jfif",
                width=120
            )

        with col_mid:
            st.markdown("""
                <div style='text-align: center; font-family: "Segoe UI", Tahoma, Geneva, Verdana, sans-serif;'>
                    <h1 style='color: #1E3A8A; margin-bottom: 5px; font-weight: 800;'>ASA-PREDICTION MODEL 3</h1>
                    <h3 style='margin-top: 0px; color: #4B5563; font-weight: 600;'>By: Eng. Aya Mohamed Sanad Aboud</h3>
                    <p style='font-size: 1.15em; color: #374151; font-weight: 500; padding-top: 8px; border-top: 1.5px solid #E5E7EB; display: inline-block;'>
                        M.Sc. Researcher in Structural Engineering
                    </p>
                </div>
            """, unsafe_allow_html=True)

        with col_right:
            st.image(
                "https://raw.githubusercontent.com/ayasanad14799-coder/ASA-PREDICTION-MODEL3-/main/LOGO.png",
                width=120
            )

        st.markdown("<br>", unsafe_allow_html=True)
        st.divider()

        _, login_col, _ = st.columns([1, 1, 1])
        with login_col:
            pwd = st.text_input("🔒 Secure Access: Enter Password", type="password")
            if st.button("Access Dashboard", use_container_width=True):
                if pwd == "ASA2026":
                    st.session_state.logged_in = True
                    st.rerun()
                else:
                    st.error("❌ Invalid Password! Please check and try again.")
        return False

    return True

# =============================================================================
# 4. الهيدر الأكاديمي
# =============================================================================
def show_academic_header():
    col_left, col_mid, col_right = st.columns([1, 3, 1])

    with col_left:
        st.image(
            "https://raw.githubusercontent.com/ayasanad14799-coder/ASA-PREDICTION-MODEL3-/main/LOGO.png",
            width=130
        )

    with col_mid:
        st.markdown("""
            <div style='text-align: center;'>
                <h1 style='color: #1E3A8A; font-size: 42px; font-weight: bold; margin-bottom: 5px;'>
                    ASA-PREDICTION MODEL 3
                </h1>
                <h2 style='color: #D32F2F; font-size: 28px; font-weight: 600; margin-top: 0px; line-height: 1.3;'>
                    Multi-criteria analysis of eco-efficient concrete from Technical, Environmental and Economic aspects
                </h2>
                <hr style='border: 0.5px solid #E5E7EB; width: 70%; margin: 20px auto;'>
                <span style='font-size: 20px; color: #4B5563;'>Prepared by:</span><br>
                <span style='font-size: 24px; font-weight: bold;'>Master's Researcher: Aya Mohammed Sanad Aboud</span><br><br>
                <span style='font-size: 22px; font-weight: bold; color: #4B5563;'>Under the Supervision of:</span><br>
                <span style='font-size: 24px; font-weight: 800; color: #111827;'>Prof. Ahmed Tahwia & Assoc. prof. Asser El-Sheikh</span>
            </div>
        """, unsafe_allow_html=True)

    with col_right:
        st.image(
            "https://raw.githubusercontent.com/ayasanad14799-coder/ASA-PREDICTION-MODEL3-/main/OIP.jfif",
            width=130
        )

    st.divider()

# =============================================================================
# 5. تحميل النماذج
# =============================================================================
@st.cache_resource
def load_assets():
    try:
        models = joblib.load("concrete_model_multi.joblib")
        scaler = joblib.load("scaler_multi.joblib")
        return models, scaler
    except Exception as e:
        st.error(f"Error loading models: {e}. Please ensure files are uploaded.")
        return None, None

# =============================================================================
# 6. حساب أوزان المواد والتحقق من الأسعار والمعاملات
# =============================================================================
def build_material_weights(inputs):
    return {
        "Cement": inputs["Cement"],
        "Water": inputs["Water"],
        "NCA": inputs["NCA"],
        "NFA": inputs["NFA"],
        "RCA": inputs["RCA_Weight"],
        "MRCA": inputs["MRCA_Weight"],
        "RFA": inputs["RFA_Weight"],
        "Fly_Ash": inputs["Fly_Ash"],
        "Silica_Fume": inputs["Silica_Fume"],
        "Metakaolin": inputs["Metakaolin"],
        "GGBFS": inputs["GGBFS"],
        "RHA": inputs["RHA_Weight"],
        "Nylon_Fiber": inputs["Nylon_Fiber"],
        "Basalt_Fiber": inputs["Basalt_Fiber_Weight"],
        "Natural_Fiber": inputs["Natural_Fiber"],
        "SP": inputs["SP"],
    }

def validate_material_data(material_weights, material_data):
    errors = []
    data = material_data.set_index("Material")

    for material, weight in material_weights.items():
        if weight <= 0:
            continue
        if material not in data.index:
            errors.append(f"{material}: material data is missing.")
            continue

        row = data.loc[material]
        if row["Price_EGP_per_kg"] <= 0:
            errors.append(f"{material}: please enter the current market price.")
        if row["CO2_kg_per_kg"] <= 0:
            errors.append(f"{material}: please enter the CO2 factor.")
        if row["Energy_MJ_per_kg"] <= 0:
            errors.append(f"{material}: please enter the energy factor.")

    return errors

def calculate_lca_and_cost(material_weights, material_data, exchange_rate):
    data = material_data.set_index("Material")
    rows = []

    for material, weight in material_weights.items():
        price = float(data.loc[material, "Price_EGP_per_kg"])
        co2_factor = float(data.loc[material, "CO2_kg_per_kg"])
        energy_factor = float(data.loc[material, "Energy_MJ_per_kg"])

        rows.append({
            "Material": material,
            "Weight (kg/m³)": weight,
            "Price (EGP/kg)": price,
            "Cost (EGP/m³)": weight * price,
            "CO2 Factor (kgCO2e/kg)": co2_factor,
            "CO2 (kgCO2e/m³)": weight * co2_factor,
            "Energy Factor (MJ/kg)": energy_factor,
            "Energy (MJ/m³)": weight * energy_factor,
        })

    details = pd.DataFrame(rows)
    total_cost_egp = details["Cost (EGP/m³)"].sum()
    total_cost_usd = total_cost_egp / exchange_rate if exchange_rate > 0 else 0
    total_co2 = details["CO2 (kgCO2e/m³)"].sum()
    total_energy = details["Energy (MJ/m³)"].sum()

    return total_co2, total_energy, total_cost_egp, total_cost_usd, details

# =============================================================================
# 7. محرك التنبؤ والحساب
# Random Forest: CS28 and STS only
# LCA equations: CO2 and Energy
# Market prices: Cost
# =============================================================================
def run_prediction_engine(inputs, material_data, exchange_rate):
    models, scaler = load_assets()
    if models is None or scaler is None:
        return None, ["AI models could not be loaded."]

    material_weights = build_material_weights(inputs)
    errors = validate_material_data(material_weights, material_data)
    if errors:
        return None, errors

    feature_list = [
        inputs["Cement"], inputs["Water"], inputs["W_C"],
        inputs["NCA"], inputs["NFA"],
        inputs["RCA_Weight"], inputs["RCA_P"], inputs["MRCA_P"],
        inputs["RFA_Weight"], inputs["RFA_P"],
        inputs["Fly_Ash"], inputs["Silica_Fume"], inputs["Metakaolin"],
        inputs["GGBFS"], inputs["RHA_P"],
        inputs["Nylon_Fiber"], inputs["Basalt_Fiber_Vol"],
        inputs["Natural_Fiber"], inputs["SP"],
        inputs["Agg_Size"], inputs["Density"]
    ]

    vector = np.array(feature_list, dtype=float).reshape(1, -1)
    vector_scaled = scaler.transform(vector)

    cs28 = float(models["CS_28"].predict(vector_scaled)[0])
    sts = float(models["STS"].predict(vector_scaled)[0])

    co2, energy, cost_egp, cost_usd, details = calculate_lca_and_cost(
        material_weights, material_data, exchange_rate
    )

    fs = 0.62 * math.sqrt(cs28) if cs28 > 0 else 0
    em = (4700 * math.sqrt(cs28)) / 1000 if cs28 > 0 else 0
    cs7 = cs28 * 0.70
    cs90 = cs28 * 1.15

    results = {
        "CS28": cs28,
        "STS": sts,
        "CO2": co2,
        "Energy": energy,
        "FS": fs,
        "EM": em,
        "CS7": cs7,
        "CS90": cs90,
        "Cost_EGP": cost_egp,
        "Cost_USD": cost_usd,
        "Cost": cost_usd,
        "Details": details,
    }
    return results, []

# =============================================================================
# 8. رادار الاستدامة
# =============================================================================
def show_radar_chart(results):
    strength_score = min(results["CS28"] / 80, 1.0)
    eco_score = 1 - min(results["CO2"] / 600, 1.0)
    cost_score = 1 - min(results["Cost_USD"] / 100, 1.0)
    energy_score = 1 - min(results["Energy"] / 3000, 1.0)

    categories = [
        "Structural Strength",
        "CO2 Efficiency",
        "Cost Efficiency",
        "Energy Efficiency"
    ]
    scores = [strength_score, eco_score, cost_score, energy_score]

    fig = go.Figure()
    fig.add_trace(go.Scatterpolar(
        r=scores,
        theta=categories,
        fill="toself",
        name="Mix Sustainability Profile",
        line_color="#1E3A8A",
        marker=dict(size=8)
    ))
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 1], tickformat=".1%")),
        showlegend=False,
        title={"text": "<b>Comprehensive Sustainability Radar</b>", "y": 0.95, "x": 0.5, "xanchor": "center"},
        height=400
    )
    st.plotly_chart(fig, use_container_width=True)

# =============================================================================
# 9. تسجيل النتائج في Google Sheets
# =============================================================================
def log_prediction_to_sheets(inputs, results, price_date, exchange_rate):
    try:
        conn = st.connection("gsheets", type=GSheetsConnection)

        new_row = pd.DataFrame([{
            "Timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
            "Price_Date": str(price_date),
            "Exchange_Rate_EGP_USD": exchange_rate,
            "Cement": inputs["Cement"],
            "Water": inputs["Water"],
            "W_C": inputs["W_C"],
            "NCA": inputs["NCA"],
            "NFA": inputs["NFA"],
            "RCA_Weight": inputs["RCA_Weight"],
            "RCA_P": inputs["RCA_P"],
            "MRCA_Weight": inputs["MRCA_Weight"],
            "MRCA_P": inputs["MRCA_P"],
            "RFA_Weight": inputs["RFA_Weight"],
            "RFA_P": inputs["RFA_P"],
            "Fly_Ash": inputs["Fly_Ash"],
            "Silica_Fume": inputs["Silica_Fume"],
            "Metakaolin": inputs["Metakaolin"],
            "GGBFS": inputs["GGBFS"],
            "RHA_P": inputs["RHA_P"],
            "RHA_Weight": inputs["RHA_Weight"],
            "Nylon_Fiber": inputs["Nylon_Fiber"],
            "Basalt_Fiber_Vol": inputs["Basalt_Fiber_Vol"],
            "Basalt_Fiber_Weight": inputs["Basalt_Fiber_Weight"],
            "Natural_Fiber": inputs["Natural_Fiber"],
            "SP": inputs["SP"],
            "Agg_Size": inputs["Agg_Size"],
            "Density": inputs["Density"],
            "Predicted_CS28": round(results["CS28"], 2),
            "Predicted_STS": round(results["STS"], 2),
            "Calculated_CO2": round(results["CO2"], 2),
            "Calculated_Energy": round(results["Energy"], 2),
            "Calculated_Cost_EGP": round(results["Cost_EGP"], 2),
            "Calculated_Cost_USD": round(results["Cost_USD"], 2),
        }])

        try:
            existing_data = conn.read(worksheet="Predictions_V3", ttl=0)
            if existing_data is not None and not existing_data.empty:
                updated_df = pd.concat([existing_data, new_row], ignore_index=True)
            else:
                updated_df = new_row
        except Exception:
            updated_df = new_row

        conn.update(worksheet="Predictions_V3", data=updated_df)
        st.toast("✅ تم الحفظ في قاعدة البيانات بنجاح", icon="💾")

    except Exception as e:
        st.sidebar.error(f"Logging Error: {e}")

# =============================================================================
# 10. واجهة الأسعار والمدخلات والنتائج
# =============================================================================
def show_input_section():
    st.markdown("### 🏗️ Design Mix Inputs (21 Parameters)")

    if "material_data" not in st.session_state:
        st.session_state.material_data = DEFAULT_MATERIAL_DATA.copy()
    if "material_editor_version" not in st.session_state:
        st.session_state.material_editor_version = 0

    with st.expander(
        "💲 Current Market Prices & LCA Factors - Update prices according to the market on the day of use",
        expanded=False
    ):
        price_col1, price_col2, price_col3 = st.columns(3)

        price_date = price_col1.date_input(
            "Price Date",
            value=date(2026, 10, 1),
            help="Default prices are October 2026 prices. Change the date when updating market prices."
        )
        exchange_rate = price_col2.number_input(
            "Exchange Rate (EGP/USD)",
            min_value=0.01,
            value=55.0,
            step=0.10
        )

        if price_col3.button("Reset October 2026 Defaults", use_container_width=True):
            st.session_state.material_data = DEFAULT_MATERIAL_DATA.copy()
            st.session_state.material_editor_version += 1
            st.rerun()

        st.caption(
            "Edit Price_EGP_per_kg for every material according to the current market. "
            "CO2 and energy factors are LCA factors and normally remain fixed. "
            "Materials with zero values must be completed before use."
        )

        material_data = st.data_editor(
            st.session_state.material_data,
            key=f"material_editor_{st.session_state.material_editor_version}",
            use_container_width=True,
            hide_index=True,
            disabled=["Material"],
            column_config={
                "Material": st.column_config.TextColumn("Material"),
                "Price_EGP_per_kg": st.column_config.NumberColumn(
                    "Price (EGP/kg)", min_value=0.0, format="%.4f"
                ),
                "CO2_kg_per_kg": st.column_config.NumberColumn(
                    "CO2 Factor (kgCO2e/kg)", min_value=0.0, format="%.4f"
                ),
                "Energy_MJ_per_kg": st.column_config.NumberColumn(
                    "Energy Factor (MJ/kg)", min_value=0.0, format="%.4f"
                ),
            }
        )
        st.session_state.material_data = material_data

        csv_data = material_data.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Current Prices & Factors (CSV)",
            data=csv_data,
            file_name=f"material_prices_{price_date}.csv",
            mime="text/csv"
        )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown("##### Binders & Water")
        cement = st.number_input("Cement - Actual After Replacement (kg/m³)", min_value=0.0, value=350.0)
        water = st.number_input("Water (kg/m³)", min_value=0.0, value=175.0)
        w_c = st.number_input("W/C Ratio", min_value=0.0, value=0.5)
        sp = st.number_input("Superplasticizer (kg/m³)", min_value=0.0, value=2.0)
        density = st.number_input("Density (kg/m³)", min_value=0.0, value=2400.0)

    with c2:
        st.markdown("##### Aggregates")
        total_coarse = st.number_input(
            "Total Coarse Aggregate (kg/m³)",
            min_value=0.0,
            value=1000.0,
            help="Total coarse aggregate before deducting RCA and MRCA."
        )
        total_fine = st.number_input(
            "Total Fine Aggregate (kg/m³)",
            min_value=0.0,
            value=700.0,
            help="Total fine aggregate before deducting RFA."
        )
        agg_size = st.number_input("Max Agg Size (mm)", min_value=0.0, value=20.0)

    with c3:
        st.markdown("##### Recycled Aggregates")
        rca_p = st.number_input("RCA (% of Total Coarse)", min_value=0.0, max_value=100.0, value=0.0)
        mrca_p = st.number_input("MRCA (% of Total Coarse)", min_value=0.0, max_value=100.0, value=0.0)
        rfa_w_input = st.number_input(
            "RFA Weight (kg/m³) - Optional",
            min_value=0.0,
            value=0.0,
            help="If entered, this weight is used and RFA percentage is calculated automatically."
        )
        rfa_p_input = st.number_input(
            "RFA (% of Total Fine) - If Weight Is Zero",
            min_value=0.0,
            max_value=100.0,
            value=0.0
        )

        rca_w = total_coarse * rca_p / 100.0
        mrca_w = total_coarse * mrca_p / 100.0
        nca = total_coarse - rca_w - mrca_w

        if rfa_w_input > 0:
            rfa_w = rfa_w_input
            rfa_p = (rfa_w / total_fine * 100.0) if total_fine > 0 else 0.0
        else:
            rfa_p = rfa_p_input
            rfa_w = total_fine * rfa_p / 100.0

        nfa = total_fine - rfa_w

    with c4:
        st.markdown("##### SCMs & Fibers")
        fly_ash = st.number_input("Fly Ash (kg/m³)", min_value=0.0, value=0.0)
        silica = st.number_input("Silica Fume (kg/m³)", min_value=0.0, value=0.0)
        mk = st.number_input("Metakaolin (kg/m³)", min_value=0.0, value=0.0)
        ggbfs = st.number_input("GGBFS (kg/m³)", min_value=0.0, value=0.0)
        rha_p = st.number_input(
            "RHA (% of Total Binder)",
            min_value=0.0,
            max_value=99.0,
            value=0.0,
            help="Cement entered above is the actual cement remaining after replacement."
        )
        nylon = st.number_input("Nylon Fiber (kg/m³)", min_value=0.0, value=0.0)
        basalt_vol = st.number_input("Basalt Fiber Vol (%)", min_value=0.0, value=0.0)
        natural = st.number_input("Natural Fiber (kg/m³)", min_value=0.0, value=0.0)

    other_binder = cement + fly_ash + silica + mk + ggbfs
    rha_w = other_binder * rha_p / (100.0 - rha_p) if rha_p > 0 else 0.0
    total_binder = other_binder + rha_w
    basalt_w = (basalt_vol / 100.0) * 1000.0 * BASALT_DENSITY

    st.info(
        f"💡 **Calculated Net Weights:** "
        f"NCA: **{nca:.1f} kg** | RCA: **{rca_w:.1f} kg** | MRCA: **{mrca_w:.1f} kg** | "
        f"NFA: **{nfa:.1f} kg** | RFA: **{rfa_w:.1f} kg ({rfa_p:.1f}%)** | "
        f"RHA: **{rha_w:.1f} kg** | Total Binder: **{total_binder:.1f} kg** | "
        f"Basalt Fiber: **{basalt_w:.2f} kg**"
    )

    input_errors = []
    if rca_p + mrca_p > 100:
        input_errors.append("RCA% + MRCA% cannot exceed 100%.")
    if nca < 0:
        input_errors.append("Calculated NCA weight is negative.")
    if rfa_w > total_fine:
        input_errors.append("RFA weight cannot exceed total fine aggregate.")
    if nfa < 0:
        input_errors.append("Calculated NFA weight is negative.")
    if exchange_rate <= 0:
        input_errors.append("Exchange rate must be greater than zero.")

    for error in input_errors:
        st.error(error)

    if st.button("🚀 Run Prediction & Analysis", use_container_width=True, disabled=bool(input_errors)):
        inputs = {
            "Cement": cement,
            "Water": water,
            "W_C": w_c,
            "NCA": nca,
            "NFA": nfa,
            "RCA_Weight": rca_w,
            "RCA_P": rca_p,
            "MRCA_Weight": mrca_w,
            "MRCA_P": mrca_p,
            "RFA_Weight": rfa_w,
            "RFA_P": rfa_p,
            "Fly_Ash": fly_ash,
            "Silica_Fume": silica,
            "Metakaolin": mk,
            "GGBFS": ggbfs,
            "RHA_P": rha_p,
            "RHA_Weight": rha_w,
            "Nylon_Fiber": nylon,
            "Basalt_Fiber_Vol": basalt_vol,
            "Basalt_Fiber_Weight": basalt_w,
            "Natural_Fiber": natural,
            "SP": sp,
            "Agg_Size": agg_size,
            "Density": density,
        }

        with st.spinner("Processing AI Models, LCA Calculations & Logging Results..."):
            res, errors = run_prediction_engine(inputs, material_data, exchange_rate)

            if errors:
                st.error("Please complete the following material data before calculation:")
                for error in errors:
                    st.warning(error)

            elif res:
                st.success("✅ Analysis Completed: Hybrid AI-LCA-Economic Model")
                log_prediction_to_sheets(inputs, res, price_date, exchange_rate)

                t_mech, t_env, t_eco, t_details = st.tabs([
                    "🏗️ Mechanical",
                    "🌱 Environmental",
                    "💰 Economic",
                    "📋 Material Breakdown"
                ])

                with t_mech:
                    m1, m2 = st.columns(2)
                    m1.metric("CS 28-days (MPa) [AI Predicted]", f"{res['CS28']:.2f}")
                    m1.metric("Splitting Tensile (MPa) [AI Predicted]", f"{res['STS']:.2f}")
                    m2.metric("Flexural Strength (MPa) [ACI Estimated]", f"{res['FS']:.2f}")
                    m2.metric("Elastic Modulus (GPa) [ACI Estimated]", f"{res['EM']:.2f}")
                    m1.metric("CS 7-days (MPa) [Estimated]", f"{res['CS7']:.2f}")
                    m2.metric("CS 90-days (MPa) [Estimated]", f"{res['CS90']:.2f}")

                with t_env:
                    e1, e2 = st.columns(2)
                    e1.metric("CO2 Footprint (kgCO2e/m³) [LCA Calculated]", f"{res['CO2']:.2f}")
                    e2.metric("Energy Demand (MJ/m³) [LCA Calculated]", f"{res['Energy']:.2f}")
                    st.caption("Calculated as the sum of material weight × LCA factor for all mix constituents.")

                with t_eco:
                    ec1, ec2 = st.columns(2)
                    ec1.metric("Total Material Cost (EGP/m³)", f"{res['Cost_EGP']:.2f}")
                    ec1.metric("Total Material Cost (USD/m³)", f"{res['Cost_USD']:.2f}")
                    ec1.caption(f"Prices date: {price_date} | Exchange rate: {exchange_rate:.2f} EGP/USD")
                    with ec2:
                        show_radar_chart(res)

                with t_details:
                    st.dataframe(
                        res["Details"].style.format({
                            "Weight (kg/m³)": "{:.2f}",
                            "Price (EGP/kg)": "{:.4f}",
                            "Cost (EGP/m³)": "{:.2f}",
                            "CO2 Factor (kgCO2e/kg)": "{:.4f}",
                            "CO2 (kgCO2e/m³)": "{:.2f}",
                            "Energy Factor (MJ/kg)": "{:.4f}",
                            "Energy (MJ/m³)": "{:.2f}",
                        }),
                        use_container_width=True,
                        hide_index=True
                    )

# =============================================================================
# 11. Optimizer
# =============================================================================
def show_optimizer():
    st.header("⚖️ AI-Based Mix Optimizer")
    st.markdown("Searches the 1,617-mix database for optimal eco-efficient alternatives.")
    st.caption("CO2 and Energy shown here are database values used for preliminary screening.")

    target_cs = st.number_input("Target Strength 28d (MPa)", value=40.0)
    tol = st.slider("Tolerance (± MPa)", 1.0, 10.0, 3.0)

    if st.button("Search Database"):
        try:
            df = pd.read_excel("Final_Dataset_Flawless.xlsx")
            filtered = df[
                (df["CS_28"] >= target_cs - tol) &
                (df["CS_28"] <= target_cs + tol)
            ]
            if not filtered.empty:
                top = filtered.sort_values(by=["CO2", "Energy"], ascending=[True, True]).head(5)
                cols = ["Mix_ID", "Cement", "W_C", "CS_28", "CO2", "Energy"]
                available = [c for c in cols if c in top.columns]
                st.dataframe(
                    top[available].style.highlight_min(
                        subset=["CO2", "Energy"],
                        color="#D1FAE5"
                    ),
                    use_container_width=True
                )
            else:
                st.warning("No mixes found in this range. Try increasing the tolerance.")
        except Exception as e:
            st.error(f"Database file error: {e}")

# =============================================================================
# 12. أداء نموذج الذكاء الاصطناعي
# =============================================================================
def show_performance():
    st.header("📈 AI Model Performance & Metrics")
    st.info(
        "Random Forest is used only for compressive and splitting tensile strength. "
        "CO2 and energy are calculated deterministically using LCA factors; therefore, "
        "they are not evaluated as AI prediction targets."
    )

    target_choice = st.selectbox(
        "Select AI Target Parameter for Analysis:",
        ["Compressive Strength (CS_28)", "Tensile Strength (STS)"]
    )

    metrics_data = {
        "Compressive Strength (CS_28)": {
            "r2": "0.97", "rmse": "4.84 MPa", "mae": "3.24 MPa",
            "cv": "0.84", "prefix": "CS_28"
        },
        "Tensile Strength (STS)": {
            "r2": "0.95", "rmse": "0.32 MPa", "mae": "0.18 MPa",
            "cv": "0.76", "prefix": "STS"
        },
    }

    data = metrics_data[target_choice]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Training R² Score", data["r2"])
    c2.metric("Testing RMSE", data["rmse"])
    c3.metric("Testing MAE", data["mae"])
    c4.metric("Cross-Val R² (5-Fold)", data["cv"])

    st.divider()
    st.subheader(f"🔬 Visual Diagnostics: {target_choice}")

    p1, p2 = st.columns(2)
    with p1:
        img_path = f"Performance_Plots/{data['prefix']}_Actual_vs_Predicted.png"
        if os.path.exists(img_path):
            st.image(img_path, caption="Actual vs Predicted", use_container_width=True)
        else:
            st.warning(f"Image not found: {img_path}")

    with p2:
        img_path2 = f"Performance_Plots/{data['prefix']}_Residuals.png"
        if os.path.exists(img_path2):
            st.image(img_path2, caption="Residuals Distribution", use_container_width=True)
        else:
            st.warning(f"Image not found: {img_path2}")

    st.markdown("---")
    img_path3 = f"Performance_Plots/{data['prefix']}_Feature_Importance.png"
    if os.path.exists(img_path3):
        st.image(img_path3, caption="Feature Importance Analysis", use_container_width=True)

# =============================================================================
# 13. Feedback
# =============================================================================
def handle_feedback():
    st.header("📝 User Feedback & Experience")
    st.write("##### ⭐ How accurate do you find these results based on your lab experience?")
    stars = st.feedback("stars")

    st.divider()

    with st.form("feedback_form", clear_on_submit=True):
        st.markdown("##### 📋 Additional Comments")
        col1, col2 = st.columns(2)

        with col1:
            user_name = st.text_input("Full Name (Optional)")
        with col2:
            user_email = st.text_input("Email (Optional)")

        observation = st.text_area("Your Observations & Suggestions", height=150)
        submit = st.form_submit_button("📤 Submit Feedback", use_container_width=True)

        if submit:
            try:
                conn = st.connection("gsheets", type=GSheetsConnection)
                feedback_row = pd.DataFrame([{
                    "Date": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Name": user_name if user_name else "Anonymous",
                    "Email": user_email if user_email else "N/A",
                    "Stars": stars if stars is not None else "Not rated",
                    "Feedback": observation if observation else "No comments"
                }])

                try:
                    existing_f = conn.read(worksheet="Feedback_V3", ttl=0)
                    updated_f = pd.concat([existing_f, feedback_row], ignore_index=True)
                except Exception:
                    updated_f = feedback_row

                conn.update(worksheet="Feedback_V3", data=updated_f)
                st.success("✅ Thank you! Feedback recorded successfully in database.")
                st.balloons()

            except Exception as e:
                st.error(f"Connection Error: {e}")

# =============================================================================
# 14. التوثيق
# =============================================================================
def show_documentation():
    st.header("📚 Technical Documentation & Methodology")
    doc_tabs = st.tabs(["Methodology", "Glossary", "Disclaimer"])

    with doc_tabs[0]:
        st.subheader("Hybrid AI-LCA-Economic Model")
        st.markdown("""
        - **AI Prediction:** Random Forest Regression predicts only 28-day compressive strength and splitting tensile strength.
        - **Database:** 1,617 experimental samples after cleaning and preprocessing.
        - **Validation:** 5-Fold Cross Validation.
        - **Carbon Footprint:** Calculated by life cycle assessment as the sum of each material weight multiplied by its CO2 factor.
        - **Energy Demand:** Calculated as the sum of each material weight multiplied by its embodied-energy factor.
        - **Material Cost:** Calculated from editable current market prices in EGP/kg. The user should update prices and the exchange rate on the day of use.
        - **Default Prices:** October 2026 market prices, with a default exchange rate of 55 EGP/USD.
        - **RHA:** Entered as a percentage of total binder. Cement input represents the actual cement remaining after replacement.
        - **Basalt Fiber:** Entered by volume percentage and converted to weight using a density of 2650 kg/m³.
        - **Derived Mechanical Properties:** Flexural strength and elastic modulus are estimated using ACI relationships.
        """)

        st.latex(r"CO_2=\sum_i m_i \times EF_i")
        st.latex(r"Energy=\sum_i m_i \times EE_i")
        st.latex(r"Cost_{EGP}=\sum_i m_i \times P_i")
        st.latex(r"Cost_{USD}=Cost_{EGP}/Exchange\ Rate")

    with doc_tabs[1]:
        st.subheader("Glossary of Terms")
        st.markdown("""
        - **CS_28:** Compressive strength at 28 days.
        - **STS:** Splitting tensile strength.
        - **LCA:** Life cycle assessment.
        - **CO2 Factor:** Kilograms of CO2-equivalent per kilogram of material.
        - **Energy Factor:** Megajoules of embodied energy per kilogram of material.
        - **RHA:** Rice husk ash.
        - **RCA:** Recycled coarse aggregate.
        - **MRCA:** Mechanically treated recycled coarse aggregate.
        - **RFA:** Recycled fine aggregate.
        - **Radar Chart:** Visual normalization of strength, carbon, energy, and cost efficiency.
        """)

    with doc_tabs[2]:
        st.subheader("Disclaimer")
        st.warning("""
        AI outputs are predictive results based on experimental datasets and should not replace laboratory testing or physical verification.
        Carbon, energy, and cost results depend on the LCA factors, market prices, price date, and exchange rate entered by the user.
        The researcher and the university hold no liability for misuse of these results without professional engineering supervision and compliance with applicable building codes.
        """)

# =============================================================================
# 15. الدالة الرئيسية
# =============================================================================
def main():
    st.markdown("""
        <style>
        .footer {
            position: fixed;
            left: 0;
            bottom: 0;
            width: 100%;
            background-color: #f1f1f1;
            color: #555;
            text-align: center;
            padding: 10px;
            font-size: 14px;
            border-top: 1px solid #e7e7e7;
            z-index: 999;
        }
        </style>
    """, unsafe_allow_html=True)

    if check_login():
        show_academic_header()

        tabs = st.tabs([
            "🏠 Home",
            "🚀 Predictor",
            "⚖️ Optimizer",
            "📈 Performance",
            "📝 Feedback",
            "📚 Docs"
        ])

        with tabs[0]:
            st.markdown("### Welcome to ASA-PREDICTION MODEL 3 Dashboard")
            st.markdown("#### 🎯 Your AI-Powered Tool for Eco-Efficient Concrete Design")

            info_col1, info_col2 = st.columns([2, 1])

            with info_col1:
                st.info("""
                **🔬 About This System:**
                هذا النظام مصمم لدعم اتخاذ القرار في تصميم الخلطات الخرسانية الصديقة للبيئة
                من خلال التحليل المتعدد المعايير للجوانب الفنية والبيئية والاقتصادية.

                **✨ Key Features:**
                - 🤖 Random Forest prediction of compressive and tensile strength
                - 🌱 LCA calculation of carbon footprint and embodied energy
                - 💰 Editable current market prices for all materials
                - ♻️ Eco-efficiency optimization engine
                - 📊 Sustainability radar and material-by-material breakdown
                """)

                st.markdown("##### 🚀 Quick Start Guide:")
                st.markdown("""
                1. Navigate to **🚀 Predictor** tab.
                2. Update material prices, price date, and exchange rate according to the current market.
                3. Enter the concrete mix parameters.
                4. Click **Run Prediction & Analysis**.
                5. Review mechanical, environmental, economic, and material-breakdown results.
                """)

            with info_col2:
                st.markdown("##### 📊 Model Stats")
                st.metric("Database Size", "1,617 samples")
                st.metric("Input Parameters", "21")
                st.metric("AI Outputs", "CS28 & STS")
                st.metric("Validation Method", "5-Fold CV")
                st.success("✅ **Status:** Hybrid Model Loaded & Ready")

        with tabs[1]:
            show_input_section()
        with tabs[2]:
            show_optimizer()
        with tabs[3]:
            show_performance()
        with tabs[4]:
            handle_feedback()
        with tabs[5]:
            show_documentation()

        st.markdown("""
            <div class="footer">
                © 2026 Aya Mohammed Sanad Aboud | Structural Engineering Dept | Mansoura University
            </div>
        """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
