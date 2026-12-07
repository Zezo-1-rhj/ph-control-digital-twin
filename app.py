
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="pH Control Module - Digital Twin",
    page_icon="🧪",
    layout="wide"
)

st.title("🧪 Automated pH Control Module — Digital Twin")
st.caption(
    "Department of Chemical Engineering, PIEAS | "
    "Process Instrumentation & Control Lab"
)

st.markdown("""
This model represents a **batch neutralization process**:
water filling → acid addition → controlled base addition.
""")

# --------------------------------------------------
# CHEMICAL EQUILIBRIUM MODEL
# --------------------------------------------------

KA = 1.77e-4       # Formic acid dissociation constant at ~25°C
KW = 1.0e-14       # Water dissociation constant


def calculate_pH(total_acid, sodium_concentration):
    """
    Calculate pH from the charge balance for formic acid + NaOH.

    total_acid: analytical formic acid concentration (mol/L)
    sodium_concentration: sodium concentration (mol/L)
    """

    if total_acid <= 0 and sodium_concentration <= 0:
        return 7.0

    # Charge balance:
    # H + Na = Kw/H + (CA*Ka)/(Ka + H)

    def charge_balance(h):
        return (
            h + sodium_concentration
            - KW / h
            - total_acid * KA / (KA + h)
        )

    # Bisection over a logarithmic hydrogen-ion range
    low = 1e-16
    high = 1.0

    for _ in range(150):
        mid = (low + high) / 2

        if charge_balance(mid) > 0:
            high = mid
        else:
            low = mid

    h = (low + high) / 2
    return -np.log10(h)


# --------------------------------------------------
# SIDEBAR: PROCESS PARAMETERS
# --------------------------------------------------

st.sidebar.header("1. Tank and Preparation")

tank_capacity = st.sidebar.number_input(
    "Estimated maximum tank capacity (L)",
    min_value=1.0,
    max_value=100.0,
    value=10.0,
    step=0.5
)

initial_water = st.sidebar.slider(
    "Initial water volume (L)",
    min_value=0.1,
    max_value=float(tank_capacity),
    value=min(2.0, float(tank_capacity)),
    step=0.1
)

water_flow = st.sidebar.number_input(
    "Water pump flow rate (L/s)",
    min_value=0.0001,
    max_value=0.05,
    value=0.002,
    format="%.5f"
)

st.sidebar.header("2. Acid Addition")

acid_concentration = st.sidebar.number_input(
    "Formic acid feed concentration (mol/L)",
    min_value=0.001,
    max_value=2.0,
    value=0.1,
    step=0.01
)

acid_flow = st.sidebar.number_input(
    "Acid pump flow rate (L/s)",
    min_value=0.00001,
    max_value=0.01,
    value=0.000304,
    format="%.6f"
)

acid_duration = st.sidebar.number_input(
    "Acid pump operating time (seconds)",
    min_value=1,
    max_value=20000,
    value=1800,
    step=60
)

st.sidebar.header("3. Base Neutralization")

base_concentration = st.sidebar.number_input(
    "NaOH feed concentration (mol/L)",
    min_value=0.001,
    max_value=2.0,
    value=0.1,
    step=0.01
)

base_flow_max = st.sidebar.number_input(
    "Maximum base pump flow rate (L/s)",
    min_value=0.00001,
    max_value=0.01,
    value=0.0006,
    format="%.6f"
)

target_pH = st.sidebar.slider(
    "Target pH",
    min_value=2.0,
    max_value=12.0,
    value=7.0,
    step=0.1
)

control_duration = st.sidebar.number_input(
    "Maximum neutralization time (seconds)",
    min_value=60,
    max_value=20000,
    value=5000,
    step=100
)

st.sidebar.header("4. PI Controller")

kp = st.sidebar.number_input(
    "Proportional gain (Kp)",
    min_value=0.0,
    max_value=10.0,
    value=0.12,
    format="%.5f"
)

ki = st.sidebar.number_input(
    "Integral gain (Ki)",
    min_value=0.0,
    max_value=0.1,
    value=0.00025,
    format="%.6f"
)

dt = st.sidebar.select_slider(
    "Simulation time step (seconds)",
    options=[0.5, 1.0, 2.0, 5.0],
    value=1.0
)

# --------------------------------------------------
# MODEL VALIDATION
# --------------------------------------------------

acid_volume_requested = acid_flow * acid_duration

if initial_water >= tank_capacity:
    st.error("Initial water volume must be below tank capacity.")
    st.stop()

if initial_water + acid_volume_requested >= tank_capacity:
    st.warning(
        "The requested water and acid volumes approach or exceed "
        "the estimated tank capacity. Acid addition will stop at "
        "the tank limit."
    )

# --------------------------------------------------
# SIMULATION
# --------------------------------------------------

if st.button("Run Batch Neutralization Simulation", type="primary"):

    # State variables
    volume = 0.0             # L
    acid_moles = 0.0         # mol
    sodium_moles = 0.0       # mol

    time = 0.0
    integral_error = 0.0

    records = []

    def get_state_pH():
        if volume <= 0:
            return 7.0

        ca = acid_moles / volume
        cna = sodium_moles / volume

        return calculate_pH(ca, cna)

    def record(stage, base_output=0.0):
        pH_value = get_state_pH()

        ca = acid_moles / volume if volume > 0 else 0.0
        cna = sodium_moles / volume if volume > 0 else 0.0

        records.append({
            "Time (s)": time,
            "Stage": stage,
            "Volume (L)": volume,
            "Acid concentration (mol/L)": ca,
            "Sodium concentration (mol/L)": cna,
            "pH": pH_value,
            "Base pump output (%)": 100 * base_output
        })

    # ----------------------------------------------
    # STAGE 1: WATER FILLING
    # ----------------------------------------------

    record("Initial")

    while volume < initial_water:
        step_volume = min(
            water_flow * dt,
            initial_water - volume,
            tank_capacity - volume
        )

        if step_volume <= 0:
            break

        volume += step_volume
        time += dt
        record("Water filling")

    # ----------------------------------------------
    # STAGE 2: ACID ADDITION
    # ----------------------------------------------

    acid_time = 0.0

    while acid_time < acid_duration:
        remaining_time = min(dt, acid_duration - acid_time)

        step_volume = min(
            acid_flow * remaining_time,
            tank_capacity - volume
        )

        if step_volume <= 0:
            break

        volume += step_volume
        acid_moles += step_volume * acid_concentration

        acid_time += remaining_time
        time += remaining_time

        record("Acid addition")

    initial_pH = get_state_pH()
    volume_after_acid = volume

    # ----------------------------------------------
    # STAGE 3: PI-CONTROLLED BASE ADDITION
    # ----------------------------------------------

    neutralization_time = 0.0
    reached_setpoint = False
    tank_limit_reached = False

    while neutralization_time < control_duration:

        current_pH = get_state_pH()
        error = target_pH - current_pH

        # PI controller
        proportional = kp * error
        raw_output = proportional + ki * integral_error

        # Saturation
        output = np.clip(raw_output, 0.0, 1.0)

        # Conditional integration anti-windup
        if (
            (0.0 < raw_output < 1.0)
            or (raw_output >= 1.0 and error < 0)
            or (raw_output <= 0.0 and error > 0)
        ):
            integral_error += error * dt

        # Recalculate output after integral update
        raw_output = kp * error + ki * integral_error
        output = np.clip(raw_output, 0.0, 1.0)

        requested_base_volume = (
            output * base_flow_max * dt
        )

        available_volume = tank_capacity - volume

        step_base_volume = min(
            requested_base_volume,
            available_volume
        )

        if step_base_volume <= 0:
            tank_limit_reached = True
            break

        # Add base
        volume += step_base_volume
        sodium_moles += (
            step_base_volume * base_concentration
        )

        time += dt
        neutralization_time += dt

        record("Neutralization", output)

        # Setpoint reached within tolerance
        if abs(get_state_pH() - target_pH) <= 0.02:
            reached_setpoint = True
            break

    # ----------------------------------------------
    # RESULTS
    # ----------------------------------------------

    df = pd.DataFrame(records)

    final_pH = get_state_pH()
    final_volume = volume
    final_base_volume = final_volume - volume_after_acid

    st.success("Simulation completed.")

    if reached_setpoint:
        st.success("The target pH was reached within ±0.02 pH units.")
    elif tank_limit_reached:
        st.error("Tank capacity limit reached before completing control.")
    else:
        st.warning(
            "The target pH was not reached within the selected "
            "neutralization time."
        )

    # ----------------------------------------------
    # PERFORMANCE METRICS
    # ----------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Initial pH",
        f"{initial_pH:.3f}"
    )

    col2.metric(
        "Final pH",
        f"{final_pH:.3f}",
        delta=f"{final_pH - initial_pH:.3f}"
    )

    col3.metric(
        "Final tank volume",
        f"{final_volume:.3f} L"
    )

    col4.metric(
        "Base added",
        f"{final_base_volume:.3f} L"
    )

    # ----------------------------------------------
    # PROCESS SUMMARY
    # ----------------------------------------------

    st.subheader("Process Summary")

    summary = pd.DataFrame({
        "Parameter": [
            "Initial water volume",
            "Acid volume added",
            "Base volume added",
            "Total final volume",
            "Initial pH after acid addition",
            "Final pH",
            "Target pH",
            "Final acid concentration",
            "Final sodium concentration",
            "Neutralization time"
        ],
        "Value": [
            f"{initial_water:.3f} L",
            f"{volume_after_acid - initial_water:.3f} L",
            f"{final_base_volume:.3f} L",
            f"{final_volume:.3f} L",
            f"{initial_pH:.4f}",
            f"{final_pH:.4f}",
            f"{target_pH:.2f}",
            f"{acid_moles / volume:.6f} mol/L",
            f"{sodium_moles / volume:.6f} mol/L",
            f"{neutralization_time:.1f} s"
        ]
    })

    st.dataframe(summary, use_container_width=True, hide_index=True)

    # ----------------------------------------------
    # GRAPH 1: pH RESPONSE
    # ----------------------------------------------

    st.subheader("1. pH Response")

    fig1 = go.Figure()

    fig1.add_trace(go.Scatter(
        x=df["Time (s)"],
        y=df["pH"],
        mode="lines",
        name="Simulated pH"
    ))

    fig1.add_hline(
        y=target_pH,
        line_dash="dash",
        annotation_text="Target pH"
    )

    fig1.add_vline(
        x=df.loc[df["Stage"] == "Acid addition", "Time (s)"].max()
        if (df["Stage"] == "Acid addition").any()
        else 0,
        line_dash="dot",
        annotation_text="Start of neutralization"
    )

    fig1.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="pH",
        hovermode="x unified"
    )

    st.plotly_chart(fig1, use_container_width=True)

    # ----------------------------------------------
    # GRAPH 2: BASE PUMP OUTPUT
    # ----------------------------------------------

    st.subheader("2. Base Pump Controller Output")

    fig2 = go.Figure()

    fig2.add_trace(go.Scatter(
        x=df["Time (s)"],
        y=df["Base pump output (%)"],
        mode="lines",
        name="Base pump output"
    ))

    fig2.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Pump output (%)",
        yaxis_range=[0, 105]
    )

    st.plotly_chart(fig2, use_container_width=True)

    # ----------------------------------------------
    # GRAPH 3: TANK VOLUME
    # ----------------------------------------------

    st.subheader("3. Tank Volume")

    fig3 = go.Figure()

    fig3.add_trace(go.Scatter(
        x=df["Time (s)"],
        y=df["Volume (L)"],
        mode="lines",
        name="Tank volume"
    ))

    fig3.add_hline(
        y=tank_capacity,
        line_dash="dash",
        annotation_text="Estimated tank capacity"
    )

    fig3.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Liquid volume (L)"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # ----------------------------------------------
    # GRAPH 4: CHEMICAL CONCENTRATIONS
    # ----------------------------------------------

    st.subheader("4. Chemical Concentrations")

    fig4 = go.Figure()

    fig4.add_trace(go.Scatter(
        x=df["Time (s)"],
        y=df["Acid concentration (mol/L)"],
        mode="lines",
        name="Total formic acid"
    ))

    fig4.add_trace(go.Scatter(
        x=df["Time (s)"],
        y=df["Sodium concentration (mol/L)"],
        mode="lines",
        name="Sodium"
    ))

    fig4.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Concentration (mol/L)",
        hovermode="x unified"
    )

    st.plotly_chart(fig4, use_container_width=True)

    # ----------------------------------------------
    # DATA DOWNLOAD
    # ----------------------------------------------

    st.subheader("Simulation Data")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download simulation results (CSV)",
        data=csv,
        file_name="batch_neutralization_results.csv",
        mime="text/csv"
    )

else:
    st.info(
        "Adjust the process parameters in the sidebar, "
        "then click **Run Batch Neutralization Simulation**."
    )

st.divider()

st.caption(
    "Model assumptions: ideal dilute solution, formic acid/NaOH "
    "equilibrium, approximately 25°C, perfectly mixed tank, "
    "and no continuous outlet during normal operation. "
    "Pump rates and tank capacity require experimental calibration."
)
