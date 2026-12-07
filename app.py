
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

# ==================================================
# PAGE CONFIGURATION
# ==================================================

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

st.write(
    "Batch process: water filling → acid addition → "
    "PI-controlled NaOH addition."
)

# ==================================================
# CHEMICAL EQUILIBRIUM
# ==================================================

KA = 1.77e-4
KW = 1e-14


def calculate_pH(total_acid, sodium):
    """Calculate pH using formic acid equilibrium and charge balance."""

    def balance(h):
        return (
            h + sodium
            - KW / h
            - total_acid * KA / (KA + h)
        )

    low, high = 1e-16, 1.0

    for _ in range(150):
        mid = (low + high) / 2

        if balance(mid) > 0:
            high = mid
        else:
            low = mid

    return -np.log10((low + high) / 2)


# ==================================================
# SIDEBAR INPUTS
# ==================================================

st.sidebar.header("1. Tank and Water")

tank_capacity = st.sidebar.number_input(
    "Reference tank capacity (L)",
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
    "Formic acid concentration (mol/L)",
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
    "Acid pump operating time (s)",
    min_value=1,
    max_value=20000,
    value=1800,
    step=60
)

st.sidebar.header("3. Base Neutralization")

base_concentration = st.sidebar.number_input(
    "NaOH concentration (mol/L)",
    min_value=0.001,
    max_value=2.0,
    value=0.1,
    step=0.01
)

base_flow_max = st.sidebar.number_input(
    "Maximum base pump flow (L/s)",
    min_value=0.00001,
    max_value=0.01,
    value=0.0006,
    format="%.6f"
)

target_pH = st.sidebar.number_input(
    "Target pH",
    min_value=2.0,
    max_value=12.0,
    value=5.4,
    step=0.1
)

control_duration = st.sidebar.number_input(
    "Maximum neutralization time (s)",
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
    "Simulation time step (s)",
    options=[0.1, 0.2, 0.5, 1.0, 2.0],
    value=0.1
)

st.sidebar.header("5. Controller Test")

endpoint_protection = st.sidebar.toggle(
    "Endpoint protection",
    value=False,
    help=(
        "OFF: observe PI controller behaviour alone. "
        "ON: reduce a proposed dose if it would cross the target."
    )
)

# ==================================================
# VALIDATION
# ==================================================

if initial_water >= tank_capacity:
    st.error("Initial water volume must be below reference capacity.")
    st.stop()

# ==================================================
# RUN SIMULATION
# ==================================================

if st.button("Run Batch Neutralization Simulation", type="primary"):

    volume = 0.0
    acid_moles = 0.0
    sodium_moles = 0.0

    time = 0.0
    integral_error = 0.0

    records = []

    def get_pH():
        if volume <= 0:
            return 7.0

        return calculate_pH(
            acid_moles / volume,
            sodium_moles / volume
        )

    def save_record(stage, output=0.0):
        ca = acid_moles / volume if volume > 0 else 0.0
        cna = sodium_moles / volume if volume > 0 else 0.0

        records.append({
            "Time (s)": time,
            "Stage": stage,
            "Volume (L)": volume,
            "Acid concentration (mol/L)": ca,
            "Sodium concentration (mol/L)": cna,
            "pH": get_pH(),
            "Base pump output (%)": output * 100
        })

    save_record("Initial")

    # --------------------------------------------------
    # STAGE 1: WATER FILLING
    # --------------------------------------------------

    while volume < initial_water:
        step = min(dt, (initial_water - volume) / water_flow)

        volume += water_flow * step
        time += step

        save_record("Water filling")

    # --------------------------------------------------
    # STAGE 2: ACID ADDITION
    # --------------------------------------------------

    acid_time = 0.0

    while acid_time < acid_duration:
        step = min(dt, acid_duration - acid_time)
        added_volume = acid_flow * step

        volume += added_volume
        acid_moles += added_volume * acid_concentration

        acid_time += step
        time += step

        save_record("Acid addition")

    initial_pH = get_pH()
    volume_after_acid = volume
    neutralization_start_time = time

    # --------------------------------------------------
    # STAGE 3: PI-CONTROLLED NEUTRALIZATION
    # --------------------------------------------------

    reached_setpoint = False
    endpoint_used = False
    stopped_reason = "Maximum simulation time reached"

    neutralization_time = 0.0

    while neutralization_time < control_duration:

        measured_pH = get_pH()
        error = target_pH - measured_pH

        # PI calculation
        raw_output = kp * error + ki * integral_error
        output = np.clip(raw_output, 0.0, 1.0)

        # Conditional integration anti-windup
        if (
            0.0 < raw_output < 1.0
            or (raw_output >= 1.0 and error < 0)
            or (raw_output <= 0.0 and error > 0)
        ):
            integral_error += error * dt

        raw_output = kp * error + ki * integral_error
        output = np.clip(raw_output, 0.0, 1.0)

        if output <= 0:
            stopped_reason = "PI controller output reached zero"
            break

        step = min(dt, control_duration - neutralization_time)

        proposed_dose = output * base_flow_max * step

        if proposed_dose <= 0:
            stopped_reason = "No further base dose requested"
            break

        # Optional numerical endpoint protection
        if endpoint_protection:

            proposed_volume = volume + proposed_dose
            proposed_sodium = (
                sodium_moles + proposed_dose * base_concentration
            )

            proposed_pH = calculate_pH(
                acid_moles / proposed_volume,
                proposed_sodium / proposed_volume
            )

            if measured_pH < target_pH <= proposed_pH:

                low, high = 0.0, proposed_dose

                for _ in range(60):
                    mid = (low + high) / 2

                    test_volume = volume + mid
                    test_sodium = (
                        sodium_moles + mid * base_concentration
                    )

                    test_pH = calculate_pH(
                        acid_moles / test_volume,
                        test_sodium / test_volume
                    )

                    if test_pH < target_pH:
                        low = mid
                    else:
                        high = mid

                final_dose = (low + high) / 2

                fraction = final_dose / proposed_dose

                volume += final_dose
                sodium_moles += final_dose * base_concentration

                actual_step = step * fraction
                time += actual_step
                neutralization_time += actual_step

                save_record("Neutralization", output)

                reached_setpoint = True
                endpoint_used = True
                stopped_reason = "Numerical endpoint protection reached target"
                break

        # Normal PI-controlled base addition
        volume += proposed_dose
        sodium_moles += proposed_dose * base_concentration

        time += step
        neutralization_time += step

        save_record("Neutralization", output)

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    df = pd.DataFrame(records)

    final_pH = get_pH()
    final_volume = volume
    base_added = final_volume - volume_after_acid

    neutral_df = df[df["Stage"] == "Neutralization"].copy()

    if not neutral_df.empty:
        neutral_df["Elapsed neutralization time (s)"] = (
            neutral_df["Time (s)"] - neutralization_start_time
        )

        peak_pH = neutral_df["pH"].max()
        overshoot = max(0.0, peak_pH - target_pH)

        final_error = target_pH - final_pH

        tolerance = 0.02
        within_band = np.abs(neutral_df["pH"] - target_pH) <= tolerance

        settling_time = None

        for i in range(len(neutral_df)):
            if within_band.iloc[i:].all():
                settling_time = neutral_df[
                    "Elapsed neutralization time (s)"
                ].iloc[i]
                break
    else:
        peak_pH = initial_pH
        overshoot = 0.0
        final_error = target_pH - final_pH
        settling_time = None

    st.success("Simulation completed.")

    if endpoint_used:
        st.info(
            "Endpoint protection was used. This result is not "
            "a PI-only controller result."
        )
    else:
        st.info(
            "Endpoint protection was not used. The response "
            "shows the PI controller's simulated behaviour."
        )

    st.write("**Stopping condition:**", stopped_reason)

    if final_volume > tank_capacity:
        st.warning(
            "Final simulated volume exceeds the reference tank capacity. "
            "Overflow is not modelled."
        )

    # --------------------------------------------------
    # PERFORMANCE METRICS
    # --------------------------------------------------

    st.subheader("Controller Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Initial pH", f"{initial_pH:.3f}")
    c2.metric("Final pH", f"{final_pH:.3f}")
    c3.metric("Peak pH", f"{peak_pH:.3f}")
    c4.metric("Overshoot", f"{overshoot:.3f} pH")

    c5, c6, c7, c8 = st.columns(4)

    c5.metric(
        "Final error",
        f"{final_error:.3f} pH"
    )

    c6.metric(
        "Settling time",
        f"{settling_time:.1f} s" if settling_time is not None else "Not settled"
    )

    c7.metric("Final volume", f"{final_volume:.3f} L")
    c8.metric("Base added", f"{base_added:.3f} L")

    # --------------------------------------------------
    # PROCESS SUMMARY
    # --------------------------------------------------

    st.subheader("Process Summary")

    summary = pd.DataFrame({
        "Parameter": [
            "Initial water volume",
            "Acid volume added",
            "Base volume added",
            "Final tank volume",
            "Initial pH after acid addition",
            "Final pH",
            "Target pH",
            "Final acid concentration",
            "Final sodium concentration",
            "Neutralization time",
            "Endpoint protection"
        ],
        "Value": [
            f"{initial_water:.3f} L",
            f"{volume_after_acid - initial_water:.3f} L",
            f"{base_added:.3f} L",
            f"{final_volume:.3f} L",
            f"{initial_pH:.4f}",
            f"{final_pH:.4f}",
            f"{target_pH:.2f}",
            f"{acid_moles / volume:.6f} mol/L",
            f"{sodium_moles / volume:.6f} mol/L",
            f"{neutralization_time:.1f} s",
            "ON" if endpoint_protection else "OFF"
        ]
    })

    st.dataframe(summary, use_container_width=True, hide_index=True)

    # --------------------------------------------------
    # GRAPH 1: pH RESPONSE
    # --------------------------------------------------

    st.subheader("1. pH Response")

    fig1 = go.Figure()

    fig1.add_trace(go.Scatter(
        x=df["Time (s)"],
        y=df["pH"],
        mode="lines",
        name="Actual pH",
        line=dict(width=2.5)
    ))

    fig1.add_trace(go.Scatter(
        x=df["Time (s)"],
        y=[target_pH] * len(df),
        mode="lines",
        name="Target pH",
        line=dict(dash="dash", width=2)
    ))

    fig1.add_vline(
        x=neutralization_start_time,
        line_dash="dot",
        annotation_text="Start of neutralization"
    )

    fig1.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="pH",
        hovermode="x unified",
        legend=dict(orientation="h", y=1.02)
    )

    st.plotly_chart(fig1, use_container_width=True)

    # --------------------------------------------------
    # GRAPH 2: BASE PUMP OUTPUT
    # --------------------------------------------------

    st.subheader("2. Base Pump Controller Output")

    fig2 = go.Figure()

    fig2.add_trace(go.Scatter(
        x=df["Time (s)"],
        y=df["Base pump output (%)"],
        mode="lines",
        name="PI output"
    ))

    fig2.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Base pump output (%)",
        yaxis_range=[0, 105]
    )

    st.plotly_chart(fig2, use_container_width=True)

    # --------------------------------------------------
    # GRAPH 3: TANK VOLUME
    # --------------------------------------------------

    st.subheader("3. Tank Volume")

    fig3 = go.Figure()

    fig3.add_trace(go.Scatter(
        x=df["Time (s)"],
        y=df["Volume (L)"],
        mode="lines",
        name="Liquid volume"
    ))

    fig3.add_hline(
        y=tank_capacity,
        line_dash="dash",
        annotation_text="Reference tank capacity"
    )

    fig3.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Volume (L)"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # --------------------------------------------------
    # GRAPH 4: CHEMICAL CONCENTRATIONS
    # --------------------------------------------------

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

    # --------------------------------------------------
    # DATA TABLE AND DOWNLOAD
    # --------------------------------------------------

    st.subheader("Simulation Data")

    st.dataframe(df, use_container_width=True, hide_index=True)

    st.download_button(
        "Download simulation results (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="batch_neutralization_results.csv",
        mime="text/csv"
    )

else:
    st.info(
        "Adjust the process parameters and click "
        "'Run Batch Neutralization Simulation'."
    )

st.divider()

st.caption(
    "Assumptions: perfectly mixed batch tank, no continuous outlet, "
    "no overflow simulation, ideal formic acid/NaOH equilibrium, "
    "approximately 25°C, and instantaneous pump response. "
    "Pump and chemical parameters require laboratory calibration."
)
