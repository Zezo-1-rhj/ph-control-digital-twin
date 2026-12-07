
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
    "Batch neutralization model: water filling → acid addition "
    "→ PI-controlled base addition."
)

# ==================================================
# CHEMICAL EQUILIBRIUM
# ==================================================

KA = 1.77e-4
KW = 1.0e-14


def calculate_pH(total_acid, sodium_concentration):
    """
    Formic acid / sodium hydroxide equilibrium.

    Charge balance:
    H + Na = Kw/H + CA*Ka/(Ka + H)
    """

    if total_acid <= 0 and sodium_concentration <= 0:
        return 7.0

    def charge_balance(h):
        return (
            h
            + sodium_concentration
            - KW / h
            - total_acid * KA / (KA + h)
        )

    low = 1e-16
    high = 1.0

    for _ in range(150):
        mid = (low + high) / 2

        if charge_balance(mid) > 0:
            high = mid
        else:
            low = mid

    hydrogen = (low + high) / 2
    return -np.log10(hydrogen)


# ==================================================
# SIDEBAR: PROCESS INPUTS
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

target_pH = st.sidebar.slider(
    "Target pH",
    min_value=2.0,
    max_value=12.0,
    value=7.0,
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
    "Controller simulation time step (s)",
    options=[0.1, 0.2, 0.5, 1.0, 2.0],
    value=0.5
)

# ==================================================
# SIMULATION BUTTON
# ==================================================

if st.button("Run Batch Neutralization Simulation", type="primary"):

    # ----------------------------------------------
    # INITIAL CONDITIONS
    # ----------------------------------------------

    volume = 0.0
    acid_moles = 0.0
    sodium_moles = 0.0

    time = 0.0
    integral_error = 0.0

    records = []

    def current_pH():
        if volume <= 0:
            return 7.0

        ca = acid_moles / volume
        cna = sodium_moles / volume

        return calculate_pH(ca, cna)

    def save_record(stage, pump_output=0.0):
        ca = acid_moles / volume if volume > 0 else 0.0
        cna = sodium_moles / volume if volume > 0 else 0.0

        records.append({
            "Time (s)": time,
            "Stage": stage,
            "Volume (L)": volume,
            "Acid concentration (mol/L)": ca,
            "Sodium concentration (mol/L)": cna,
            "pH": current_pH(),
            "Base pump output (%)": pump_output * 100
        })

    save_record("Initial")

    # ==============================================
    # STAGE 1: WATER FILLING
    # ==============================================

    while volume < initial_water:

        step_time = min(
            dt,
            (initial_water - volume) / water_flow
        )

        volume += water_flow * step_time
        time += step_time

        save_record("Water filling")

    # ==============================================
    # STAGE 2: ACID ADDITION
    # ==============================================

    acid_time = 0.0

    while acid_time < acid_duration:

        step_time = min(dt, acid_duration - acid_time)

        acid_volume = acid_flow * step_time

        volume += acid_volume
        acid_moles += acid_volume * acid_concentration

        acid_time += step_time
        time += step_time

        save_record("Acid addition")

    initial_pH = current_pH()
    volume_after_acid = volume

    # ==============================================
    # STAGE 3: PI-CONTROLLED BASE ADDITION
    # ==============================================

    neutralization_time = 0.0
    reached_setpoint = False
    endpoint_protected = False

    while neutralization_time < control_duration:

        measured_pH = current_pH()
        error = target_pH - measured_pH

        # PI controller before integration
        raw_output = kp * error + ki * integral_error
        output = np.clip(raw_output, 0.0, 1.0)

        # Conditional integration anti-windup
        if (
            0.0 < raw_output < 1.0
            or (raw_output >= 1.0 and error < 0)
            or (raw_output <= 0.0 and error > 0)
        ):
            integral_error += error * dt

        # Recalculate PI output
        raw_output = kp * error + ki * integral_error
        output = np.clip(raw_output, 0.0, 1.0)

        # Stop if controller has no corrective action
        if output <= 0:
            break

        step_time = min(dt, control_duration - neutralization_time)

        requested_base_volume = (
            output * base_flow_max * step_time
        )

        if requested_base_volume <= 0:
            break

        # Predict pH after the proposed base dose
        predicted_volume = volume + requested_base_volume
        predicted_sodium = (
            sodium_moles
            + requested_base_volume * base_concentration
        )

        predicted_pH = calculate_pH(
            acid_moles / predicted_volume,
            predicted_sodium / predicted_volume
        )

        # ------------------------------------------
        # ENDPOINT PROTECTION
        # ------------------------------------------

        if measured_pH < target_pH <= predicted_pH:

            # Find the fractional base dose that reaches
            # the setpoint using bisection.
            low_dose = 0.0
            high_dose = requested_base_volume

            for _ in range(60):
                mid_dose = (low_dose + high_dose) / 2

                test_volume = volume + mid_dose
                test_sodium = (
                    sodium_moles
                    + mid_dose * base_concentration
                )

                test_pH = calculate_pH(
                    acid_moles / test_volume,
                    test_sodium / test_volume
                )

                if test_pH < target_pH:
                    low_dose = mid_dose
                else:
                    high_dose = mid_dose

            final_dose = (low_dose + high_dose) / 2

            volume += final_dose
            sodium_moles += final_dose * base_concentration

            # Fraction of the controller step used
            fraction = (
                final_dose / requested_base_volume
                if requested_base_volume > 0 else 0
            )

            actual_step_time = step_time * fraction

            time += actual_step_time
            neutralization_time += actual_step_time

            save_record("Neutralization", output)

            reached_setpoint = True
            endpoint_protected = True
            break

        # Normal base addition
        volume += requested_base_volume
        sodium_moles += (
            requested_base_volume * base_concentration
        )

        time += step_time
        neutralization_time += step_time

        save_record("Neutralization", output)

        if abs(current_pH() - target_pH) <= 0.02:
            reached_setpoint = True
            break

    # ==============================================
    # RESULTS
    # ==============================================

    df = pd.DataFrame(records)

    final_pH = current_pH()
    final_volume = volume
    base_volume_added = final_volume - volume_after_acid

    st.success("Simulation completed.")

    if reached_setpoint:
        st.success(
            "Target pH reached within the simulation's "
            "endpoint protection."
        )
    else:
        st.warning(
            "Target pH was not reached within the selected "
            "neutralization time. Check pump capacity and "
            "controller settings."
        )

    if endpoint_protected:
        st.info(
            "The final base dose was reduced numerically to "
            "avoid stepping past the target pH. This is not "
            "a physical pump or sensor feature."
        )

    if final_volume > tank_capacity:
        st.warning(
            "The simulated volume exceeds the reference tank "
            "capacity. The model does not simulate overflow."
        )

    # ==============================================
    # PERFORMANCE METRICS
    # ==============================================

    st.subheader("Process Performance")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Initial pH", f"{initial_pH:.3f}")
    c2.metric("Final pH", f"{final_pH:.3f}")
    c3.metric("Final volume", f"{final_volume:.3f} L")
    c4.metric("Base added", f"{base_volume_added:.3f} L")

    # ==============================================
    # PROCESS SUMMARY
    # ==============================================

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
            "Neutralization time"
        ],
        "Value": [
            f"{initial_water:.3f} L",
            f"{volume_after_acid - initial_water:.3f} L",
            f"{base_volume_added:.3f} L",
            f"{final_volume:.3f} L",
            f"{initial_pH:.4f}",
            f"{final_pH:.4f}",
            f"{target_pH:.2f}",
            f"{acid_moles / volume:.6f} mol/L",
            f"{sodium_moles / volume:.6f} mol/L",
            f"{neutralization_time:.1f} s"
        ]
    })

    st.dataframe(
        summary,
        use_container_width=True,
        hide_index=True
    )

    # ==============================================
    # GRAPH 1: pH RESPONSE
    # ==============================================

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

    acid_end_time = df.loc[
        df["Stage"] == "Acid addition",
        "Time (s)"
    ].max()

    fig1.add_vline(
        x=acid_end_time,
        line_dash="dot",
        annotation_text="Start of neutralization"
    )

    fig1.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="pH",
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )

    st.plotly_chart(fig1, use_container_width=True)

    # ==============================================
    # GRAPH 2: BASE PUMP OUTPUT
    # ==============================================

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

    # ==============================================
    # GRAPH 3: TANK VOLUME
    # ==============================================

    st.subheader("3. Tank Volume")

    fig3 = go.Figure()

    fig3.add_trace(go.Scatter(
        x=df["Time (s)"],
        y=df["Volume (L)"],
        mode="lines",
        name="Tank liquid volume"
    ))

    fig3.add_hline(
        y=tank_capacity,
        line_dash="dash",
        annotation_text="Reference tank capacity"
    )

    fig3.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Liquid volume (L)"
    )

    st.plotly_chart(fig3, use_container_width=True)

    # ==============================================
    # GRAPH 4: CHEMICAL CONCENTRATIONS
    # ==============================================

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

    # ==============================================
    # SIMULATION DATA
    # ==============================================

    st.subheader("Simulation Data")

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download simulation results (CSV)",
        data=df.to_csv(index=False).encode("utf-8"),
        file_name="batch_neutralization_results.csv",
        mime="text/csv"
    )

else:
    st.info(
        "Adjust the process parameters in the sidebar, "
        "then click Run Batch Neutralization Simulation."
    )

st.divider()

st.caption(
    "Assumptions: perfectly mixed batch tank, no continuous outlet, "
    "no overflow simulation, ideal formic acid/NaOH equilibrium, "
    "approximately 25°C, and instantaneous pump response. "
    "The reference tank capacity is not used to limit the model."
)
