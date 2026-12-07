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
    "PID-controlled NaOH addition."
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
# SIMULATION CORE (plain function: easy to test)
# ==================================================
# SIM_START
def simulate(
    initial_water, water_flow,
    acid_concentration, acid_flow, acid_duration,
    base_concentration, base_flow_max, target_pH, control_duration,
    kp, ki, kd, deriv_filter, antiwindup, endpoint_protection, dt
):
    volume = 0.0
    acid_moles = 0.0
    sodium_moles = 0.0
    time = 0.0
    records = []

    def get_pH():
        if volume <= 0:
            return 7.0
        return calculate_pH(acid_moles / volume, sodium_moles / volume)

    def save_record(stage, output=0.0, p=0.0, i=0.0, d=0.0):
        ca = acid_moles / volume if volume > 0 else 0.0
        cna = sodium_moles / volume if volume > 0 else 0.0
        records.append({
            "Time (s)": time,
            "Stage": stage,
            "Volume (L)": volume,
            "Acid concentration (mol/L)": ca,
            "Sodium concentration (mol/L)": cna,
            "pH": get_pH(),
            "Base pump output (%)": output * 100,
            "P term (%)": p * 100,
            "I term (%)": i * 100,
            "D term (%)": d * 100,
        })

    save_record("Initial")

    # ---- STAGE 1: WATER FILLING ----
    while volume < initial_water:
        step = min(dt, (initial_water - volume) / water_flow)
        volume += water_flow * step
        time += step
        save_record("Water filling")

    # ---- STAGE 2: ACID ADDITION ----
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

    # ---- STAGE 3: PID-CONTROLLED NEUTRALIZATION ----
    endpoint_used = False
    stopped_reason = "Maximum simulation time reached"
    neutralization_time = 0.0

    integral = 0.0              # integral of error (pH·s)
    d_state = 0.0               # filtered rate of change of pH (pH/s)
    pv_prev = get_pH()

    while neutralization_time < control_duration:
        step = min(dt, control_duration - neutralization_time)
        measured_pH = get_pH()
        error = target_pH - measured_pH

        # --- P term ---
        p_term = kp * error

        # --- D term: filtered, on measurement (no kick on setpoint) ---
        if kd > 0:
            raw_rate = -(measured_pH - pv_prev) / step
            alpha = deriv_filter / (deriv_filter + step)
            d_state = alpha * d_state + (1 - alpha) * raw_rate
        d_term = kd * d_state
        pv_prev = measured_pH

        # --- I term with anti-windup ---
        if ki > 0:
            unsat = p_term + ki * integral + d_term
            if antiwindup == "None (raw integral)":
                integral += error * step
            else:
                # conditional integration: stop integrating while the
                # pump is saturated and the error would push it further
                if (
                    0.0 < unsat < 1.0
                    or (unsat >= 1.0 and error < 0)
                    or (unsat <= 0.0 and error > 0)
                ):
                    integral += error * step
                if antiwindup.startswith("Conditional + reset"):
                    # base can't be removed: once the target is crossed,
                    # throw away any positive windup immediately
                    if error < 0:
                        integral = min(integral, 0.0)
        i_term = ki * integral

        raw_output = p_term + i_term + d_term
        output = float(np.clip(raw_output, 0.0, 1.0))

        # target reached and controller asks for nothing -> finished
        if output <= 0.0 and error <= 0.0:
            stopped_reason = "Target reached - controller output is zero"
            break

        # controller asks for no base but pH is still below target
        # (e.g. derivative braking): wait one step, no dose
        if output <= 0.0:
            time += step
            neutralization_time += step
            save_record("Neutralization", 0.0, p_term, i_term, d_term)
            continue

        proposed_dose = output * base_flow_max * step

        # Optional numerical endpoint protection
        if endpoint_protection:
            proposed_volume = volume + proposed_dose
            proposed_sodium = sodium_moles + proposed_dose * base_concentration
            proposed_pH = calculate_pH(
                acid_moles / proposed_volume,
                proposed_sodium / proposed_volume
            )
            if measured_pH < target_pH <= proposed_pH:
                low, high = 0.0, proposed_dose
                for _ in range(60):
                    mid = (low + high) / 2
                    test_volume = volume + mid
                    test_sodium = sodium_moles + mid * base_concentration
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
                save_record("Neutralization", output, p_term, i_term, d_term)
                endpoint_used = True
                stopped_reason = "Numerical endpoint protection reached target"
                break

        # Normal PID-controlled base addition
        volume += proposed_dose
        sodium_moles += proposed_dose * base_concentration
        time += step
        neutralization_time += step
        save_record("Neutralization", output, p_term, i_term, d_term)

    return {
        "df": pd.DataFrame(records),
        "initial_pH": initial_pH,
        "final_pH": get_pH(),
        "volume": volume,
        "acid_moles": acid_moles,
        "sodium_moles": sodium_moles,
        "volume_after_acid": volume_after_acid,
        "neutralization_start_time": neutralization_start_time,
        "neutralization_time": neutralization_time,
        "endpoint_used": endpoint_used,
        "stopped_reason": stopped_reason,
    }
# SIM_END


# ==================================================
# SIDEBAR INPUTS
# ==================================================
st.sidebar.header("1. Tank and Water")
tank_capacity = st.sidebar.number_input(
    "Reference tank capacity (L)",
    min_value=1.0, max_value=100.0, value=10.0, step=0.5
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
    min_value=0.0001, max_value=0.05, value=0.002, format="%.5f"
)

st.sidebar.header("2. Acid Addition")
acid_concentration = st.sidebar.number_input(
    "Formic acid concentration (mol/L)",
    min_value=0.001, max_value=2.0, value=0.1, step=0.01
)
acid_flow = st.sidebar.number_input(
    "Acid pump flow rate (L/s)",
    min_value=0.00001, max_value=0.01, value=0.000304, format="%.6f"
)
acid_duration = st.sidebar.number_input(
    "Acid pump operating time (s)",
    min_value=1, max_value=20000, value=1800, step=60
)

st.sidebar.header("3. Base Neutralization")
base_concentration = st.sidebar.number_input(
    "NaOH concentration (mol/L)",
    min_value=0.001, max_value=2.0, value=0.1, step=0.01
)
base_flow_max = st.sidebar.number_input(
    "Maximum base pump flow (L/s)",
    min_value=0.00001, max_value=0.01, value=0.0006, format="%.6f"
)
target_pH = st.sidebar.number_input(
    "Target pH", min_value=2.0, max_value=12.0, value=5.4, step=0.1
)
control_duration = st.sidebar.number_input(
    "Maximum neutralization time (s)",
    min_value=60, max_value=20000, value=5000, step=100
)

st.sidebar.header("4. PID Controller")
st.sidebar.caption(
    "Output (0–100 %) = Kp·e + Ki·∫e dt + Kd·d(pH)/dt, "
    "with e = target − measured pH."
)

use_p = st.sidebar.checkbox("Enable P (proportional)", value=True)
kp_in = st.sidebar.number_input(
    "Proportional gain (Kp)",
    min_value=0.0, max_value=10.0, value=0.30, step=0.05,
    format="%.5f", disabled=not use_p
)

use_i = st.sidebar.checkbox("Enable I (integral)", value=False)
ki_in = st.sidebar.number_input(
    "Integral gain (Ki)",
    min_value=0.0, max_value=0.1, value=0.00002, step=0.00001,
    format="%.6f", disabled=not use_i
)
antiwindup = st.sidebar.selectbox(
    "Integral anti-windup",
    [
        "Conditional + reset at setpoint (recommended)",
        "Conditional only (saturation)",
        "None (raw integral)",
    ],
    disabled=not use_i,
    help=(
        "The base pump can only ADD base, so a pH overshoot can never be "
        "undone. 'Reset at setpoint' throws away the accumulated integral "
        "the moment pH crosses the target."
    )
)

use_d = st.sidebar.checkbox("Enable D (derivative)", value=False)
kd_in = st.sidebar.number_input(
    "Derivative gain (Kd)",
    min_value=0.0, max_value=1000.0, value=5.0, step=0.5,
    format="%.3f", disabled=not use_d,
    help="Brakes the pump when pH is rising fast (near the endpoint)."
)
deriv_filter = st.sidebar.number_input(
    "Derivative filter time constant (s)",
    min_value=0.1, max_value=100.0, value=5.0, step=0.5,
    disabled=not use_d,
    help="Smooths the derivative. Larger = smoother but slower braking."
)

# disabled terms act as gain = 0
kp = kp_in if use_p else 0.0
ki = ki_in if use_i else 0.0
kd = kd_in if use_d else 0.0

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
        "OFF: observe the PID controller alone. "
        "ON: reduce a proposed dose if it would cross the target."
    )
)

# ==================================================
# VALIDATION
# ==================================================
if initial_water >= tank_capacity:
    st.error("Initial water volume must be below reference capacity.")
    st.stop()

mode_label = "".join([
    "P" if use_p else "", "I" if use_i else "", "D" if use_d else ""
]) or "none"

# ==================================================
# RUN SIMULATION
# ==================================================
if st.button("Run Batch Neutralization Simulation", type="primary"):

    if kp == 0 and ki == 0 and kd == 0:
        st.error("All controller terms are off - the pump will never run.")
        st.stop()

    with st.spinner("Simulating..."):
        res = simulate(
            initial_water, water_flow,
            acid_concentration, acid_flow, acid_duration,
            base_concentration, base_flow_max, target_pH, control_duration,
            kp, ki, kd, deriv_filter, antiwindup, endpoint_protection, dt
        )

    df = res["df"]
    initial_pH = res["initial_pH"]
    final_pH = res["final_pH"]
    final_volume = res["volume"]
    acid_moles = res["acid_moles"]
    sodium_moles = res["sodium_moles"]
    volume_after_acid = res["volume_after_acid"]
    neutralization_start_time = res["neutralization_start_time"]
    neutralization_time = res["neutralization_time"]
    endpoint_used = res["endpoint_used"]
    stopped_reason = res["stopped_reason"]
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
            "a PID-only controller result."
        )
    else:
        st.info(
            f"Endpoint protection was not used. Controller type: "
            f"**{mode_label}** (Kp={kp:g}, Ki={ki:g}, Kd={kd:g}). "
            "The response shows the controller's simulated behaviour."
        )
    st.write("**Stopping condition:**", stopped_reason)

    if overshoot > 0.5:
        st.warning(
            f"Large overshoot ({overshoot:.2f} pH). The pump cannot remove "
            "base, so overshoot is permanent. Lower Ki (or turn I off), "
            "use the 'reset at setpoint' anti-windup, or add D action."
        )

    if final_volume > tank_capacity:
        st.warning(
            "Final simulated volume exceeds the reference tank capacity. "
            "Overflow is not modelled."
        )

    # ---------------- PERFORMANCE METRICS ----------------
    st.subheader("Controller Performance")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Initial pH", f"{initial_pH:.3f}")
    c2.metric("Final pH", f"{final_pH:.3f}")
    c3.metric("Peak pH", f"{peak_pH:.3f}")
    c4.metric("Overshoot", f"{overshoot:.3f} pH")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Final error", f"{final_error:.3f} pH")
    c6.metric(
        "Settling time",
        f"{settling_time:.1f} s" if settling_time is not None else "Not settled"
    )
    c7.metric("Final volume", f"{final_volume:.3f} L")
    c8.metric("Base added", f"{base_added:.3f} L")

    # ---------------- PROCESS SUMMARY ----------------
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
            "Controller",
            "Kp / Ki / Kd",
            "Anti-windup",
            "Endpoint protection",
        ],
        "Value": [
            f"{initial_water:.3f} L",
            f"{volume_after_acid - initial_water:.3f} L",
            f"{base_added:.3f} L",
            f"{final_volume:.3f} L",
            f"{initial_pH:.4f}",
            f"{final_pH:.4f}",
            f"{target_pH:.2f}",
            f"{acid_moles / final_volume:.6f} mol/L",
            f"{sodium_moles / final_volume:.6f} mol/L",
            f"{neutralization_time:.1f} s",
            mode_label,
            f"{kp:g} / {ki:g} / {kd:g}",
            antiwindup if use_i else "n/a (I off)",
            "ON" if endpoint_protection else "OFF",
        ]
    })
    st.dataframe(summary, use_container_width=True, hide_index=True)

    # ---------------- GRAPH 1: pH RESPONSE ----------------
    st.subheader("1. pH Response")
    fig1 = go.Figure()
    fig1.add_trace(go.Scatter(
        x=df["Time (s)"], y=df["pH"],
        mode="lines", name="Actual pH", line=dict(width=2.5)
    ))
    fig1.add_trace(go.Scatter(
        x=df["Time (s)"], y=[target_pH] * len(df),
        mode="lines", name="Target pH", line=dict(dash="dash", width=2)
    ))
    fig1.add_vline(
        x=neutralization_start_time,
        line_dash="dot",
        annotation_text="Start of neutralization"
    )
    fig1.update_layout(
        xaxis_title="Time (seconds)", yaxis_title="pH",
        hovermode="x unified", legend=dict(orientation="h", y=1.02)
    )
    st.plotly_chart(fig1, use_container_width=True)

    # ---------------- GRAPH 2: BASE PUMP OUTPUT ----------------
    st.subheader("2. Base Pump Controller Output")
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(
        x=df["Time (s)"], y=df["Base pump output (%)"],
        mode="lines", name="PID output (clipped 0–100 %)"
    ))
    fig2.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Base pump output (%)",
        yaxis_range=[0, 105]
    )
    st.plotly_chart(fig2, use_container_width=True)

    # ---------------- GRAPH 3: P / I / D CONTRIBUTIONS ----------------
    st.subheader("3. P, I and D Contributions (before clipping)")
    fig3 = go.Figure()
    if use_p:
        fig3.add_trace(go.Scatter(
            x=neutral_df["Time (s)"], y=neutral_df["P term (%)"],
            mode="lines", name="P term"
        ))
    if use_i:
        fig3.add_trace(go.Scatter(
            x=neutral_df["Time (s)"], y=neutral_df["I term (%)"],
            mode="lines", name="I term"
        ))
    if use_d:
        fig3.add_trace(go.Scatter(
            x=neutral_df["Time (s)"], y=neutral_df["D term (%)"],
            mode="lines", name="D term"
        ))
    fig3.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Term contribution (% of pump range)",
        hovermode="x unified", legend=dict(orientation="h", y=1.02)
    )
    st.plotly_chart(fig3, use_container_width=True)

    # ---------------- GRAPH 4: TANK VOLUME ----------------
    st.subheader("4. Tank Volume")
    fig4 = go.Figure()
    fig4.add_trace(go.Scatter(
        x=df["Time (s)"], y=df["Volume (L)"],
        mode="lines", name="Liquid volume"
    ))
    fig4.add_hline(
        y=tank_capacity, line_dash="dash",
        annotation_text="Reference tank capacity"
    )
    fig4.update_layout(xaxis_title="Time (seconds)", yaxis_title="Volume (L)")
    st.plotly_chart(fig4, use_container_width=True)

    # ---------------- GRAPH 5: CHEMICAL CONCENTRATIONS ----------------
    st.subheader("5. Chemical Concentrations")
    fig5 = go.Figure()
    fig5.add_trace(go.Scatter(
        x=df["Time (s)"], y=df["Acid concentration (mol/L)"],
        mode="lines", name="Total formic acid"
    ))
    fig5.add_trace(go.Scatter(
        x=df["Time (s)"], y=df["Sodium concentration (mol/L)"],
        mode="lines", name="Sodium"
    ))
    fig5.update_layout(
        xaxis_title="Time (seconds)",
        yaxis_title="Concentration (mol/L)",
        hovermode="x unified"
    )
    st.plotly_chart(fig5, use_container_width=True)

    # ---------------- DATA TABLE AND DOWNLOAD ----------------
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
    "approximately 25°C, and instantaneous pump response (no sensor lag). "
    "Pump and chemical parameters require laboratory calibration."
)
