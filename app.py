
import streamlit as st
import numpy as np
import plotly.graph_objects as go

# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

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

# ============================================================
# 2. CHEMICAL EQUILIBRIUM CONSTANTS
#    Values approximately at 25 degrees C
# ============================================================

KW = 1.0e-14

ACID_DATA = {
    "Formic acid (HCOOH)": {
        "type": "weak_monoprotic",
        "Ka": 1.77e-4
    },
    "Acetic acid (CH3COOH)": {
        "type": "weak_monoprotic",
        "Ka": 1.75e-5
    },
    "Hydrochloric acid (HCl)": {
        "type": "strong_monoprotic"
    },
    "Sulfuric acid (H2SO4)": {
        "type": "diprotic",
        "Ka2": 1.2e-2
    }
}

# ============================================================
# 3. CHEMICAL EQUILIBRIUM SOLVER
# ============================================================

def charge_balance_residual(log_h, acid_total, sodium_total, acid_name):
    """
    Calculates the electroneutrality residual.

    acid_total:
        Total analytical acid concentration (mol/L).

    sodium_total:
        Total sodium concentration (mol/L).

    log_h:
        log10 of hydrogen-ion concentration.
    """

    h = 10.0 ** log_h
    oh = KW / h

    acid_type = ACID_DATA[acid_name]["type"]

    if acid_type == "weak_monoprotic":

        ka = ACID_DATA[acid_name]["Ka"]

        # Concentration of dissociated acid anion
        acid_anion = acid_total * ka / (ka + h)

        negative_charge = oh + acid_anion

    elif acid_type == "strong_monoprotic":

        # Strong acid is treated as completely dissociated
        negative_charge = oh + acid_total

    elif acid_type == "diprotic":

        ka2 = ACID_DATA[acid_name]["Ka2"]

        # First dissociation is assumed complete.
        # Calculate second dissociation of bisulfate.
        hso4 = acid_total * h / (h + ka2)
        so4 = acid_total * ka2 / (h + ka2)

        negative_charge = oh + hso4 + 2.0 * so4

    else:
        raise ValueError("Unsupported acid type.")

    positive_charge = h + sodium_total

    return positive_charge - negative_charge


def calculate_ph(acid_total, sodium_total, acid_name):
    """
    Calculates pH by solving the electroneutrality equation
    using bisection in log10 hydrogen-ion concentration.

    This avoids selecting an arbitrary polynomial root.
    """

    if acid_total < 0 or sodium_total < 0:
        raise ValueError("Concentrations cannot be negative.")

    low = -16.0
    high = 1.0

    f_low = charge_balance_residual(
        low, acid_total, sodium_total, acid_name
    )

    f_high = charge_balance_residual(
        high, acid_total, sodium_total, acid_name
    )

    if f_low * f_high > 0:
        raise ValueError(
            "Could not bracket the hydrogen-ion concentration."
        )

    for _ in range(120):

        mid = (low + high) / 2.0

        f_mid = charge_balance_residual(
            mid, acid_total, sodium_total, acid_name
        )

        if f_mid > 0:
            high = mid
        else:
            low = mid

    log_h = (low + high) / 2.0

    return -log_h


# ============================================================
# 4. TANK MATERIAL BALANCES
# ============================================================

def tank_balance(
    acid_total,
    sodium_total,
    acid_feed_flow,
    base_feed_flow,
    water_flow,
    acid_feed_conc,
    base_feed_conc,
    tank_volume
):
    """
    Dynamic balances for:
    1. Total analytical acid component
    2. Total sodium concentration

    Assumptions:
    - Perfect mixing
    - Constant tank volume
    - Outlet flow equals total inlet flow
    """

    total_flow = (
        acid_feed_flow
        + base_feed_flow
        + water_flow
    )

    d_acid_dt = (
        acid_feed_flow * acid_feed_conc
        - total_flow * acid_total
    ) / tank_volume

    d_sodium_dt = (
        base_feed_flow * base_feed_conc
        - total_flow * sodium_total
    ) / tank_volume

    return d_acid_dt, d_sodium_dt


# ============================================================
# 5. CONTROL PERFORMANCE METRICS
# ============================================================

def calculate_performance(time, pv, sv, initial_ph, step_time, tolerance):
    """
    Calculates rise time, settling time, overshoot and
    final steady-state error for a setpoint step.
    """

    target = sv[-1]
    step_size = target - initial_ph

    step_index = int(np.argmin(np.abs(time - step_time)))

    if abs(step_size) < 1e-9:
        rise_time = None
        overshoot = 0.0
    else:
        if step_size > 0:
            level_10 = initial_ph + 0.10 * step_size
            level_90 = initial_ph + 0.90 * step_size

            crossing_10 = np.where(
                pv[step_index:] >= level_10
            )[0]

            crossing_90 = np.where(
                pv[step_index:] >= level_90
            )[0]

            peak = np.max(pv[step_index:])

            overshoot = max(
                0.0,
                (peak - target) / abs(step_size) * 100.0
            )

        else:
            level_10 = initial_ph + 0.10 * step_size
            level_90 = initial_ph + 0.90 * step_size

            crossing_10 = np.where(
                pv[step_index:] <= level_10
            )[0]

            crossing_90 = np.where(
                pv[step_index:] <= level_90
            )[0]

            minimum = np.min(pv[step_index:])

            overshoot = max(
                0.0,
                (target - minimum) / abs(step_size) * 100.0
            )

        if len(crossing_10) and len(crossing_90):
            t10 = time[step_index + crossing_10[0]]
            t90 = time[step_index + crossing_90[0]]
            rise_time = max(0.0, t90 - t10)
        else:
            rise_time = None

    # Settling time: all remaining samples must stay
    # inside the specified tolerance around the target.
    within_band = np.abs(pv[step_index:] - target) <= tolerance

    remaining_within = np.flip(
        np.logical_and.accumulate(np.flip(within_band))
    )

    settling_indices = np.where(remaining_within)[0]

    if len(settling_indices):
        settling_time = (
            time[step_index + settling_indices[0]] - step_time
        )
    else:
        settling_time = None

    final_error = target - pv[-1]

    return {
        "rise_time": rise_time,
        "settling_time": settling_time,
        "overshoot": overshoot,
        "final_error": final_error
    }


# ============================================================
# 6. COMPLETE PROCESS SIMULATION
# ============================================================

def run_simulation(
    acid_name,
    acid_feed_conc,
    base_feed_conc,
    initial_acid,
    initial_sodium,
    target_ph,
    simulation_duration,
    kp,
    ki,
    kd,
    controller_type,
    acid_speed,
    water_on,
    water_flow_rate,
    tank_volume,
    acid_flow_per_rev,
    base_flow_max,
    setpoint_step_time
):

    dt = 1.0

    steps = int(simulation_duration / dt) + 1

    time = np.arange(steps) * dt

    # Initial chemical composition
    acid_total = initial_acid
    sodium_total = initial_sodium

    initial_ph = calculate_ph(
        acid_total,
        sodium_total,
        acid_name
    )

    # Pump flow rates
    acid_flow = acid_flow_per_rev * acid_speed

    water_flow = water_flow_rate if water_on else 0.0

    # Controller memory
    integral = 0.0
    previous_pv = initial_ph

    # Output histories
    ph_history = np.zeros(steps)
    sv_history = np.zeros(steps)
    acid_history = np.zeros(steps)
    sodium_history = np.zeros(steps)
    base_output_history = np.zeros(steps)
    base_flow_history = np.zeros(steps)

    for i in range(steps):

        # Calculate pH from current chemical composition
        pv = calculate_ph(
            acid_total,
            sodium_total,
            acid_name
        )

        # Initially hold the original pH, then apply a setpoint step
        if time[i] < setpoint_step_time:
            sv = initial_ph
        else:
            sv = target_ph

        error = sv - pv

        # Derivative on measurement to avoid derivative kick
        if controller_type == "PID":
            derivative = -kd * (pv - previous_pv) / dt
        else:
            derivative = 0.0

        # Integral contribution
        if controller_type in ["PI", "PID"]:
            integral_candidate = integral + error * dt
            raw_candidate = (
                kp * error
                + ki * integral_candidate
                + derivative
            )
        else:
            integral_candidate = integral
            raw_candidate = kp * error

        # Controller output saturation
        saturated_candidate = np.clip(raw_candidate, 0.0, 1.0)

        # Conditional integration anti-windup
        if controller_type in ["PI", "PID"]:

            if (
                0.0 <= raw_candidate <= 1.0
                or (raw_candidate > 1.0 and error < 0)
                or (raw_candidate < 0.0 and error > 0)
            ):
                integral = integral_candidate

            # Recalculate output using accepted integral
            raw_output = (
                kp * error
                + ki * integral
                + derivative
            )

        else:
            raw_output = kp * error

        # Normalized controller output, 0 to 1
        controller_output = np.clip(raw_output, 0.0, 1.0)

        # Instantaneous base pump model
        base_flow = controller_output * base_flow_max

        # Record current values
        ph_history[i] = pv
        sv_history[i] = sv
        acid_history[i] = acid_total
        sodium_history[i] = sodium_total
        base_output_history[i] = controller_output * 100.0
        base_flow_history[i] = base_flow

        previous_pv = pv

        # Integrate tank balances
        if i < steps - 1:

            d_acid, d_sodium = tank_balance(
                acid_total,
                sodium_total,
                acid_flow,
                base_flow,
                water_flow,
                acid_feed_conc,
                base_feed_conc,
                tank_volume
            )

            acid_total += d_acid * dt
            sodium_total += d_sodium * dt

            # Prevent small numerical negative concentrations
            acid_total = max(0.0, acid_total)
            sodium_total = max(0.0, sodium_total)

    return {
        "time": time,
        "sv": sv_history,
        "pv": ph_history,
        "acid": acid_history,
        "sodium": sodium_history,
        "base_output": base_output_history,
        "base_flow": base_flow_history,
        "initial_ph": initial_ph,
        "final_acid": acid_total,
        "final_sodium": sodium_total
    }


# ============================================================
# 7. SIDEBAR: CHEMICAL SYSTEM
# ============================================================

st.sidebar.header("🧪 Chemical System")

acid_name = st.sidebar.selectbox(
    "Select Acid",
    list(ACID_DATA.keys()),
    index=0
)

st.sidebar.write("Base: Sodium hydroxide (NaOH)")

st.sidebar.subheader("Feed Concentrations")

acid_feed_conc = st.sidebar.number_input(
    "Acid feed concentration (mol/L)",
    min_value=0.001,
    max_value=1.0,
    value=0.1,
    step=0.01,
    format="%.4f"
)

base_feed_conc = st.sidebar.number_input(
    "NaOH feed concentration (mol/L)",
    min_value=0.001,
    max_value=1.0,
    value=0.1,
    step=0.01,
    format="%.4f"
)

st.sidebar.caption(
    "For H2SO4, acid concentration means mol/L of H2SO4 formula units."
)

st.sidebar.caption("Equilibrium temperature: 25°C (fixed in this version).")


# ============================================================
# 8. SIDEBAR: INITIAL CONDITIONS
# ============================================================

st.sidebar.header("⚗️ Initial Tank Conditions")

initial_acid = st.sidebar.number_input(
    "Initial total acid concentration (mol/L)",
    min_value=0.0,
    max_value=1.0,
    value=0.0132,
    step=0.001,
    format="%.5f"
)

initial_sodium = st.sidebar.number_input(
    "Initial total sodium concentration (mol/L)",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.001,
    format="%.5f"
)

tank_volume = st.sidebar.number_input(
    "Effective tank volume (L)",
    min_value=0.1,
    max_value=20.0,
    value=2.0,
    step=0.5
)


# ============================================================
# 9. SIDEBAR: PROCESS PARAMETERS
# ============================================================

st.sidebar.header("⚙️ Pump & Process Parameters")

water_on = st.sidebar.toggle(
    "Water Pump (ON/OFF)",
    value=True
)

water_flow_rate = st.sidebar.number_input(
    "Water flow rate (L/s)",
    min_value=0.0,
    max_value=0.02,
    value=0.002,
    step=0.0005,
    format="%.5f"
)

acid_speed = st.sidebar.slider(
    "Acid Pump Speed (rev/sec)",
    min_value=0.0,
    max_value=2.0,
    value=1.0,
    step=0.1
)

acid_flow_per_rev = st.sidebar.number_input(
    "Acid flow per rev/sec (L/s)",
    min_value=0.0,
    max_value=0.002,
    value=0.000304,
    step=0.00001,
    format="%.6f"
)

base_flow_max = st.sidebar.number_input(
    "Maximum Base Pump Flow (L/s)",
    min_value=0.00001,
    max_value=0.01,
    value=0.0006,
    step=0.0001,
    format="%.6f"
)

st.sidebar.caption("Base pump response: instantaneous, matching the initial Simulink model.")


# ============================================================
# 10. SIDEBAR: CONTROLLER
# ============================================================

st.sidebar.header("🎛️ Controller Settings")

controller_type = st.sidebar.selectbox(
    "Controller Type",
    ["P", "PI", "PID"],
    index=1
)

target_ph = st.sidebar.slider(
    "Set Value (SV) - Target pH",
    min_value=0.0,
    max_value=14.0,
    value=4.0,
    step=0.05
)

kp = st.sidebar.number_input(
    "Proportional Gain (Kp)",
    min_value=0.0,
    max_value=2.0,
    value=0.12,
    step=0.01,
    format="%.4f"
)

ki = st.sidebar.number_input(
    "Integral Gain (Ki)",
    min_value=0.0,
    max_value=0.05,
    value=0.00025,
    step=0.00005,
    format="%.5f"
)

kd = st.sidebar.number_input(
    "Derivative Gain (Kd)",
    min_value=0.0,
    max_value=1.0,
    value=0.0,
    step=0.01,
    format="%.4f"
)

st.sidebar.caption(
    "Controller output is clamped between 0% and 100%. "
    "Conditional integration provides anti-windup."
)


# ============================================================
# 11. SIDEBAR: SIMULATION SETTINGS
# ============================================================

st.sidebar.header("⏱️ Simulation Settings")

simulation_duration = st.sidebar.slider(
    "Simulation Duration (seconds)",
    min_value=500,
    max_value=4000,
    value=3000,
    step=100
)

setpoint_step_time = st.sidebar.number_input(
    "Setpoint step time (seconds)",
    min_value=0,
    max_value=500,
    value=30,
    step=5
)

tolerance = st.sidebar.number_input(
    "Settling tolerance (pH units)",
    min_value=0.01,
    max_value=0.5,
    value=0.05,
    step=0.01
)


# ============================================================
# 12. RUN SIMULATION
# ============================================================

try:

    result = run_simulation(
        acid_name=acid_name,
        acid_feed_conc=acid_feed_conc,
        base_feed_conc=base_feed_conc,
        initial_acid=initial_acid,
        initial_sodium=initial_sodium,
        target_ph=target_ph,
        simulation_duration=simulation_duration,
        kp=kp,
        ki=ki,
        kd=kd,
        controller_type=controller_type,
        acid_speed=acid_speed,
        water_on=water_on,
        water_flow_rate=water_flow_rate,
        tank_volume=tank_volume,
        acid_flow_per_rev=acid_flow_per_rev,
        base_flow_max=base_flow_max,
        setpoint_step_time=setpoint_step_time
    )

except Exception as error:

    st.error(f"Simulation error: {error}")
    st.stop()


# ============================================================
# 13. EXTRACT RESULTS
# ============================================================

time = result["time"]
pv = result["pv"]
sv = result["sv"]

initial_ph = result["initial_ph"]

final_ph = pv[-1]
final_sv = sv[-1]
final_error = final_sv - final_ph

final_base_output = result["base_output"][-1]
final_base_flow = result["base_flow"][-1]

metrics = calculate_performance(
    time,
    pv,
    sv,
    initial_ph,
    setpoint_step_time,
    tolerance
)


# ============================================================
# 14. CONTROL STATUS AND CHEMICAL STATUS
# ============================================================

last_window = min(60, len(pv))

is_at_setpoint = np.all(
    np.abs(pv[-last_window:] - final_sv) <= tolerance
)

if is_at_setpoint:

    control_status = "At Setpoint"

elif final_base_output >= 99.5 and final_error > tolerance:

    control_status = "Base Pump Saturated"

elif final_error > tolerance:

    control_status = "Below Target"

elif final_error < -tolerance:

    control_status = "Above Target"

else:

    control_status = "Approaching Target"


if final_ph < 6.95:
    chemical_status = "Acidic"
elif final_ph > 7.05:
    chemical_status = "Alkaline"
else:
    chemical_status = "Approximately Neutral"


# ============================================================
# 15. MAIN DASHBOARD METRICS
# ============================================================

st.subheader("Process Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Initial pH",
    f"{initial_ph:.3f}"
)

col2.metric(
    "Present Value (PV)",
    f"{final_ph:.3f}",
    delta=f"{final_error:.3f} pH error"
)

col3.metric(
    "Base Pump Output",
    f"{final_base_output:.2f}%"
)

col4.metric(
    "Chemical Condition",
    chemical_status
)

col5, col6, col7, col8 = st.columns(4)

col5.metric(
    "Target pH",
    f"{target_ph:.2f}"
)

col6.metric(
    "Control Status",
    control_status
)

col7.metric(
    "Base Flow Rate",
    f"{final_base_flow * 1000:.4f} mL/s"
)

col8.metric(
    "Simulation Duration",
    f"{simulation_duration} s"
)


# ============================================================
# 16. PERFORMANCE METRICS
# ============================================================

st.subheader("Control Performance")

p1, p2, p3, p4 = st.columns(4)

p1.metric(
    "Rise Time",
    "Not reached" if metrics["rise_time"] is None
    else f'{metrics["rise_time"]:.1f} s'
)

p2.metric(
    "Settling Time",
    "Not settled" if metrics["settling_time"] is None
    else f'{metrics["settling_time"]:.1f} s'
)

p3.metric(
    "Overshoot",
    f'{metrics["overshoot"]:.2f}%'
)

p4.metric(
    "Final Error",
    f'{metrics["final_error"]:.4f} pH'
)


# ============================================================
# 17. TABS FOR GRAPHS AND MODEL INFORMATION
# ============================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📈 pH Response",
    "⚙️ Controller & Pumps",
    "🧪 Chemical Composition",
    "ℹ️ Model Information"
])


# ============================================================
# TAB 1: pH RESPONSE
# ============================================================

with tab1:

    fig_ph = go.Figure()

    fig_ph.add_trace(
        go.Scatter(
            x=time,
            y=sv,
            mode="lines",
            name="Setpoint (SV)",
            line=dict(color="orange", width=2, dash="dash")
        )
    )

    fig_ph.add_trace(
        go.Scatter(
            x=time,
            y=pv,
            mode="lines",
            name="Process Variable (PV)",
            line=dict(color="#0072B2", width=3)
        )
    )

    fig_ph.add_vline(
        x=setpoint_step_time,
        line_dash="dot",
        line_color="gray",
        annotation_text="Setpoint change"
    )

    fig_ph.update_layout(
        title="Closed-Loop pH Response",
        xaxis_title="Time (seconds)",
        yaxis_title="pH",
        height=500,
        template="plotly_white",
        hovermode="x unified"
    )

    st.plotly_chart(fig_ph, use_container_width=True)

    st.caption(
        "The blue line represents pH calculated from chemical "
        "composition. The orange line represents the desired pH."
    )


# ============================================================
# TAB 2: CONTROLLER AND PUMP RESPONSE
# ============================================================

with tab2:

    fig_pump = go.Figure()

    fig_pump.add_trace(
        go.Scatter(
            x=time,
            y=result["base_output"],
            mode="lines",
            name="Base Pump Output (%)",
            line=dict(color="#D62728", width=2)
        )
    )

    fig_pump.update_layout(
        title="Controller Output / Base Pump Demand",
        xaxis_title="Time (seconds)",
        yaxis_title="Pump Output (%)",
        yaxis=dict(range=[0, 105]),
        height=400,
        template="plotly_white"
    )

    st.plotly_chart(fig_pump, use_container_width=True)

    fig_flow = go.Figure()

    fig_flow.add_trace(
        go.Scatter(
            x=time,
            y=result["base_flow"] * 1000,
            mode="lines",
            name="Base Flow Rate",
            line=dict(color="green", width=2)
        )
    )

    fig_flow.update_layout(
        title="Base Pump Flow Rate",
        xaxis_title="Time (seconds)",
        yaxis_title="Base Flow (mL/s)",
        height=400,
        template="plotly_white"
    )

    st.plotly_chart(fig_flow, use_container_width=True)


# ============================================================
# TAB 3: CHEMICAL COMPOSITION
# ============================================================

with tab3:

    fig_conc = go.Figure()

    fig_conc.add_trace(
        go.Scatter(
            x=time,
            y=result["acid"],
            mode="lines",
            name="Total Acid Component",
            line=dict(color="red", width=2)
        )
    )

    fig_conc.add_trace(
        go.Scatter(
            x=time,
            y=result["sodium"],
            mode="lines",
            name="Total Sodium",
            line=dict(color="blue", width=2)
        )
    )

    fig_conc.update_layout(
        title="Tank Chemical Composition",
        xaxis_title="Time (seconds)",
        yaxis_title="Analytical Concentration (mol/L)",
        height=450,
        template="plotly_white",
        hovermode="x unified"
    )

    st.plotly_chart(fig_conc, use_container_width=True)

    st.write("### Final Tank Composition")

    st.write({
        "Acid component (mol/L)": round(result["final_acid"], 6),
        "Total sodium (mol/L)": round(result["final_sodium"], 6)
    })


# ============================================================
# TAB 4: MODEL INFORMATION
# ============================================================

with tab4:

    st.subheader("Selected Chemical System")

    st.write(f"**Acid:** {acid_name}")
    st.write("**Base:** Sodium hydroxide (NaOH)")
    st.write("**Temperature:** 25°C")
    st.write("**Reactor:** Perfectly mixed CSTR")
    st.write("**Pump response:** Instantaneous")
    st.write(f"**Controller:** {controller_type}")
    st.write("**Numerical method:** Explicit Euler integration")
    st.write("**Time step:** 1 second")

    st.subheader("Operating Conditions")

    st.write({
        "Acid feed concentration (mol/L)": acid_feed_conc,
        "NaOH feed concentration (mol/L)": base_feed_conc,
        "Initial acid concentration (mol/L)": initial_acid,
        "Initial sodium concentration (mol/L)": initial_sodium,
        "Initial calculated pH": round(initial_ph, 5),
        "Tank volume (L)": tank_volume,
        "Acid pump speed (rev/s)": acid_speed,
        "Water pump": "ON" if water_on else "OFF",
        "Water flow (L/s)": water_flow_rate if water_on else 0.0,
        "Maximum base flow (L/s)": base_flow_max
    })

    st.subheader("Model Equations")

    st.latex(
        r"F_T=F_w+F_a+F_b"
    )

    st.latex(
        r"\frac{dC_A}{dt}="
        r"\frac{F_aC_{A,in}-F_TC_A}{V}"
    )

    st.latex(
        r"\frac{dC_{Na}}{dt}="
        r"\frac{F_bC_{B,in}-F_TC_{Na}}{V}"
    )

    st.latex(
        r"u(t)=K_pe(t)+K_i\int e(t)\,dt"
    )

    st.latex(
        r"F_b=uF_{b,\max},\qquad 0\leq u\leq1"
    )

    st.subheader("Model Assumptions")

    st.markdown("""
    - Perfect mixing inside the tank.
    - Constant tank volume.
    - Outlet flow equals total inlet flow.
    - Water is treated as pure water.
    - NaOH is treated as a fully dissociated strong base.
    - Chemical equilibrium is assumed instantaneous.
    - Acid/base activities are approximated by concentrations.
    - Equilibrium constants are fixed at approximately 25°C.
    - No additional buffer, salt, gas absorption or precipitation.
    - Pump response is instantaneous.
    - The pH sensor is ideal; sensor delay and noise are not included.
    """)

    st.warning(
        "This is a mechanistic simulation model. It is not yet "
        "connected to live laboratory sensors or pumps. Its predictions "
        "must be validated against experimental measurements."
    )

st.divider()

st.caption(
    "PIEAS | Automated pH Control Module | "
    "Mechanistic Simulation-Based Digital Twin Prototype"
)
