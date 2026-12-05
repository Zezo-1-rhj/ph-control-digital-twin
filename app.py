
import streamlit as st
import numpy as np
import plotly.graph_objects as go


# ============================================================
# 1. DASHBOARD CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="pH Control Module - Digital Twin",
    layout="wide"
)

st.title("🧪 Automated pH Control Module — Digital Twin")

st.caption(
    "Department of Chemical Engineering, PIEAS | "
    "Process Instrumentation & Control Lab"
)


# ============================================================
# 2. EXPERIMENTAL DATA FROM LAB REPORT (TABLE 1)
# ============================================================

exp_time = np.arange(30, 2850, 30)

exp_pH = [
    2.85, 2.86, 2.91, 2.95, 3.00, 3.04, 3.12, 3.16, 3.19, 3.21,
    3.22, 3.25, 3.28, 3.31, 3.34, 3.35, 3.38, 3.41, 3.43, 3.45,
    3.46, 3.48, 3.50, 3.51, 3.53, 3.55, 3.56, 3.58, 3.60, 3.61,
    3.62, 3.63, 3.64, 3.66, 3.66, 3.67, 3.69, 3.70, 3.71, 3.73,
    3.73, 3.74, 3.74, 3.75, 3.76, 3.77, 3.79, 3.80, 3.81, 3.82,
    3.82, 3.83, 3.84, 3.85, 3.86, 3.87, 3.87, 3.87, 3.86, 3.85,
    3.85, 3.85, 3.86, 3.87, 3.88, 3.88, 3.88, 3.90, 3.91, 3.92,
    3.92, 3.93, 3.93, 3.93, 3.94, 3.95, 3.95, 3.96, 3.96, 3.96,
    3.97, 3.97, 3.97, 3.97, 3.97, 3.98, 3.98, 3.99, 3.99, 3.99,
    3.99, 4.00, 4.00, 4.00
]


# ============================================================
# 3. PROCESS PARAMETERS
# ============================================================

V_TANK = 2.0

C_ACID_IN = 0.1
C_BASE_IN = 0.1

KA = 1.77e-4
KW = 1e-14

F_WATER_DEFAULT = 0.002
F_ACID_MAX = 0.000304
F_BASE_MAX = 0.0006

CA_INITIAL = 0.0132
CB_INITIAL = 0.0

OUTPUT_MIN = 0.0
OUTPUT_MAX = 1.0


# ============================================================
# 4. SIDEBAR: CONTROLLER SETTINGS
# ============================================================

st.sidebar.header("🎛️ Universal Controller Settings")

sv_target = st.sidebar.slider(
    "Set Value (SV) - Target pH",
    2.84, 10.0, 4.00, 0.05
)

sim_duration = st.sidebar.slider(
    "Simulation Duration (sec)",
    500, 4000, 3000, 100
)


# ============================================================
# 5. PI CONTROLLER SETTINGS
# ============================================================

st.sidebar.subheader("PI Controller Parameters")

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

# Derivative action is disabled to match the Simulink PI controller.
kd = 0.0

st.sidebar.caption("Derivative Gain (Kd) = 0")


# ============================================================
# 6. PUMP AND TANK SETTINGS
# ============================================================

st.sidebar.subheader("Pump & Tank Parameters")

water_on = st.sidebar.toggle(
    "Water Pump (ON/OFF)",
    value=True
)

acid_speed = st.sidebar.slider(
    "Acid Pump Speed (rev/sec)",
    0.0, 2.0, 1.0, 0.1
)

v_tank = st.sidebar.number_input(
    "Effective Tank Volume (L)",
    min_value=0.5,
    max_value=10.0,
    value=2.0,
    step=0.5
)

show_lab_data = st.sidebar.checkbox(
    "Overlay Lab Report Data (Table 1)",
    value=True
)


# ============================================================
# 7. CHEMICAL EQUILIBRIUM: pH CALCULATION
# ============================================================

def calc_ph(ca, cb, ka=KA, kw=KW):

    coeffs = [
        1.0,
        (ka + cb),
        (ka * cb - kw - ka * ca),
        -ka * kw
    ]

    roots = np.roots(coeffs)

    # Select numerically real and positive roots.
    real_roots = roots[
        np.abs(np.imag(roots)) < 1e-10
    ].real

    positive_roots = real_roots[
        real_roots > 0
    ]

    if len(positive_roots) == 0:
        raise ValueError(
            "No positive real hydrogen-ion concentration found."
        )

    h_plus = np.max(positive_roots)

    return -np.log10(h_plus)


# ============================================================
# 8. DYNAMIC PROCESS MODEL AND PI CONTROLLER
# ============================================================

def run_simulation():

    dt = 1.0

    steps = int(sim_duration / dt)

    t = np.arange(0, sim_duration, dt)

    # Pump flow rates
    f_water = F_WATER_DEFAULT if water_on else 0.0

    f_acid = F_ACID_MAX * acid_speed

    # Initial conditions
    ca = CA_INITIAL
    cb = CB_INITIAL

    # PI controller states
    integral = 0.0
    prev_error = 0.0

    # Output histories
    ph_hist = np.zeros(steps)
    sv_hist = np.zeros(steps)
    pump_hist = np.zeros(steps)

    # Simulation loop
    for i in range(steps):

        # Initial operating pH before setpoint change
        sv = 2.84 if t[i] < 30 else sv_target

        # Calculate present pH
        pv = calc_ph(ca, cb)

        # Controller error
        error = sv - pv

        # PI controller equation
        raw_out = (
            kp * error
            + ki * integral
        )

        # Apply output limits: 0 to 1
        clamped_out = np.clip(
            raw_out,
            OUTPUT_MIN,
            OUTPUT_MAX
        )

        # Conditional integration (anti-windup)
        if OUTPUT_MIN < raw_out < OUTPUT_MAX:
            integral += error * dt

        # Base pump flow rate
        f_base = clamped_out * F_BASE_MAX

        # Total tank flow
        f_total = f_water + f_acid + f_base

        # Tank mass balances
        dca_dt = (
            f_acid * C_ACID_IN - f_total * ca
        ) / v_tank

        dcb_dt = (
            f_base * C_BASE_IN - f_total * cb
        ) / v_tank

        # Update concentrations using Euler integration
        ca += dca_dt * dt
        cb += dcb_dt * dt

        # Store previous error
        prev_error = error

        # Save simulation outputs
        ph_hist[i] = pv
        sv_hist[i] = sv
        pump_hist[i] = clamped_out * 100.0

    return t, sv_hist, ph_hist, pump_hist


# ============================================================
# 9. RUN SIMULATION
# ============================================================

t, sv_hist, ph_hist, pump_hist = run_simulation()


# ============================================================
# 10. DISPLAY PERFORMANCE INDICATORS
# ============================================================

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "🎯 Set Value (SV)",
    f"{sv_hist[-1]:.2f} pH"
)

col2.metric(
    "📟 Present Value (PV)",
    f"{ph_hist[-1]:.2f} pH",
    delta=f"{ph_hist[-1] - sv_hist[-1]:.2f} error"
)

col3.metric(
    "⚙️ Base Pump Output",
    f"{pump_hist[-1]:.1f} %"
)

col4.metric(
    "🧪 Buffer Status",
    "Neutralized"
    if abs(ph_hist[-1] - sv_hist[-1]) < 0.05
    else "Regulating"
)


# ============================================================
# 11. PLOT CLOSED-LOOP pH RESPONSE
# ============================================================

fig = go.Figure()

# Setpoint
fig.add_trace(
    go.Scatter(
        x=t,
        y=sv_hist,
        mode="lines",
        name="Setpoint (SV)",
        line=dict(
            color="orange",
            width=2,
            dash="dash"
        )
    )
)

# Simulated process variable
fig.add_trace(
    go.Scatter(
        x=t,
        y=ph_hist,
        mode="lines",
        name="Digital Twin (PV)",
        line=dict(
            color="#0072B2",
            width=3
        )
    )
)

# Experimental laboratory data
if show_lab_data and sv_target == 4.00:

    fig.add_trace(
        go.Scatter(
            x=exp_time,
            y=exp_pH,
            mode="markers",
            name="Lab Report Data (Table 1)",
            marker=dict(
                color="crimson",
                size=6
            )
        )
    )


# Plot formatting
fig.update_layout(
    title="Closed-Loop pH Neutralization Response",
    xaxis_title="Time (seconds)",
    yaxis_title="pH",
    yaxis=dict(
        range=[2.5, max(4.5, sv_target + 0.5)]
    ),
    height=480,
    template="plotly_white"
)

st.plotly_chart(
    fig,
    use_container_width=True
)


# ============================================================
# 12. DISPLAY SIMULATION INFORMATION
# ============================================================

st.subheader("Simulation Information")

info_col1, info_col2, info_col3 = st.columns(3)

info_col1.metric(
    "Controller Type",
    "PI Controller"
)

info_col2.metric(
    "Simulation Duration",
    f"{sim_duration} sec"
)

info_col3.metric(
    "Time Step",
    "1 sec"
)

st.caption(
    "Model basis: CSTR mass balances, formic acid–NaOH "
    "equilibrium, and PI feedback control."
)
