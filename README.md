# 🧪 Automated pH Control Module — Digital Twin

[![Streamlit App](https://streamlit.io)](https://streamlit.app)
![Python](https://shields.io)
![MATLAB & Simulink](https://shields.io)
![Domain](https://shields.io)

An interactive, physics-based **Digital Twin** of a laboratory-scale automated **pH Neutralization Control Module**, developed in the **Department of Chemical Engineering, Pakistan Institute of Engineering and Applied Sciences (PIEAS)**.

This project models the nonlinear acid–base neutralization of weak formic acid (HCOOH) with a strong base (NaOH) under closed-loop **Proportional-Integral (PI)** control—implemented both as a continuous-time block model in **MATLAB/Simulink** and as an interactive web application in **Python (Streamlit)**.

---

## 📸 Dashboard & Simulation Preview

> *(Tip: Create an `assets/` folder in your repo, upload your screenshots there, and update the paths below)*

| Interactive Streamlit Web Interface | MATLAB / Simulink Control Loop |
| :---: | :---: |
| ![Streamlit Dashboard](assets/streamlit_dashboard.png) | ![Simulink Model](assets/simulink_model.png) |

---

## 🎯 Engineering Motivation

Industrial wastewater streams frequently require pH neutralization prior to environmental discharge. However, pH control is a classic benchmark problem in chemical process instrumentation due to:
1. **Severe Nonlinearity:** The titration curve spans several orders of magnitude in \([\text{H}^+]\) concentration, exhibiting a steep vertical slope near the equivalence point.
2. **Weak-Acid Buffering:** Partial neutralization of weak acids (such as formic acid, \(pK_a \approx 3.75\)) creates a buffering plateau that resists pH change and demands sustained integral action without causing integral windup.

This digital twin enables safe virtual experimentation with controller gains (\(K_p, K_i\)), feed flow rates, reactor volumes, and setpoints without consuming chemical reagents.

---

## 🔬 Mathematical & Chemical Formulation

### 1. Unsteady-State Component Mass Balances
For a well-mixed reactor of volume V receiving water (\(F_w\)), acid (\(F_a\)), and base (\(F_b\)) streams:

\[\frac{dC_A}{dt} = \frac{F_a C_{A,\text{in}} - F_T C_A}{V}\]

\[\frac{dC_{\text{Na}}}{dt} = \frac{F_b C_{B,\text{in}} - F_T C_{\text{Na}}}{V}\]

Where \(C_A = [\text{HCOOH}] + [\text{HCOO}^-]\) is the total analytical acid concentration, \(C_{\text{Na}} = [\text{Na}^+]\) is the conserved sodium ion concentration, and \(F_T\) is the volumetric outflow.

### 2. Chemical Equilibrium & Electroneutrality
Using the formic acid dissociation constant (\(K_a = 1.77 \times 10^{-4}\)) and water auto-ionization constant (\(K_w = 1.0 \times 10^{-14}\)), the electroneutrality condition (\([\text{H}^+] + [\text{Na}^+] = [\text{OH}^-] + [\text{HCOO}^-]\)) yields:

\[[\text{H}^+] + C_{\text{Na}} - \frac{K_w}{[\text{H}^+]} - \frac{C_A K_a}{K_a + [\text{H}^+]} = 0\]

* **MATLAB/Simulink:** Expanded into a deterministic cubic polynomial in \([\text{H}^+]\) and solved analytically at each step.
* **Python Backend:** Solved via bounded bisection search to machine precision, returning \(\text{pH} = -\log_{10}([\text{H}^+])\).

### 3. Discrete PI Controller with Anti-Windup
The manipulated variable \(u(t) \in [0, 1]\) modulates the NaOH dosing pump flow (\(F_b = u(t) \cdot F_{b,\max}\)) using conditional integration anti-windup to prevent saturation overshoot across the buffer zone.

---

## ✨ Key Features

* **Dual Implementation (Simulink + Python):** Verified consistency between continuous-time Simulink block diagrams and discrete Python solvers.
* **Multi-Stage Process Simulation:** Models sequential lab operations—distilled water filling, acid dosing, and closed-loop PI neutralization.
* **Controller Performance Analytics:** Automatically calculates **Rise Time**, **Settling Time (± 0.02 pH)**, **Overshoot**, and **Steady-State Error**.
* **Endpoint Protection Testing:** Includes a toggleable numerical endpoint-protection algorithm to compare pure PI behavior against predictive dose limiting near steep equivalence cliffs.
* **Data Export:** One-click CSV export of full time-series concentrations, tank volume, pump duty cycle, and pH trajectories.

---

## 📂 Repository Structure

```text
pH-Control-Module-Digital-Twin/
│
├── app.py                     # Interactive Streamlit web application
├── requirements.txt           # Python dependencies
├── simulink/
│   ├── init_pH_twin.m         # MATLAB workspace initialization & constants
│   └── pH_Control_Twin.slx    # Simulink closed-loop dynamic model
├── assets/                    # Dashboard & Simulink screenshots
└── README.md                  # Project documentation
```

---

## 🚀 How to Run Locally

### Option 1: Python Web App (Streamlit)
1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd pH-Control-Module-Digital-Twin
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Launch the dashboard:**
   ```bash
   streamlit run app.py
   ```

### Option 2: MATLAB / Simulink Model
1. Open MATLAB and navigate to the `simulink/` directory.
2. Run `init_pH_twin.m` to load physical constants and calibrated PI gains into the Workspace.
3. Open `pH_Control_Twin.slx` and run the simulation (`Stop Time = 3000 s`).

---

## 🔮 Future Roadmap

* [ ] Add continuous overflow CSTR mode toggle alongside fed-batch mode.
* [ ] Overlay historical experimental lab curves directly onto the Streamlit response chart for live $R^2$ / RMSE validation.
* [ ] Implement `pyserial` / MQTT telemetry bridge to stream live pH transmitter readings from an ESP32/Arduino microcontroller.

---

## 👤 Author

**Z.RHJ**  
Undergraduate Student, Department of Chemical Engineering  

[![LinkedIn](https://shields.io)](https://linkedin.com)
[![GitHub](https://shields.io)](https://github.com)
