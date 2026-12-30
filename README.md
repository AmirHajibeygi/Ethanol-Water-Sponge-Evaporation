# Ethanol–Water Evaporation from a Spherical Sponge in a Sealed Container

**TRANSPORT PHENOMENA · SIMULATION**  
[Research portfolio](https://github.com/AmirHajibeygi) · [All projects](https://github.com/AmirHajibeygi?tab=repositories)

---

<div align="center">

<img src="figures/liquid-snapshots.gif" alt="Two reported simulation snapshots at 0.1 and 4 hours; this is a comparison, not a continuous recording." width="680">

<sub>Two reported simulation snapshots at 0.1 and 4 hours; this is a comparison, not a continuous recording.</sub>

</div>

## Project at a glance

| | |
| --- | --- |
| **Problem** | How do internal diffusion and evaporation interact in a closed vessel? |
| **Method** | Couple liquid diffusion, interfacial mass transfer and vapor accumulation in a numerical model. |
| **Result and scope** | The supplied examples show early and later concentration fields; conservation and convergence require further checks. |

**Contents:** [Project overview](#project-overview) · [Physical system and assumptions](#physical-system-and-assumptions) · [Model formulation](#model-formulation) · [Numerical approach](#numerical-approach) · [Example results](#example-results) · [Extended model](#extended-model) · [Repository contents](#repository-contents) · [Running locally](#running-locally) · [or](#or) · [Limitations and future checks](#limitations-and-future-checks)

**Related projects:** [heat-transfer simulation](https://github.com/AmirHajibeygi/Solar-Panel-Heat-Transfer)

---

> **Python setup:** Install the project dependencies with `python -m pip install -r requirements.txt`. Versions are unpinned; see the setup and limitations below for external software and configuration.

## Project overview

This project simulates the evaporation of an ethanol–water mixture from a porous spherical sponge placed in a closed, nitrogen-filled vessel. It couples diffusion inside the sponge with evaporation from the exposed surface and the accumulation of ethanol and water vapor in a finite gas volume. A browser interface lets the user run simulations and visualize predicted concentration fields and gas-phase histories.

The central question is how evaporation and internal diffusion interact when vapor cannot escape. As vapor accumulates, the interfacial driving force decreases. Changes in sponge size, temperature, and simulation time affect both the amount of liquid available and the modeled gas-phase response.

Two implementations are supplied:

- **`Part_a.py`**: the base evaporation–diffusion model with a fixed-temperature treatment.
- **`Part_b.py`**: an extended, exploratory model with thermal effects, temperature-dependent properties, and a moving wet boundary. The original project notes describe this part as potentially incomplete.

The report presents simulation results and discusses verification, but the code and reported numerical claims have not been independently validated for this repository. The models are computational studies, not experimental measurements.

## Physical system and assumptions

The reference geometry is a cylindrical vessel with a radius of 15 cm and height of 40 cm. A spherical sponge rests inside it; the default sponge-to-container radius ratio in `Part_a.py` is 0.4. The base case uses an initial liquid ethanol mole fraction of 0.85, sponge porosity of 0.3, a temperature of 15 °C, and an exposed-surface angular limit of `0.985π`. The code uses a nominal pressure of 1.01325 bar.

The gas phase is represented as a finite, well-mixed volume initially containing nitrogen. The report treats the liquid in the porous sponge as a binary mixture and uses an effective liquid diffusivity based on porosity. The exposed surface exchanges ethanol and water with the gas; the remainder is treated as non-evaporating. The gas-phase concentration used by the base implementation is calculated from the specified pressure and temperature. A rigid sealed vessel can exhibit pressure changes as vapor accumulates, so the fixed-pressure representation and its thermodynamic consequences should be examined for any new application.

## Model formulation

### Liquid-phase diffusion

Concentrations vary in radial position and polar angle inside the sponge. The numerical grid is axisymmetric, and a finite-volume treatment uses spherical control-volume geometry to represent diffusion through the porous medium. The model uses an effective diffusivity `D_eff = ε D_liq` in the base implementation.

At the center and symmetry boundaries, the implementation applies zero-gradient conditions. At the exposed outer surface, a mass-transfer boundary links the liquid to the gas. The implementation limits the evaporative flux to prevent removal beyond its specified local availability and gradient limits.

### Vapor–liquid equilibrium and interfacial transfer

The base code computes temperature-dependent saturation pressures with a Wagner-type relation and applies liquid-phase activity coefficients to represent non-ideal ethanol–water equilibrium. Equilibrium vapor composition, the current gas composition, and a mass-transfer coefficient determine a driving force for each component.

The conceptual relationship is:

```text
liquid composition → equilibrium vapor composition → interfacial driving force
                    ↑                                  ↓
              internal diffusion ← evaporation → vapor accumulation
```

As the gas concentrations rise, the driving force can decrease. The code includes a saturation-detection rule; its activation is a numerical/model criterion and should not be confused with proof of complete thermodynamic equilibrium throughout both phases.

### Gas accumulation

Evaporated material accumulates in the modeled gas volume. Because the vessel is closed, there is no continuous exhaust in the base scenario. The liquid and gas histories should be assessed together when checking component conservation. Both the assumed gas-volume treatment and how the implementation handles saturation and negative driving forces affect the predicted late-time response.

## Numerical approach

The base model uses spherical finite-volume geometry on a radial–angular grid. Its diffusion solver uses a Crank–Nicolson weighting of 0.5 and iterative updates. The simulation includes adaptive time-step logic, boundary flux limiting, and saturation detection. The code's default grid is 15 radial by 15 angular points.

The report discusses stability, analytical comparisons, conservation, and grid/time-step convergence. Those statements describe the original project's reported analysis; no independent convergence or conservation study was run while preparing this repository. For a new case, verify results with grid refinement, time-step refinement, per-component mass balances, and sensitivity to the flux limiter and stopping criteria.

## Example results

The animated cover compares two still frames from the reported run at **0.1 and 4 hours**. It does not show the intermediate trajectory or a new simulation.

The following figures are selected from the supplied project report. They illustrate its reference scenario and should be interpreted as results of that implementation and parameter set.

### Early-time liquid distribution

![Early-time ethanol and water concentrations in the sponge](figures/liquid-early.png)

The cross-sectional visualizations show modeled ethanol and water concentrations at the early reference time of 0.1 hour. The color scales differ between components; compare values using each panel's own legend.

### Early-time gas accumulation

![Early-time gas concentrations](figures/gas-early.png)

The gas-phase plot shows vapor concentrations increasing over the first 0.1 hour in the displayed case, when evaporation is active in the model.

### Later response

![Later liquid concentration distribution](figures/liquid-later.png)

![Later gas concentrations](figures/gas-later.png)

At four hours, the reported gas traces approach plateaus and the displayed liquid distributions differ from the early-time plots. The report interprets this as a transition toward diffusion-dominated behavior as the model's interfacial driving force decreases. A plateau in these figures alone does not demonstrate global equilibrium or verify conservation.

The report also explores an elevated temperature of 20 °C and a larger sponge-to-container radius ratio of 0.6, each at short and longer simulation times. Higher temperature changes vapor-pressure and transport parameters, while geometry changes both gas volume and exposed area; results should be compared only with their corresponding settings.

## Extended model

`Part_b.py` adds a thermal model, temperature-dependent properties, and a moving wet-radius representation. It also includes numerical smoothing for temperature fields and additional three-dimensional visualizations. These additions introduce further assumptions and numerical choices; the supplied project notes explicitly say this part may be incomplete. Compare its energy and mass balances, boundary conditions, wet-radius update, and grid/time-step dependence before using it for quantitative conclusions.

## Repository contents

| File or directory | Purpose |
| --- | --- |
| `Part_a.py` | Base diffusion–evaporation model and Flask interface. |
| `Part_b.py` | Exploratory thermal/moving-boundary extension and Flask interface. |
| `ReadMe.txt` | Original short usage note supplied with the project. |
| `figures/` | Selected concentration and gas-history figures from the project. |

## Running locally

The scripts import Python packages NumPy, Matplotlib, and Flask. `Part_b.py` additionally imports SciPy. Install the dependencies in a suitable Python environment:

```bash
python -m pip install numpy matplotlib flask scipy
```

Start one application at a time:

```bash
python Part_a.py
# or
python Part_b.py
```

Open `http://127.0.0.1:5000` in a browser. The interface offers simulation-time, sponge-radius ratio, and temperature controls. The original usage note recommends refreshing the page before selecting **Run Simulation**. Both scripts use port 5000 by default; stop one before starting the other.

**Local development only:** the supplied `Part_a.py` starts Flask in debug mode on `0.0.0.0`, making it reachable on available network interfaces; `Part_b.py` also enables debug mode but binds to `127.0.0.1`. Before running Part A, change its `app.run(...)` call to bind to `127.0.0.1` with `debug=False`. Neither development server is intended for public deployment.

The Python files passed a syntax check, but the web applications and simulations were not executed during repository preparation because Flask was unavailable in the environment. Package versions are not pinned.

## Limitations and future checks

- The two-dimensional axisymmetric model cannot capture non-axisymmetric liquid or gas behavior.
- Fixed-pressure gas concentration, finite gas volume, interfacial equilibrium, and saturation logic are modeling assumptions that require careful physical assessment for a sealed rigid vessel.
- Flux clipping and a saturation cutoff can affect mass transfer and late-time dynamics; check their effects on component-wise mass conservation.
- Establish grid/time-step convergence and compare against analytical solutions and independent experiments before treating predictions as validated.
- The thermal and moving-boundary extension is exploratory and may be incomplete.

**Authors:** Amir Hajibeygi and Mobin Vandalvand, Chemical Engineering Department, Sharif University of Technology.
