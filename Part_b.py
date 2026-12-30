import numpy as np
import matplotlib.pyplot as plt
import time
import sys
from flask import Flask, jsonify, render_template_string, request
import os
import json
from matplotlib import cm
from scipy.ndimage import gaussian_filter

print("Enhanced Spherical Sponge Evaporation Simulation with Heat Transfer")
print("Chemical & Petroleum Engineering Department - Simulation & Control")
print("Version 2.1 with Corrected Temperature Distribution")
print("=" * 80)

# Custom numpy-like functions
def custom_diff(arr):
    return np.diff(arr)

def custom_any(arr):
    return np.any(arr)

def custom_argmin(arr):
    return np.argmin(arr)

def custom_min(arr):
    return np.min(arr)

def custom_max(arr):
    return np.max(arr)

def custom_sum(arr):
    return np.sum(arr)

def custom_mean(arr):
    return np.mean(arr)

def custom_linspace(start, stop, num):
    return np.linspace(start, stop, num)

def custom_meshgrid(x, y, indexing='ij'):
    return np.meshgrid(x, y, indexing=indexing)

def custom_where(condition_arr):
    return np.where(condition_arr)[0]

def custom_exp(arr):
    return np.exp(arr)

def custom_sin(arr):
    return np.sin(arr)

def custom_cos(arr):
    return np.cos(arr)

class PhysicalConstants:
    R_cylinder = 15.0  # cm
    H_cylinder = 40.0  # cm
    R_sponge_ratio = 0.4
    R_sponge = R_sponge_ratio * R_cylinder  # cm
    theta_max = 0.985 * np.pi  # Maximum evaporation angle
    
    SAT_TOL = 1e-6  # Saturation tolerance
    
    # Initial conditions
    T_celsius = 15.0  # Initial temperature (°C)
    T = T_celsius + 273.15  # Initial temperature (K)
    P = 1.01325  # Pressure (bar)
    x_eth_initial = 0.85  # Initial ethanol mole fraction
    epsilon = 0.3  # Porosity
    
    # Diffusion coefficients (cm²/s)
    D_liq = 1.25e-5
    D_eff = epsilon * D_liq
    R_gas = 83.1447  # Gas constant (cm³·bar/(mol·K))
    
    # Enhanced: Thermal properties (SI units for thermal calculations)
    Cp_water = 4184.0  # J/kg·K
    Cp_ethanol = 2440.0  # J/kg·K
    Cp_nitrogen = 1040.0  # J/kg·K
    k_water = 0.606  # W/m·K
    k_ethanol = 0.171  # W/m·K
    k_sponge_solid = 0.05  # W/m·K
    dH_vap_water = 40650.0  # J/mol at 25°C
    dH_vap_ethanol = 38560.0  # J/mol at 25°C
    h_conv = 10.0  # W/m²·K (convective heat transfer coefficient)
    
    # Enhanced: Moving boundary parameters
    critical_saturation = 0.05  # Below this, region considered dry
    initial_wet_radius = R_sponge
    
    # Component properties
    properties = {
        'Water': {
            'a': -7.76451, 'b': 1.45838, 'c': -2.77580, 'd': -1.23303,
            'Tc': 647.35, 'Pc': 221.26, 'Theta': 12.22, 'MW': 18.015,
            'rho_liq': 0.9991  # g/cm³
        },
        'Ethanol': {
            'a': -8.51838, 'b': 0.34163, 'c': -5.73683, 'd': 8.32581,
            'Tc': 513.9, 'Pc': 61.4, 'Theta': 51.77, 'MW': 46.069,
            'rho_liq': 0.7936  # g/cm³
        },
        'Nitrogen': {
            'Tc': 126.2, 'Pc': 33.9, 'Theta': 9.08, 'MW': 28.013
        }
    }
    
    @staticmethod
    def calculate_initial_liquid_concentration(x_eth):
        """Calculate total molar concentration of liquid mixture (mol/cm³)"""
        x_w = 1.0 - x_eth  # Water mole fraction
        x_e = x_eth  # Ethanol mole fraction (define x_e for clarity)
        
        # Molar volumes (cm³/mol)
        # Note: rho_liq is in g/cm³, MW is in g/mol
        V_w = PhysicalConstants.properties['Water']['MW'] / PhysicalConstants.properties['Water']['rho_liq']
        V_e = PhysicalConstants.properties['Ethanol']['MW'] / PhysicalConstants.properties['Ethanol']['rho_liq']
        
        # Ideal mixing (volume additive)
        V_mix = x_w * V_w + x_e * V_e  # cm³/mol
        
        return 1.0 / V_mix  # mol/cm³
    
    @staticmethod
    def get_mixture_Cp(x_water, x_ethanol, T_K):
        # Returns specific heat capacity in J/kg·K
        Cp_w = PhysicalConstants.Cp_water
        Cp_e = PhysicalConstants.Cp_ethanol
        return x_water * Cp_w + x_ethanol * Cp_e
    
    @staticmethod
    def get_mixture_dH_vap(x_water, x_ethanol):
        # Returns heat of vaporization in J/mol
        return (x_water * PhysicalConstants.dH_vap_water + 
                x_ethanol * PhysicalConstants.dH_vap_ethanol)
    
    @staticmethod
    def get_mixture_thermal_conductivity(x_water, x_ethanol):
        # Returns thermal conductivity in W/m·K
        return (x_water * PhysicalConstants.k_water + 
                x_ethanol * PhysicalConstants.k_ethanol)
    
    @staticmethod
    def get_mixture_density(x_water, x_ethanol, T_K):
        # Returns density in kg/m³
        # Convert g/cm³ to kg/m³ and apply temperature correction
        rho_w = PhysicalConstants.properties['Water']['rho_liq'] * 1000 * (1 - 0.0002 * (T_K - 293.15))
        rho_e = PhysicalConstants.properties['Ethanol']['rho_liq'] * 1000 * (1 - 0.0011 * (T_K - 293.15))
        
        # Ideal mixing (volume additive)
        return 1.0 / (x_water / rho_w + x_ethanol / rho_e)

constants = PhysicalConstants()

# Volumes
V_sponge = (4/3) * np.pi * constants.R_sponge**3  # cm³
V_gas = np.pi * constants.R_cylinder**2 * constants.H_cylinder - V_sponge  # cm³
C_tot_gas = constants.P / (constants.R_gas * constants.T)  # mol/cm³

class ThermodynamicModel:
    @staticmethod
    def p_sat_wagner(T_K, comp_name):
        comp = constants.properties[comp_name]
        Tc = comp['Tc']
        Pc = comp['Pc']
        a, b, c, d = comp['a'], comp['b'], comp['c'], comp['d']
        
        # Handle temperature extremes
        T_K = np.clip(T_K, Tc * 0.3, Tc * 0.99)
        
        tau = 1 - T_K / Tc
        tau = np.clip(tau, 1e-10, 0.99)
        
        numerator = a*tau + b*tau**1.5 + c*tau**3 + d*tau**6
        denominator = 1 - tau
        
        return Pc * custom_exp(numerator/denominator)
    
    @staticmethod
    def activity_coefficients(x_water, T_K=None):
        # NRTL model for water-ethanol system
        x_ethanol = 1.0 - x_water
        
        if T_K is None:
            T_K = constants.T
        
        # Binary interaction parameters for water(1)-ethanol(2)
        tau12 = 1.679
        tau21 = 0.922
        alpha12 = 0.303
        
        G12 = np.exp(-alpha12 * tau12)
        G21 = np.exp(-alpha12 * tau21)
        
        # Activity coefficients
        ln_gamma1 = x_ethanol**2 * (tau21 * (G21/(x_water + x_ethanol*G21))**2 + 
                                   tau12 * G12/((x_ethanol + x_water*G12)**2))
        ln_gamma2 = x_water**2 * (tau12 * (G12/(x_ethanol + x_water*G12))**2 + 
                                 tau21 * G21/((x_water + x_ethanol*G21)**2))
        
        return custom_exp(ln_gamma1), custom_exp(ln_gamma2)
    
    @staticmethod
    def equilibrium_gas_composition(x_w, x_e, T_K=None):
        if T_K is None:
            T_K = constants.T
        
        gamma_w, gamma_e = ThermodynamicModel.activity_coefficients(x_w, T_K)
        P_sat_w = ThermodynamicModel.p_sat_wagner(T_K, 'Water')
        P_sat_e = ThermodynamicModel.p_sat_wagner(T_K, 'Ethanol')
        
        # Assume ideal gas phase
        y_w_eq = gamma_w * x_w * P_sat_w / constants.P
        y_e_eq = gamma_e * x_e * P_sat_e / constants.P
        
        total = y_w_eq + y_e_eq
        if total > 1.0:
            y_w_eq /= total
            y_e_eq /= total
        
        return y_w_eq, y_e_eq
    
    @staticmethod
    def binary_gas_diffusivity(comp1, comp2, T_K=None, P_bar=None):
        if T_K is None:
            T_K = constants.T
        if P_bar is None:
            P_bar = constants.P
        
        Theta1 = constants.properties[comp1]['Theta']
        Theta2 = constants.properties[comp2]['Theta']
        MW1 = constants.properties[comp1]['MW']
        MW2 = constants.properties[comp2]['MW']
        
        MW_ij = 2 * (1/MW1 + 1/MW2)**(-1)
        numerator = 0.00143 * T_K**1.75
        denominator = P_bar * (Theta1**(1/3) + Theta2**(1/3))**2 * np.sqrt(MW_ij)
        
        return numerator / denominator  # cm²/s

thermo = ThermodynamicModel()

# Binary diffusion coefficients
D_we = thermo.binary_gas_diffusivity('Water', 'Ethanol')
D_wn = thermo.binary_gas_diffusivity('Water', 'Nitrogen')
D_en = thermo.binary_gas_diffusivity('Ethanol', 'Nitrogen')

class SphericalGrid:
    def __init__(self, N_r=20, N_theta=20):
        self.N_r = N_r
        self.N_theta = N_theta
        
        # Non-uniform radial grid (finer near surface)
        linspace_result = custom_linspace(0, 1, N_r)
        self.r = constants.R_sponge * (linspace_result**1.5)
        self.dr = custom_diff(self.r)
        self.r_mid = 0.5 * (self.r[:-1] + self.r[1:])
        
        # Angular grid (uniform)
        self.theta = custom_linspace(0, np.pi, N_theta)
        self.dtheta = custom_diff(self.theta)
        self.theta_mid = 0.5 * (self.theta[:-1] + self.theta[1:])
        
        # Grid matrices
        self.R_grid, self.Theta_grid = custom_meshgrid(self.r, self.theta, indexing='ij')
        
        # Trigonometric functions
        self.sin_theta = custom_sin(self.theta)
        self.cos_theta = custom_cos(self.theta)
        self.sin_theta_mid = custom_sin(self.theta_mid)
        self.cos_theta_mid = custom_cos(self.theta_mid)
        
        # Cell volumes
        self.cell_volumes = self._calculate_cell_volumes()
        self.dA_surface = self._calculate_surface_areas()
        
        # Interface positions
        self.r_interface = np.zeros(N_r + 1)
        self.r_interface[0] = 0
        self.r_interface[1:-1] = self.r_mid
        self.r_interface[-1] = self.r[-1]
        
        self.theta_interface = np.zeros(N_theta + 1)
        self.theta_interface[0] = 0
        for i in range(1, N_theta):
            self.theta_interface[i] = self.theta_mid[i-1]
        self.theta_interface[-1] = np.pi
        
        self.dr_cell = custom_diff(self.r_interface)
        self.dtheta_cell = custom_diff(self.theta_interface)
        
        # Cell centers for thermal calculations
        self.r_center = (self.r_interface[:-1] + self.r_interface[1:]) / 2
        self.theta_center = (self.theta_interface[:-1] + self.theta_interface[1:]) / 2
    
    def _calculate_cell_volumes(self):
        volumes = np.zeros((self.N_r, self.N_theta))
        
        for i in range(self.N_r):
            for j in range(self.N_theta):
                # Radial boundaries
                if i == 0:
                    r_in = 0
                    r_out = self.r_mid[0] if self.N_r > 1 else self.r[0]
                elif i == self.N_r - 1:
                    r_in = self.r_mid[-1]
                    r_out = self.r[-1]
                else:
                    r_in = self.r_mid[i-1]
                    r_out = self.r_mid[i]
                
                # Angular boundaries
                if j == 0:
                    theta_in = 0
                    theta_out = self.theta_mid[0] if self.N_theta > 1 else self.theta[0]
                elif j == self.N_theta - 1:
                    theta_in = self.theta_mid[-1]
                    theta_out = np.pi
                else:
                    theta_in = self.theta_mid[j-1]
                    theta_out = self.theta_mid[j]
                
                # Volume element in spherical coordinates
                volumes[i, j] = (2/3) * np.pi * (r_out**3 - r_in**3) * (np.cos(theta_in) - np.cos(theta_out))
        
        return volumes
    
    def _calculate_surface_areas(self):
        dA_surface = np.zeros(self.N_theta)
        
        for j in range(self.N_theta):
            if j == 0:
                theta_in = 0
                theta_out = self.theta_mid[0] if self.N_theta > 1 else self.theta[0]
            elif j == self.N_theta - 1:
                theta_in = self.theta_mid[-1]
                theta_out = np.pi
            else:
                theta_in = self.theta_mid[j-1]
                theta_out = self.theta_mid[j]
            
            dA_surface[j] = 2 * np.pi * constants.R_sponge**2 * (np.cos(theta_in) - np.cos(theta_out))
        
        return dA_surface
    
    def get_surface_indices(self):
        indices = []
        for i in range(len(self.theta)):
            if self.theta[i] <= constants.theta_max:
                indices.append(i)
        return np.array(indices)
    
    def get_cell_centers(self):
        return self.r_center, self.theta_center

grid = SphericalGrid(N_r=20, N_theta=20)

def initialize_concentrations():
    C_tot_liq = constants.calculate_initial_liquid_concentration(constants.x_eth_initial)
    x_w0 = 1.0 - constants.x_eth_initial
    x_e0 = constants.x_eth_initial
    
    C_w_initial = C_tot_liq * x_w0
    C_e_initial = C_tot_liq * x_e0
    
    C_w = np.full((grid.N_r, grid.N_theta), C_w_initial)
    C_e = np.full((grid.N_r, grid.N_theta), C_e_initial)
    
    C_w_gas = 0.0
    C_e_gas = 0.0
    
    return C_w, C_e, C_w_gas, C_e_gas

C_w, C_e, C_w_gas, C_e_gas = initialize_concentrations()

y_w_eq_initial, y_e_eq_initial = thermo.equilibrium_gas_composition(
    1.0 - constants.x_eth_initial, 
    constants.x_eth_initial
)

max_moles_w_gas = y_w_eq_initial * C_tot_gas * V_gas
max_moles_e_gas = y_e_eq_initial * C_tot_gas * V_gas

initial_moles_w = np.sum(C_w * grid.cell_volumes)
initial_moles_e = np.sum(C_e * grid.cell_volumes)
initial_total_moles = initial_moles_w + initial_moles_e

class DiffusionSolverOptimized:
    def __init__(self, grid, D_eff):
        self.grid = grid
        self.D_eff = D_eff
        self._precompute_geometry()
        
    def _precompute_geometry(self):
        N_r, N_theta = self.grid.N_r, self.grid.N_theta
        
        self.r = self.grid.r
        self.theta = self.grid.theta
        self.r_interface = self.grid.r_interface
        self.theta_interface = self.grid.theta_interface
        self.dr_cell = self.grid.dr_cell
        self.dtheta_cell = self.grid.dtheta_cell
        
        self.sin_theta = custom_sin(self.theta)
        self.sin_theta_interface = custom_sin(self.theta_interface)
        
        self.sin_theta[0] = 1e-10
        self.sin_theta[-1] = 1e-10
        self.sin_theta_interface[0] = 1e-10
        self.sin_theta_interface[-1] = 1e-10
        
        self.A_r = np.zeros((N_r+1, N_theta))
        self.A_theta = np.zeros((N_r, N_theta+1))
        
        r_face_sq = self.r_interface**2
        cos_theta_south = custom_cos(self.theta_interface[:-1])
        cos_theta_north = custom_cos(self.theta_interface[1:])
        
        for i in range(N_r+1):
            for j in range(N_theta):
                self.A_r[i, j] = 2 * np.pi * r_face_sq[i] * (cos_theta_south[j] - cos_theta_north[j])
        
        for i in range(N_r):
            for j in range(N_theta+1):
                self.A_theta[i, j] = 2 * np.pi * self.r[i] * self.sin_theta_interface[j] * self.dr_cell[i]
        
        self.V_cell = self.grid.cell_volumes
        self.V_cell_inv = 1.0 / self.V_cell
        
        self.dr_inv = 1.0 / custom_diff(self.r)
        self.dtheta_inv = 1.0 / custom_diff(self.theta)
    
    def solve_step_optimized(self, C_old, dt, J_evap=None):
        N_r, N_theta = self.grid.N_r, self.grid.N_theta
        C_new = C_old.copy()
        
        theta_cn = 0.5
        alpha = self.D_eff * dt * theta_cn
        omega = 1.5
        max_iter = 300
        tol = 1e-6
        
        rhs = self._compute_rhs(C_old, dt)
        
        for iteration in range(max_iter):
            max_change = 0.0
            
            for i in range(1, N_r-1):
                for j in range(1, N_theta-1):
                    coeff_east = alpha * self.A_r[i+1, j] * self.dr_inv[i] * self.V_cell_inv[i, j]
                    coeff_west = alpha * self.A_r[i, j] * self.dr_inv[i-1] * self.V_cell_inv[i, j]
                    coeff_north = alpha * self.A_theta[i, j+1] * self.dtheta_inv[j] * self.V_cell_inv[i, j]
                    coeff_south = alpha * self.A_theta[i, j] * self.dtheta_inv[j-1] * self.V_cell_inv[i, j]
                    
                    coeff_center = 1.0 + coeff_east + coeff_west + coeff_north + coeff_south
                    
                    gs_update = (rhs[i, j] + 
                                coeff_east * C_new[i+1, j] +
                                coeff_west * C_new[i-1, j] +
                                coeff_north * C_new[i, j+1] +
                                coeff_south * C_new[i, j-1]) / coeff_center
                    
                    change = omega * (gs_update - C_new[i, j])
                    C_new[i, j] += change
                    
                    if abs(change) > max_change:
                        max_change = abs(change)
            
            self._apply_boundary_conditions(C_new, C_old, dt, J_evap)
            
            if max_change < tol:
                break
        
        return C_new
    
    def _compute_rhs(self, C_old, dt):
        N_r, N_theta = self.grid.N_r, self.grid.N_theta
        rhs = np.zeros_like(C_old)
        theta_cn = 0.5
        
        for i in range(1, N_r-1):
            for j in range(1, N_theta-1):
                flux_r_east = self.D_eff * self.A_r[i+1, j] * (C_old[i+1, j] - C_old[i, j]) * self.dr_inv[i]
                flux_r_west = self.D_eff * self.A_r[i, j] * (C_old[i, j] - C_old[i-1, j]) * self.dr_inv[i-1]
                flux_theta_north = self.D_eff * self.A_theta[i, j+1] * (C_old[i, j+1] - C_old[i, j]) * self.dtheta_inv[j]
                flux_theta_south = self.D_eff * self.A_theta[i, j] * (C_old[i, j] - C_old[i, j-1]) * self.dtheta_inv[j-1]
                
                flux_div = (flux_r_east - flux_r_west + flux_theta_north - flux_theta_south) * self.V_cell_inv[i, j]
                rhs[i, j] = C_old[i, j] + (1 - theta_cn) * dt * flux_div
        
        # Boundary conditions
        for i in range(N_r):
            rhs[i, 0] = C_old[i, 0]
            rhs[i, -1] = C_old[i, -1]
        
        for j in range(N_theta):
            rhs[0, j] = C_old[0, j]
            rhs[-1, j] = C_old[-1, j]
        
        return rhs
    
    def _apply_boundary_conditions(self, C_new, C_old, dt, J_evap):
        N_r, N_theta = self.grid.N_r, self.grid.N_theta
        
        # Center symmetry
        for j in range(1, N_theta-1):
            C_new[0, j] = C_new[1, j]
        
        # Surface boundary condition
        surface_row = N_r - 1
        dr = self.r[surface_row] - self.r[surface_row-1]
        
        if J_evap is not None:
            for j in range(1, N_theta-1):
                if self.grid.theta[j] <= constants.theta_max and J_evap[j] > 0 and C_old[surface_row, j] > 0:
                    max_J_evap_available = max(C_old[surface_row, j] * dr / dt, 0.0)
                    max_J_evap_gradient = max(C_old[surface_row-1, j] * self.D_eff / dr, 0.0)
                    J_evap_limited = min(J_evap[j], max_J_evap_available, max_J_evap_gradient)
                    C_surface_calc = C_new[surface_row-1, j] - J_evap_limited * dr / self.D_eff
                    max_allowed = min(C_old[surface_row, j], C_new[surface_row-1, j])
                    C_surface_calc = min(C_surface_calc, max_allowed)
                    C_new[surface_row, j] = max(0.0, C_surface_calc)
                else:
                    C_new[surface_row, j] = C_new[surface_row-1, j]
        
        # Pole symmetry
        for i in range(N_r):
            C_new[i, 0] = C_new[i, 1]
            C_new[i, -1] = C_new[i, -2]
        
        return C_new

diffusion_solver = DiffusionSolverOptimized(grid, constants.D_eff)

class EvaporationModelOptimized:
    @staticmethod
    def calculate_effective_gas_diffusivity(y_w, y_e, T_K=None, P_bar=None):
        if T_K is None:
            T_K = constants.T
        if P_bar is None:
            P_bar = constants.P
        
        # Temperature-dependent binary diffusivities
        D_we_temp = thermo.binary_gas_diffusivity('Water', 'Ethanol', T_K, P_bar)
        D_wn_temp = thermo.binary_gas_diffusivity('Water', 'Nitrogen', T_K, P_bar)
        D_en_temp = thermo.binary_gas_diffusivity('Ethanol', 'Nitrogen', T_K, P_bar)
        
        y_n = max(1.0 - y_w - y_e, 1e-12)
        
        # Wilke-Chang method for mixture diffusivity
        D_wm = 1.0 / (y_e/D_we_temp + y_n/D_wn_temp)
        D_em = 1.0 / (y_w/D_we_temp + y_n/D_en_temp)
        
        return D_wm, D_em
    
    @staticmethod
    def calculate_evaporation_flux_optimized(C_w_surf, C_e_surf, y_w_gas, y_e_gas, T_surface=None):
        N_theta = len(C_w_surf)
        J_w = np.zeros(N_theta)
        J_e = np.zeros(N_theta)
        
        if T_surface is None:
            T_surface = constants.T
        
        # Temperature-dependent properties
        D_wm, D_em = EvaporationModelOptimized.calculate_effective_gas_diffusivity(
            y_w_gas, y_e_gas, T_surface
        )
        
        # Mass transfer coefficients (temperature dependent)
        k_mass_w = 2 * D_wm / constants.R_sponge * (T_surface / constants.T)**0.75
        k_mass_e = 2 * D_em / constants.R_sponge * (T_surface / constants.T)**0.75
        
        evap_region_mask = grid.theta <= constants.theta_max
        
        C_total = C_w_surf + C_e_surf
        valid_liquid_mask = C_total > 1e-10
        active_mask = evap_region_mask & valid_liquid_mask
        
        if np.any(active_mask):
            for j in range(N_theta):
                if active_mask[j]:
                    x_w = C_w_surf[j] / C_total[j]
                    x_e = C_e_surf[j] / C_total[j]
                    
                    # Temperature-dependent VLE
                    y_w_eq, y_e_eq = thermo.equilibrium_gas_composition(x_w, x_e, T_surface)
                    
                    delta_w = y_w_eq - y_w_gas
                    delta_e = y_e_eq - y_e_gas
                    
                    if abs(delta_w) < constants.SAT_TOL:
                        J_w[j] = 0.0
                    else:
                        J_w[j] = k_mass_w * C_tot_gas * delta_w
                    
                    if abs(delta_e) < constants.SAT_TOL:
                        J_e[j] = 0.0
                    else:
                        J_e[j] = k_mass_e * C_tot_gas * delta_e
        
        J_w = np.maximum(J_w, 0.0)
        J_e = np.maximum(J_e, 0.0)
        
        return J_w, J_e, k_mass_w, k_mass_e
    
    @staticmethod
    def update_gas_phase_optimized(C_w_gas, C_e_gas, J_w, J_e, dt):
        total_evap_w = np.sum(J_w * grid.dA_surface) * dt
        total_evap_e = np.sum(J_e * grid.dA_surface) * dt
        
        C_w_gas_new = C_w_gas + total_evap_w / V_gas
        C_e_gas_new = C_e_gas + total_evap_e / V_gas
        
        evap_rate_w = total_evap_w / dt if dt > 0 else 0.0
        evap_rate_e = total_evap_e / dt if dt > 0 else 0.0
        
        return C_w_gas_new, C_e_gas_new, evap_rate_w, evap_rate_e
    
    @staticmethod
    def calculate_evaporation_heat(J_w, J_e):
        """Calculate total heat removed by evaporation (W)"""
        total_heat = np.sum(J_w * constants.dH_vap_water + J_e * constants.dH_vap_ethanol) / 1000.0
        return total_heat

evap_model = EvaporationModelOptimized()

class AdaptiveTimeStepperOptimized:
    def __init__(self, dt_initial=10.0, dt_min=1.0, dt_max=120.0, tolerance=1e-4):
        self.dt = dt_initial
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.tolerance = tolerance
        self.safety_factor = 0.8
        self.C_ref = C_w[0,0] + C_e[0,0]
        self.consecutive_success = 0
    
    def adjust_time_step(self, error_estimate):
        if error_estimate < self.tolerance * 0.5:
            self.consecutive_success += 1
            
            if self.consecutive_success > 3:
                dt_new = min(self.dt * 1.5, self.dt_max)
            else:
                dt_new = min(self.dt * 1.2, self.dt_max)
        else:
            self.consecutive_success = 0
            dt_new = max(self.dt * 0.6, self.dt_min)
        
        # Stability constraints
        dt_diffusive = 0.2 * (custom_min(grid.dr)**2) / constants.D_eff
        dt_new = min(dt_new, dt_diffusive)
        
        if abs(dt_new - self.dt) / self.dt > 0.05:
            self.dt = dt_new
            return True
        
        return False
    
    def get_error_estimate(self, C_old, C_new):
        change = np.abs(C_new - C_old) / (np.abs(C_old) + 1e-10)
        return np.max(change)

class ThermalModel:
    def __init__(self, grid):
        self.grid = grid
        self.T_liquid = np.full((grid.N_r, grid.N_theta), constants.T)
        self.T_gas = constants.T
        self.T_surface_history = []
        self.T_liquid_history = []
        self.heat_flux_history = []
        
        # Thermal smoothing parameters
        self.smoothing_enabled = True
        self.smoothing_sigma = 0.8
        self.max_temp_gradient = 50.0  # K/cm
        
        # Initialize thermal properties
        self._initialize_thermal_properties()
    
    def _initialize_thermal_properties(self):
        """Initialize thermal properties with proper units"""
        # Conversion factors
        self.cm_to_m = 0.01
        
        # Initial composition
        x_w = 1.0 - constants.x_eth_initial
        x_e = constants.x_eth_initial
        
        # Liquid properties (SI units)
        rho_w = constants.properties['Water']['rho_liq'] * 1000  # Convert g/cm³ to kg/m³
        rho_e = constants.properties['Ethanol']['rho_liq'] * 1000  # Convert g/cm³ to kg/m³
        self.rho_liq_initial = x_w * rho_w + x_e * rho_e
        
        # Solid properties (sponge matrix)
        self.rho_solid = 500.0  # kg/m³
        self.Cp_solid = 1000.0  # J/kg·K
        
        # Effective properties (porous medium)
        eps = constants.epsilon
        self.rho_eff = eps * self.rho_liq_initial + (1 - eps) * self.rho_solid
        
        # Heat capacities
        Cp_w = constants.Cp_water  # J/kg·K
        Cp_e = constants.Cp_ethanol  # J/kg·K
        Cp_mix = x_w * Cp_w + x_e * Cp_e
        self.Cp_eff = eps * Cp_mix + (1 - eps) * self.Cp_solid
        
        # Thermal conductivities
        k_w = constants.k_water  # W/m·K
        k_e = constants.k_ethanol  # W/m·K
        k_mix = x_w * k_w + x_e * k_e
        self.k_eff = eps * k_mix + (1 - eps) * constants.k_sponge_solid
        
        # Thermal diffusivity
        self.alpha = self.k_eff / (self.rho_eff * self.Cp_eff + 1e-10)
        
        print(f"Thermal properties initialized:")
        print(f"  k_eff = {self.k_eff:.4f} W/m·K")
        print(f"  Cp_eff = {self.Cp_eff:.0f} J/kg·K")
        print(f"  ρ_eff = {self.rho_eff:.1f} kg/m³")
        print(f"  α = {self.alpha:.2e} m²/s")
    
    def _update_local_properties(self, C_water, C_ethanol, T_K):
        """Update local thermal properties based on composition and temperature"""
        N_r, N_theta = self.grid.N_r, self.grid.N_theta
        
        # Initialize property arrays
        self.k_local = np.full((N_r, N_theta), self.k_eff)
        self.Cp_local = np.full((N_r, N_theta), self.Cp_eff)
        self.rho_local = np.full((N_r, N_theta), self.rho_eff)
        
        total_conc = C_water + C_ethanol
        mask = total_conc > 1e-10
        
        if np.any(mask):
            x_w = np.zeros_like(total_conc)
            x_e = np.zeros_like(total_conc)
            x_w[mask] = C_water[mask] / total_conc[mask]
            x_e[mask] = C_ethanol[mask] / total_conc[mask]
            
            # Temperature-dependent properties
            T_ref = 293.15  # K
            
            # Thermal conductivity
            k_w = constants.k_water * (1 + 0.002 * (T_K - T_ref))
            k_e = constants.k_ethanol * (1 + 0.003 * (T_K - T_ref))
            k_mix = x_w * k_w + x_e * k_e
            
            # Heat capacity
            Cp_w = constants.Cp_water * (1 + 0.0005 * (T_K - T_ref))
            Cp_e = constants.Cp_ethanol * (1 + 0.001 * (T_K - T_ref))
            Cp_mix = x_w * Cp_w + x_e * Cp_e
            
            # Density (convert from g/cm³ to kg/m³)
            rho_w = constants.properties['Water']['rho_liq'] * 1000 * (1 - 0.0002 * (T_K - T_ref))
            rho_e = constants.properties['Ethanol']['rho_liq'] * 1000 * (1 - 0.0011 * (T_K - T_ref))
            rho_mix = 1.0 / (x_w / rho_w + x_e / rho_e)
            
            # Effective properties (porous medium)
            eps = constants.epsilon
            self.k_local = eps * k_mix + (1 - eps) * constants.k_sponge_solid
            self.Cp_local = eps * Cp_mix + (1 - eps) * self.Cp_solid
            self.rho_local = eps * rho_mix + (1 - eps) * self.rho_solid
        
        # Update thermal diffusivity
        self.alpha_local = self.k_local / (self.rho_local * self.Cp_local + 1e-10)
    
    def _smooth_temperature_field(self, T_field, iterations=1):
        """Apply Gaussian smoothing to temperature field"""
        if not self.smoothing_enabled:
            return T_field
        
        smoothed = T_field.copy()
        for _ in range(iterations):
            smoothed = gaussian_filter(smoothed, sigma=self.smoothing_sigma)
        
        return smoothed
    
    def _check_temperature_gradients(self, T_field):
        """Check for unrealistic temperature gradients"""
        max_grad = 0.0
        N_r, N_theta = self.grid.N_r, self.grid.N_theta
        
        for i in range(N_r-1):
            for j in range(N_theta):
                grad = abs(T_field[i+1, j] - T_field[i, j]) / (self.grid.dr[i] * self.cm_to_m + 1e-10)
                max_grad = max(max_grad, grad)
        
        for i in range(N_r):
            for j in range(N_theta-1):
                r = max(self.grid.r[i] * self.cm_to_m, 1e-6)
                grad = abs(T_field[i, j+1] - T_field[i, j]) / (r * self.grid.dtheta[j] + 1e-10)
                max_grad = max(max_grad, grad)
        
        if max_grad > self.max_temp_gradient:
            print(f"Warning: High temperature gradient detected: {max_grad:.1f} K/m")
            return False
        
        return True
    
    def update_temperature(self, C_water, C_ethanol, J_w, J_e, dt, wet_radius=None):
        """Update temperature with corrected physics"""
        N_r, N_theta = self.grid.N_r, self.grid.N_theta
        T_new = self.T_liquid.copy()
        
        # Update local properties
        self._update_local_properties(C_water, C_ethanol, T_new)
        
        # Convert to meters for thermal calculations
        r_m = self.grid.r * self.cm_to_m
        dr_m = self.grid.dr * self.cm_to_m
        dtheta = self.grid.dtheta
        
        # ===== 1. THERMAL DIFFUSION =====
        for i in range(1, N_r-1):
            for j in range(1, N_theta-1):
                # Skip if outside wet region
                if wet_radius is not None and self.grid.r[i] > wet_radius:
                    continue
                
                r = max(r_m[i], 1e-6)
                theta = self.grid.theta[j]
                sin_theta = max(np.sin(theta), 1e-6)
                
                # Get local thermal diffusivity
                alpha = self.alpha_local[i, j]
                
                # Radial derivatives
                dr_prev = dr_m[i-1]
                dr_next = dr_m[i]
                dr_avg = 0.5 * (dr_prev + dr_next)
                
                # Radial temperature gradient
                dT_dr_prev = (T_new[i, j] - T_new[i-1, j]) / dr_prev
                dT_dr_next = (T_new[i+1, j] - T_new[i, j]) / dr_next
                
                # Angular derivatives
                dtheta_prev = dtheta[j-1]
                dtheta_next = dtheta[j]
                dtheta_avg = 0.5 * (dtheta_prev + dtheta_next)
                
                if j > 0 and j < N_theta-1:
                    dT_dtheta_prev = (T_new[i, j] - T_new[i, j-1]) / dtheta_prev
                    dT_dtheta_next = (T_new[i, j+1] - T_new[i, j]) / dtheta_next
                else:
                    dT_dtheta_prev = 0
                    dT_dtheta_next = 0
                
                # Spherical Laplacian in 2D
                # ∇²T = (1/r²) ∂/∂r(r² ∂T/∂r) + (1/(r² sinθ)) ∂/∂θ(sinθ ∂T/∂θ)
                
                # Radial component
                r_prev = max(r_m[i-1], 1e-6)
                r_next = max(r_m[i+1], 1e-6)
                radial_component = (r_next**2 * dT_dr_next - r_prev**2 * dT_dr_prev) / (r**2 * dr_avg)
                
                # Angular component
                sin_theta_prev = max(np.sin(self.grid.theta[j-1]), 1e-6) if j > 0 else sin_theta
                sin_theta_next = max(np.sin(self.grid.theta[j+1]), 1e-6) if j < N_theta-1 else sin_theta
                
                angular_component = (sin_theta_next * dT_dtheta_next - sin_theta_prev * dT_dtheta_prev) / (r**2 * sin_theta * dtheta_avg)
                
                laplacian = radial_component + angular_component
                
                # Stability condition
                dt_max = 0.25 * min(dr_m)**2 / (3 * alpha + 1e-10)
                dt_thermal = min(dt, dt_max)
                
                # Explicit update
                T_new[i, j] = self.T_liquid[i, j] + alpha * dt_thermal * laplacian
        
        # ===== 2. BOUNDARY CONDITIONS =====
        # Center (r=0) - use L'Hôpital's rule for spherical symmetry
        for j in range(N_theta):
            if N_r > 2:
                # ∇²T = 3 * ∂²T/∂r² at r=0
                dr0 = dr_m[0]
                d2T_dr2 = (T_new[2, j] - 2*T_new[1, j] + T_new[0, j]) / (dr0**2)
                alpha_center = self.alpha_local[0, j]
                T_new[0, j] = self.T_liquid[0, j] + 3 * alpha_center * dt * d2T_dr2
            else:
                T_new[0, j] = T_new[1, j]
        
        # Poles (θ=0, π) - Neumann boundary conditions
        for i in range(N_r):
            # North pole (θ=0)
            if N_theta > 2:
                T_new[i, 0] = (4*T_new[i, 1] - T_new[i, 2]) / 3
            else:
                T_new[i, 0] = T_new[i, 1]
            
            # South pole (θ=π)
            if N_theta > 2:
                T_new[i, -1] = (4*T_new[i, -2] - T_new[i, -3]) / 3
            else:
                T_new[i, -1] = T_new[i, -2]
        
        # ===== 3. SURFACE ENERGY BALANCE =====
        surface_idx = N_r - 1
        total_evap_heat = 0.0  # W
        total_conv_heat = 0.0  # W
        
        for j in range(N_theta):
            if self.grid.theta[j] <= constants.theta_max:
                # Surface area in m²
                dA_m2 = self.grid.dA_surface[j] * (self.cm_to_m**2)
                
                # Evaporation fluxes in mol/m²·s
                j_idx = min(j, len(J_w)-1)
                J_w_m2 = J_w[j_idx] * 10000  # mol/m²·s
                J_e_m2 = J_e[j_idx] * 10000  # mol/m²·s
                
                # Evaporative cooling
                Q_evap = (J_w_m2 * constants.dH_vap_water + 
                         J_e_m2 * constants.dH_vap_ethanol) * dA_m2  # W
                total_evap_heat += Q_evap
                
                # Convective heat transfer
                T_surface = T_new[surface_idx, j]
                Q_conv = constants.h_conv * (self.T_gas - T_surface) * dA_m2  # W
                total_conv_heat += Q_conv
                
                # Net heat flux into surface
                Q_net = Q_conv - Q_evap  # W
                
                # Update surface temperature using 1D conduction approximation
                dr_surface = dr_m[-1] if len(dr_m) > 0 else dr_m[0]
                if dr_surface > 0:
                    # Thermal properties at surface
                    k_surface = self.k_local[surface_idx, j]
                    rho_surface = self.rho_local[surface_idx, j]
                    Cp_surface = self.Cp_local[surface_idx, j]
                    
                    # Temperature change from energy balance
                    volume_per_area = dr_surface  # m
                    delta_T = Q_net * dt / (rho_surface * Cp_surface * volume_per_area * dA_m2 + 1e-10)    
                    # Apply with under-relaxation
                    T_new[surface_idx, j] += delta_T * 0.3
        
        # ===== 4. GAS TEMPERATURE UPDATE =====
        # Gas volume in m³
        V_gas_m3 = V_gas * (self.cm_to_m**3)
        
        # Gas properties (ideal gas)
        R_gas_J = 8.314462618  # J/mol·K
        MW_N2 = constants.properties['Nitrogen']['MW'] / 1000  # kg/mol
        
        # Gas moles (ideal gas law)
        n_gas = constants.P * 100000 * V_gas_m3 / (R_gas_J * self.T_gas)  # mol
        
        if n_gas > 0:
            # Gas mass
            mass_gas = n_gas * MW_N2  # kg
            
            # Gas heat capacity (mostly nitrogen)
            Cp_gas = constants.Cp_nitrogen  # J/kg·K
            
            # Total heat to gas
            total_heat_to_gas = total_conv_heat  # W
            
            # Update gas temperature
            dT_gas = total_heat_to_gas * dt / (mass_gas * Cp_gas + 1e-10)
            self.T_gas += dT_gas
        
        # ===== 5. POST-PROCESSING =====
        # Smooth temperature field if needed
        if self.smoothing_enabled:
            T_new = self._smooth_temperature_field(T_new)
        
        # Check temperature gradients
        self._check_temperature_gradients(T_new)
        
        # Apply physical bounds
        T_min = constants.T - 30.0  # Maximum cooling
        T_max = constants.T + 15.0  # Maximum heating
        T_new = np.clip(T_new, T_min, T_max)
        self.T_gas = np.clip(self.T_gas, constants.T - 25.0, constants.T + 20.0)
        
        # ===== 6. STORE HISTORY =====
        self.T_surface_history.append(np.mean(T_new[surface_idx, :]))
        self.T_liquid_history.append(np.mean(T_new))
        self.heat_flux_history.append({
            'evaporative': total_evap_heat,
            'convective': total_conv_heat,
            'net': total_conv_heat - total_evap_heat
        })
        
        # Update temperature field
        self.T_liquid = T_new
        
        return T_new, self.T_gas

class MovingBoundaryModel:
    def __init__(self, grid):
        self.grid = grid
        self.wet_radius = constants.R_sponge
        self.wet_radius_history = []
        self.saturation_field = np.ones((grid.N_r, grid.N_theta))
        self.drying_front_thickness = 0.2 * constants.R_sponge  # cm
        
    def update_wet_region(self, C_water, C_ethanol):
        N_r = self.grid.N_r
        
        # Calculate average concentration at each radial shell
        radial_concentration = np.zeros(N_r)
        for i in range(N_r):
            total_conc = np.sum(C_water[i, :] + C_ethanol[i, :])
            radial_concentration[i] = total_conc / self.grid.N_theta
        
        # Find initial concentration
        if radial_concentration[0] > 0:
            # Find radius where concentration drops below threshold
            threshold = radial_concentration[0] * constants.critical_saturation
            
            self.wet_radius = constants.R_sponge
            for i in range(N_r):
                if radial_concentration[i] < threshold:
                    # Interpolate for more accurate wet radius
                    if i > 0:
                        r_prev = self.grid.r[i-1]
                        r_curr = self.grid.r[i]
                        c_prev = radial_concentration[i-1]
                        c_curr = radial_concentration[i]
                        
                        if c_prev > threshold and c_curr < threshold:
                            t = (threshold - c_curr) / (c_prev - c_curr)
                            self.wet_radius = r_curr + t * (r_prev - r_curr)
                        else:
                            self.wet_radius = r_curr
                    else:
                        self.wet_radius = self.grid.r[i]
                    break
        
        # Update saturation field with smooth transition
        for i in range(N_r):
            for j in range(self.grid.N_theta):
                r = self.grid.r[i]
                total_conc = C_water[i, j] + C_ethanol[i, j]
                
                if radial_concentration[0] > 0:
                    # Smooth transition near drying front
                    if r < self.wet_radius - self.drying_front_thickness:
                        self.saturation_field[i, j] = 1.0
                    elif r > self.wet_radius + self.drying_front_thickness:
                        self.saturation_field[i, j] = 0.0
                    else:
                        # Linear transition
                        t = (r - (self.wet_radius - self.drying_front_thickness)) / (2 * self.drying_front_thickness)
                        self.saturation_field[i, j] = max(0.0, min(1.0, 1.0 - t))
                else:
                    self.saturation_field[i, j] = 0.0
        
        return self.wet_radius
    
    def get_effective_diffusivity(self, base_D_eff):
        avg_saturation = np.mean(self.saturation_field)
        # Use a power law relationship
        return base_D_eff * (avg_saturation ** 1.5)
    
    def record_history(self, time):
        self.wet_radius_history.append({
            'time': time,
            'wet_radius': self.wet_radius,
            'saturation': np.mean(self.saturation_field)
        })

class ThreeDDataStorageOptimized:
    def __init__(self, grid, save_threshold=0.01):
        self.grid = grid
        self.save_threshold = save_threshold
        self.times = []
        self.ethanol_3d_data = []
        self.water_3d_data = []
        self.temperature_3d_data = []
        self.gas_concentrations = []
        self.evaporation_rates = []
        self.temperature_history = []
        self.wet_radius_history = []
        self.last_gas_state = None
        self.global_C_eth_min = float('inf')
        self.global_C_eth_max = float('-inf')
        self.global_C_wat_min = float('inf')
        self.global_C_wat_max = float('-inf')
        self.debug_info = []
    
    def store_time_step_optimized(self, time, C_ethanol, C_water, C_w_gas, C_e_gas, 
                                  evap_rate_w, evap_rate_e, gas_saturated=False,
                                  T_liquid=None, wet_radius=None, saturation=None):
        current_gas_state = (C_w_gas, C_e_gas)
        
        eth_min = np.min(C_ethanol)
        eth_max = np.max(C_ethanol)
        wat_min = np.min(C_water)
        wat_max = np.max(C_water)
        
        self.global_C_eth_min = min(self.global_C_eth_min, eth_min)
        self.global_C_eth_max = max(self.global_C_eth_max, eth_max)
        self.global_C_wat_min = min(self.global_C_wat_min, wat_min)
        self.global_C_wat_max = max(self.global_C_wat_max, wat_max)
        
        eth_mean = np.mean(C_ethanol)
        wat_mean = np.mean(C_water)
        
        self.debug_info.append({
            'time': time,
            'eth_min': eth_min,
            'eth_max': eth_max,
            'wat_min': wat_min,
            'wat_max': wat_max,
            'eth_mean': eth_mean,
            'wat_mean': wat_mean,
            'gas_saturated': gas_saturated
        })
        
        should_save = False
        
        if len(self.times) == 0:
            should_save = True
        elif time - self.times[-1] >= 600:
            should_save = True
        elif self.last_gas_state is not None:
            gas_change = abs(C_w_gas - self.last_gas_state[0]) + abs(C_e_gas - self.last_gas_state[1])
            if gas_change > self.save_threshold * C_tot_gas:
                should_save = True
        
        if should_save:
            self.times.append(time)
            self.ethanol_3d_data.append(C_ethanol.copy())
            self.water_3d_data.append(C_water.copy())
            
            if T_liquid is not None:
                self.temperature_3d_data.append(T_liquid.copy())
            
            self.gas_concentrations.append({
                'water': C_w_gas,
                'ethanol': C_e_gas
            })
            self.evaporation_rates.append({
                'water': evap_rate_w,
                'ethanol': evap_rate_e,
                'saturated': gas_saturated
            })
            
            # Store enhanced data
            if T_liquid is not None:
                self.temperature_history.append({
                    'time': time,
                    'T_liquid_avg': np.mean(T_liquid),
                    'T_surface_avg': np.mean(T_liquid[-1, :]),
                    'T_min': np.min(T_liquid),
                    'T_max': np.max(T_liquid)
                })
            
            if wet_radius is not None:
                self.wet_radius_history.append({
                    'time': time,
                    'wet_radius': wet_radius,
                    'saturation': saturation if saturation is not None else 1.0
                })
            
            self.last_gas_state = current_gas_state
    
    def save_to_file_optimized(self, filename="spherical_sponge_3d_data_corrected.npz"):
        save_data = {
            'times': np.array(self.times),
            'ethanol_3d_data': np.array(self.ethanol_3d_data),
            'water_3d_data': np.array(self.water_3d_data),
            'temperature_3d_data': np.array(self.temperature_3d_data) if self.temperature_3d_data else np.array([]),
            'gas_water': np.array([d['water'] for d in self.gas_concentrations]),
            'gas_ethanol': np.array([d['ethanol'] for d in self.gas_concentrations]),
            'evap_rate_water': np.array([d['water'] for d in self.evaporation_rates]),
            'evap_rate_ethanol': np.array([d['ethanol'] for d in self.evaporation_rates]),
            'evap_saturated': np.array([d['saturated'] for d in self.evaporation_rates], dtype=bool),
            'grid_r': self.grid.r,
            'grid_theta': self.grid.theta,
            'R_sponge': constants.R_sponge,
            'theta_max': constants.theta_max,
            'global_C_eth_min': self.global_C_eth_min,
            'global_C_eth_max': self.global_C_eth_max,
            'global_C_wat_min': self.global_C_wat_min,
            'global_C_wat_max': self.global_C_wat_max,
            'debug_info': np.array(self.debug_info, dtype=object),
            'cell_volumes': self.grid.cell_volumes,
            'dA_surface': self.grid.dA_surface
        }
        
        # Add enhanced data if available
        if self.temperature_history:
            temp_data = np.array([(d['time'], d['T_liquid_avg'], d['T_surface_avg'], d['T_min'], d['T_max']) 
                                 for d in self.temperature_history])
            save_data['temperature_history'] = temp_data
        
        if self.wet_radius_history:
            wet_radius_data = np.array([(d['time'], d['wet_radius'], d['saturation']) 
                                       for d in self.wet_radius_history])
            save_data['wet_radius_history'] = wet_radius_data
        
        np.savez_compressed(filename, **save_data)
        print(f"Corrected 3D data saved to {filename}")

def run_simulation_corrected(t_final=14400, R_sponge_ratio=None, T_celsius=None):
    # Update constants if provided
    if R_sponge_ratio is not None:
        constants.R_sponge_ratio = R_sponge_ratio
        constants.R_sponge = constants.R_sponge_ratio * constants.R_cylinder
        constants.initial_wet_radius = constants.R_sponge
    
    if T_celsius is not None:
        constants.T_celsius = T_celsius
        constants.T = constants.T_celsius + 273.15
    
    global V_sponge, V_gas, C_tot_gas, D_we, D_wn, D_en
    
    V_sponge = (4/3) * np.pi * constants.R_sponge**3
    V_gas = np.pi * constants.R_cylinder**2 * constants.H_cylinder - V_sponge
    C_tot_gas = constants.P / (constants.R_gas * constants.T)
    
    D_we = thermo.binary_gas_diffusivity('Water', 'Ethanol')
    D_wn = thermo.binary_gas_diffusivity('Water', 'Nitrogen')
    D_en = thermo.binary_gas_diffusivity('Ethanol', 'Nitrogen')
    
    # Create new grid with updated parameters
    current_grid = SphericalGrid(N_r=20, N_theta=20)
    
    # Initialize concentrations with new grid
    C_w, C_e, C_w_gas, C_e_gas = initialize_concentrations()
    
    # Recalculate initial moles
    initial_moles_w = np.sum(C_w * current_grid.cell_volumes)
    initial_moles_e = np.sum(C_e * current_grid.cell_volumes)
    initial_total_moles = initial_moles_w + initial_moles_e
    
    y_w_eq_initial, y_e_eq_initial = thermo.equilibrium_gas_composition(
        1.0 - constants.x_eth_initial, 
        constants.x_eth_initial
    )
    
    max_moles_w_gas = y_w_eq_initial * C_tot_gas * V_gas
    max_moles_e_gas = y_e_eq_initial * C_tot_gas * V_gas
    
    diffusion_solver = DiffusionSolverOptimized(current_grid, constants.D_eff)
    
    # Initialize enhanced models
    thermal_model = ThermalModel(current_grid)
    moving_boundary = MovingBoundaryModel(current_grid)
    
    time_stepper = AdaptiveTimeStepperOptimized(dt_initial=10.0, tolerance=1e-4)
    
    data_storage = ThreeDDataStorageOptimized(current_grid, save_threshold=0.005)
    
    C_w_current = C_w.copy()
    C_e_current = C_e.copy()
    C_w_gas_current = C_w_gas
    C_e_gas_current = C_e_gas
    T_current = thermal_model.T_liquid.copy()
    
    data_storage.store_time_step_optimized(0.0, C_e_current, C_w_current, 
                                          C_w_gas_current, C_e_gas_current, 0.0, 0.0, False,
                                          T_current, constants.R_sponge, 1.0)
    
    t_current = 0.0
    step_count = 0
    last_print_time = 0.0
    
    simulation_start_time = time.time()
    
    N_theta = current_grid.N_theta
    C_w_surface = np.zeros(N_theta)
    C_e_surface = np.zeros(N_theta)
    
    print(f"\nStarting corrected simulation for {t_final/3600:.1f} hours...")
    print(f"Parameters: R_sponge_ratio={constants.R_sponge_ratio:.2f}, T={constants.T_celsius:.1f}°C")
    print(f"Enhanced features: Corrected Heat Transfer, Moving boundary, Temperature smoothing")
    
    eth_mean_initial = np.mean(C_e_current)
    wat_mean_initial = np.mean(C_w_current)
    
    print(f"Initial ethanol concentration: {eth_mean_initial:.6f} mol/cm³")
    print(f"Initial water concentration: {wat_mean_initial:.6f} mol/cm³")
    print(f"Initial temperature: {constants.T_celsius:.1f}°C")
    print(f"Sponge radius: {constants.R_sponge:.2f} cm")
    print("-" * 80)
    
    gas_saturated = False
    saturation_counter = 0
    
    while t_current < t_final - 1e-10:
        step_count += 1
        
        dt = min(time_stepper.dt, t_final - t_current)
        
        C_w_old = C_w_current.copy()
        C_e_old = C_e_current.copy()
        
        try:
            # Get surface concentrations
            for j in range(N_theta):
                C_w_surface[j] = C_w_current[-1, j]
                C_e_surface[j] = C_e_current[-1, j]
            
            # Gas phase mole fractions
            y_w_gas = C_w_gas_current / C_tot_gas
            y_e_gas = C_e_gas_current / C_tot_gas
            
            # Update moving boundary
            wet_radius = moving_boundary.update_wet_region(C_w_current, C_e_current)
            saturation = np.mean(moving_boundary.saturation_field)
            
            # Update effective diffusivity based on saturation
            D_eff_current = moving_boundary.get_effective_diffusivity(constants.D_eff)
            diffusion_solver.D_eff = D_eff_current
            
            # Check if gas is saturated
            if not gas_saturated or saturation_counter < 3:
                total_surface = C_w_surface + C_e_surface
                valid_mask = (current_grid.theta <= constants.theta_max) & (total_surface > 1e-10)
                
                if np.any(valid_mask):
                    T_surface_avg = np.mean(T_current[-1, :])
                    all_saturated = True
                    any_evaporating = False
                    
                    for j in range(N_theta):
                        if valid_mask[j]:
                            x_w = C_w_surface[j] / total_surface[j]
                            x_e = C_e_surface[j] / total_surface[j]
                            y_w_eq, y_e_eq = thermo.equilibrium_gas_composition(x_w, x_e, T_surface_avg)
                            
                            cell_saturated = (abs(y_w_eq - y_w_gas) < constants.SAT_TOL and
                                            abs(y_e_eq - y_e_gas) < constants.SAT_TOL)
                            
                            if not cell_saturated:
                                all_saturated = False
                                if (y_w_eq > y_w_gas and C_w_surface[j] > 1e-10) or \
                                   (y_e_eq > y_e_gas and C_e_surface[j] > 1e-10):
                                    any_evaporating = True
                                    break
                    
                    if all_saturated and np.any(valid_mask):
                        saturation_counter += 1
                        if saturation_counter >= 3:
                            gas_saturated = True
                    else:
                        saturation_counter = 0
                        gas_saturated = False
            
            # Calculate evaporation fluxes with temperature dependence
            T_surface_avg = np.mean(T_current[-1, :])
            if gas_saturated:
                J_w = np.zeros(N_theta)
                J_e = np.zeros(N_theta)
                _, _, k_mass_w, k_mass_e = evap_model.calculate_evaporation_flux_optimized(
                    C_w_surface, C_e_surface, y_w_gas, y_e_gas, T_surface_avg
                )
            else:
                J_w, J_e, k_mass_w, k_mass_e = evap_model.calculate_evaporation_flux_optimized(
                    C_w_surface, C_e_surface, y_w_gas, y_e_gas, T_surface_avg
                )
            
            # Update temperature field (CORRECTED VERSION)
            T_new, T_gas_new = thermal_model.update_temperature(
                C_w_current, C_e_current, J_w, J_e, dt, wet_radius
            )
            
            # Limit evaporation fluxes based on available liquid
            for j in range(N_theta):
                if current_grid.theta[j] <= constants.theta_max:
                    max_J_w = C_w_current[-1, j] * current_grid.dr_cell[-1] / dt
                    max_J_e = C_e_current[-1, j] * current_grid.dr_cell[-1] / dt
                    
                    J_w[j] = min(J_w[j], max_J_w) if max_J_w > 0 else 0
                    J_e[j] = min(J_e[j], max_J_e) if max_J_e > 0 else 0
            
            # Mass balance check before update
            total_w_before = np.sum(C_w_current * current_grid.cell_volumes)
            total_e_before = np.sum(C_e_current * current_grid.cell_volumes)
            
            total_mass_before = (
                total_w_before + total_e_before +
                C_w_gas_current * V_gas +
                C_e_gas_current * V_gas
            )
            
            # Solve diffusion equations
            C_w_new = diffusion_solver.solve_step_optimized(C_w_current, dt, J_w)
            C_e_new = diffusion_solver.solve_step_optimized(C_e_current, dt, J_e)
            
            # Ensure non-negative concentrations
            C_w_new = np.maximum(C_w_new, 0)
            C_e_new = np.maximum(C_e_new, 0)
            
            # Calculate total evaporation
            total_J_w = np.sum(J_w * current_grid.dA_surface) * dt
            total_J_e = np.sum(J_e * current_grid.dA_surface) * dt
            
            # Update gas phase
            C_w_gas_new, C_e_gas_new, evap_rate_w, evap_rate_e = \
                evap_model.update_gas_phase_optimized(
                    C_w_gas_current, C_e_gas_current, J_w, J_e, dt
                )
            
            # Mass balance correction
            delta_w_sponge = np.sum(C_w_new * current_grid.cell_volumes) - total_w_before
            delta_e_sponge = np.sum(C_e_new * current_grid.cell_volumes) - total_e_before
            
            expected_delta_w = -total_J_w - (C_w_gas_new - C_w_gas_current) * V_gas
            expected_delta_e = -total_J_e - (C_e_gas_new - C_e_gas_current) * V_gas
            
            mass_error_w = delta_w_sponge - expected_delta_w
            mass_error_e = delta_e_sponge - expected_delta_e
            
            # Apply corrections if needed
            if abs(mass_error_w) > 1e-10:
                total_w = np.sum(C_w_new * current_grid.cell_volumes)
                if total_w > 0:
                    correction = 1 - mass_error_w / total_w
                    C_w_new *= correction
            
            if abs(mass_error_e) > 1e-10:
                total_e = np.sum(C_e_new * current_grid.cell_volumes)
                if total_e > 0:
                    correction = 1 - mass_error_e / total_e
                    C_e_new *= correction
            
            # Final mass balance check
            total_w_after = np.sum(C_w_new * current_grid.cell_volumes)
            total_e_after = np.sum(C_e_new * current_grid.cell_volumes)
            
            total_mass_after = (
                total_w_after + total_e_after +
                C_w_gas_new * V_gas +
                C_e_gas_new * V_gas
            )
            
            mass_error = abs(total_mass_after - total_mass_before) / (total_mass_before + 1e-10)
            if mass_error > 1e-6:
                print(f"Warning: Mass error {mass_error:.2e} at step {step_count}")
                correction_factor = total_mass_before / (total_mass_after + 1e-10)
                C_w_new *= correction_factor
                C_e_new *= correction_factor
            
            # Error estimation for adaptive time stepping
            error_w = time_stepper.get_error_estimate(C_w_old, C_w_new)
            error_e = time_stepper.get_error_estimate(C_e_old, C_e_new)
            max_error = max(error_w, error_e)
            
            if max_error < time_stepper.tolerance or dt <= time_stepper.dt_min:
                t_current += dt
                C_w_current = C_w_new
                C_e_current = C_e_new
                C_w_gas_current = C_w_gas_new
                C_e_gas_current = C_e_gas_new
                T_current = T_new
                
                time_stepper.adjust_time_step(max_error)
                
                # Record moving boundary history
                moving_boundary.record_history(t_current)
                
                data_storage.store_time_step_optimized(
                    t_current, C_e_current, C_w_current,
                    C_w_gas_current, C_e_gas_current,
                    evap_rate_w, evap_rate_e, gas_saturated,
                    T_current, wet_radius, saturation
                )
            else:
                time_stepper.dt = max(time_stepper.dt * 0.5, time_stepper.dt_min)
        
        except Exception as e:
            print(f"Warning: Error at step {step_count}: {e}")
            time_stepper.dt = max(time_stepper.dt * 0.5, time_stepper.dt_min)
        
        # Progress reporting
        if t_current - last_print_time >= 1800 or step_count % 100 == 0:
            hours = t_current / 3600
            total_w = np.sum(C_w_current * current_grid.cell_volumes)
            total_e = np.sum(C_e_current * current_grid.cell_volumes)
            current_total = total_w + total_e
            fraction_remaining = current_total / initial_total_moles
            
            eth_mean = np.mean(C_e_current)
            
            temp_avg = np.mean(T_current) - 273.15
            temp_surface = np.mean(T_current[-1, :]) - 273.15
            temp_gas = thermal_model.T_gas - 273.15
            
            print(f"Time: {hours:6.1f}h | Liquid: {fraction_remaining*100:5.1f}% | "
                  f"Ethanol: {eth_mean:8.6f} | Temp: {temp_avg:5.1f}°C | "
                  f"Wet: {wet_radius:5.2f}cm | Saturated: {gas_saturated}")
            last_print_time = t_current
    
    simulation_time = time.time() - simulation_start_time
    
    data_storage.save_to_file_optimized()
    
    # Final statistics
    total_w_final = np.sum(C_w_current * current_grid.cell_volumes)
    total_e_final = np.sum(C_e_current * current_grid.cell_volumes)
    fraction_remaining = (total_w_final + total_e_final) / initial_total_moles
    
    eth_mean_final = np.mean(C_e_current)
    wat_mean_final = np.mean(C_w_current)
    
    temp_drop = np.mean(T_current) - constants.T
    temp_surface_drop = np.mean(T_current[-1, :]) - constants.T
    
    print("\n" + "=" * 80)
    print("SIMULATION COMPLETED SUCCESSFULLY")
    print("=" * 80)
    print(f"Total simulation time: {simulation_time:.1f} seconds")
    print(f"Number of time steps: {step_count}")
    print(f"Final simulation time: {t_current/3600:.1f} hours")
    print(f"Final wet radius: {wet_radius:.3f} cm ({(wet_radius/constants.R_sponge*100):.1f}% of original)")
    print(f"Temperature statistics:")
    print(f"  Average liquid temperature drop: {temp_drop:.2f} K")
    print(f"  Surface temperature drop: {temp_surface_drop:.2f} K")
    print(f"  Gas temperature: {thermal_model.T_gas - 273.15:.1f}°C")
    print(f"Concentration statistics:")
    print(f"  Final ethanol concentration: {eth_mean_final:.6f} mol/cm³")
    print(f"  Final water concentration: {wat_mean_final:.6f} mol/cm³")
    print(f"  Liquid remaining: {fraction_remaining*100:.1f}%")
    print("=" * 80)
    
    return {
        'simulation_time': simulation_time,
        'final_time': t_current/3600,
        'total_steps': step_count,
        'data_points': len(data_storage.times),
        'liquid_remaining': fraction_remaining*100,
        'final_wet_radius': wet_radius,
        'temperature_drop': temp_drop,
        'surface_temperature_drop': temp_surface_drop,
        'data_storage': data_storage,
        'final_eth_concentration': float(eth_mean_final),
        'final_wat_concentration': float(wat_mean_final),
        'R_sponge_ratio': float(constants.R_sponge_ratio),
        'T_celsius': float(constants.T_celsius),
        'R_sponge': float(constants.R_sponge)
    }

# ================== WEB INTERFACE ==================
app = Flask(__name__)

class SimulationManager:
    def __init__(self):
        self.data = None
        self.results = None
        self.last_ethanol_avg = None
        self.initial_ethanol_mass = None
        self.initial_water_mass = None
        self.initial_total_mass = None
        self.current_R_sponge_ratio = constants.R_sponge_ratio
        self.current_T_celsius = constants.T_celsius
        self.current_R_sponge = constants.R_sponge
        self.load_data()
    
    def load_data(self):
        try:
            self.data = np.load("spherical_sponge_3d_data_corrected.npz", allow_pickle=True)
            print("Corrected simulation data loaded successfully")
            
            # Extract necessary data
            if 'cell_volumes' in self.data:
                self.cell_volumes = self.data['cell_volumes']
            else:
                # Fallback: create cell volumes from grid data
                if 'grid_r' in self.data and 'grid_theta' in self.data:
                    r = self.data['grid_r']
                    theta = self.data['grid_theta']
                    N_r = len(r)
                    N_theta = len(theta)
                    
                    # Create simple cell volumes approximation
                    self.cell_volumes = np.zeros((N_r, N_theta))
                    for i in range(N_r):
                        for j in range(N_theta):
                            r_i = r[i]
                            r_ip1 = r[i+1] if i < N_r-1 else r[i] + (r[i] - r[i-1]) if i > 0 else r[i]
                            theta_j = theta[j]
                            theta_jp1 = theta[j+1] if j < N_theta-1 else theta[j] + (theta[j] - theta[j-1]) if j > 0 else theta[j]
                            
                            dr = r_ip1 - r_i if i < N_r-1 else r_i - (r[i-1] if i > 0 else 0)
                            dtheta = theta_jp1 - theta_j if j < N_theta-1 else theta_j - (theta[j-1] if j > 0 else 0)
                            
                            self.cell_volumes[i, j] = (2/3) * np.pi * ((r_i + dr/2)**3 - (r_i - dr/2)**3) * \
                                                      (np.cos(theta_j - dtheta/2) - np.cos(theta_j + dtheta/2))
            
            # Generate 3D coordinates for visualization
            self._generate_3d_coordinates()
            
        except FileNotFoundError:
            print("No corrected simulation data found. Run simulation first.")
            self.data = None
            self.cell_volumes = None
    
    def _generate_3d_coordinates(self):
        """Generate 3D coordinates for visualization"""
        if self.data is None:
            return
        
        try:
            # Get grid parameters
            r = self.data['grid_r']
            theta = self.data['grid_theta']
            R = float(self.data['R_sponge'])
            
            # Create meshgrid for spherical coordinates
            r_grid, theta_grid = np.meshgrid(r, theta, indexing='ij')
            
            # For the 2D slice (phi=0)
            self.X_2d = r_grid * np.sin(theta_grid)
            self.Y_2d = np.zeros_like(self.X_2d)
            self.Z_2d = r_grid * np.cos(theta_grid)
            
            # For full 3D visualization, generate spherical surface
            phi_surface = np.linspace(0, 2*np.pi, 36)
            theta_surface, phi_surface_grid = np.meshgrid(theta, phi_surface, indexing='ij')
            
            # Outer sphere surface
            self.X_outer = R * np.sin(theta_surface) * np.cos(phi_surface_grid)
            self.Y_outer = R * np.sin(theta_surface) * np.sin(phi_surface_grid)
            self.Z_outer = R * np.cos(theta_surface)
            
            # Wet sphere surface (initialize as full)
            self.X_wet = R * np.sin(theta_surface) * np.cos(phi_surface_grid)
            self.Y_wet = R * np.sin(theta_surface) * np.sin(phi_surface_grid)
            self.Z_wet = R * np.cos(theta_surface)
            
        except Exception as e:
            print(f"Error generating 3D coordinates: {e}")
            # Create fallback coordinates
            N_r, N_theta = 20, 20
            r = np.linspace(0, self.current_R_sponge, N_r)
            theta = np.linspace(0, np.pi, N_theta)
            r_grid, theta_grid = np.meshgrid(r, theta, indexing='ij')
            self.X_2d = r_grid * np.sin(theta_grid)
            self.Y_2d = np.zeros_like(self.X_2d)
            self.Z_2d = r_grid * np.cos(theta_grid)
            
            # Simple spherical surface
            phi_surface = np.linspace(0, 2*np.pi, 36)
            theta_surface, phi_surface_grid = np.meshgrid(theta, phi_surface, indexing='ij')
            self.X_outer = self.current_R_sponge * np.sin(theta_surface) * np.cos(phi_surface_grid)
            self.Y_outer = self.current_R_sponge * np.sin(theta_surface) * np.sin(phi_surface_grid)
            self.Z_outer = self.current_R_sponge * np.cos(theta_surface)
            self.X_wet = self.current_R_sponge * np.sin(theta_surface) * np.cos(phi_surface_grid)
            self.Y_wet = self.current_R_sponge * np.sin(theta_surface) * np.sin(phi_surface_grid)
            self.Z_wet = self.current_R_sponge * np.cos(theta_surface)
    
    def get_3d_data_for_time(self, time_hours):
        """Get 3D data for specific time"""
        if self.data is None:
            return self._generate_sample_data(time_hours)
        
        try:
            time_seconds = time_hours * 3600
            times = self.data['times']
            
            # Find closest time index
            idx = np.argmin(np.abs(times - time_seconds))
            
            # Get concentration data
            C_eth = self.data['ethanol_3d_data'][idx]
            C_wat = self.data['water_3d_data'][idx]
            
            # Get temperature data if available
            if 'temperature_3d_data' in self.data and len(self.data['temperature_3d_data']) > 0:
                T_liquid = self.data['temperature_3d_data'][idx]
            else:
                T_liquid = np.full(C_eth.shape, constants.T)
            
            # Get gas concentrations
            gas_eth = self.data['gas_ethanol'][:idx+1]
            gas_wat = self.data['gas_water'][:idx+1]
            
            # Calculate statistics
            C_eth_min = np.min(C_eth)
            C_eth_max = np.max(C_eth)
            C_wat_min = np.min(C_wat)
            C_wat_max = np.max(C_wat)
            
            # Calculate totals
            total_ethanol = np.sum(C_eth * self.cell_volumes)
            total_water = np.sum(C_wat * self.cell_volumes)
            
            # Calculate percentages
            if self.initial_ethanol_mass and self.initial_ethanol_mass > 0:
                ethanol_remaining = (total_ethanol / self.initial_ethanol_mass * 100)
                water_remaining = (total_water / self.initial_water_mass * 100)
                evaporated_percent = 100 - ((total_ethanol + total_water) / self.initial_total_mass * 100)
            else:
                # Estimate initial masses
                C_eth_initial = self.data['ethanol_3d_data'][0]
                C_wat_initial = self.data['water_3d_data'][0]
                self.initial_ethanol_mass = np.sum(C_eth_initial * self.cell_volumes)
                self.initial_water_mass = np.sum(C_wat_initial * self.cell_volumes)
                self.initial_total_mass = self.initial_ethanol_mass + self.initial_water_mass
                
                ethanol_remaining = (total_ethanol / self.initial_ethanol_mass * 100) if self.initial_ethanol_mass > 0 else 100
                water_remaining = (total_water / self.initial_water_mass * 100) if self.initial_water_mass > 0 else 100
                evaporated_percent = 100 - ((total_ethanol + total_water) / self.initial_total_mass * 100) if self.initial_total_mass > 0 else 0
            
            # Get wet radius from history
            wet_radius = self.current_R_sponge
            saturation = 1.0
            if 'wet_radius_history' in self.data and len(self.data['wet_radius_history']) > 0:
                if idx < len(self.data['wet_radius_history']):
                    wet_radius_data = self.data['wet_radius_history'][idx]
                    wet_radius = wet_radius_data[1] if len(wet_radius_data) > 1 else self.current_R_sponge
                    saturation = wet_radius_data[2] if len(wet_radius_data) > 2 else 1.0
            
            # Check if gas is saturated
            saturated = False
            if 'evap_saturated' in self.data and idx < len(self.data['evap_saturated']):
                saturated = bool(self.data['evap_saturated'][idx])
            elif 'evap_rate_water' in self.data and idx < len(self.data['evap_rate_water']):
                evap_rate = self.data['evap_rate_water'][idx] + self.data['evap_rate_ethanol'][idx]
                saturated = bool(evap_rate < 1e-10)
            
            # Update wet sphere coordinates
            if wet_radius < self.current_R_sponge:
                phi = np.linspace(0, 2*np.pi, 36)
                theta = np.linspace(0, np.pi, 36)
                theta_grid, phi_grid = np.meshgrid(theta, phi, indexing='ij')
                X_wet = wet_radius * np.sin(theta_grid) * np.cos(phi_grid)
                Y_wet = wet_radius * np.sin(theta_grid) * np.sin(phi_grid)
                Z_wet = wet_radius * np.cos(theta_grid)
            else:
                X_wet = self.X_wet
                Y_wet = self.Y_wet
                Z_wet = self.Z_wet
            
            return {
                'Xc': self.X_2d.tolist(),
                'Yc': self.Y_2d.tolist(),
                'Zc': self.Z_2d.tolist(),
                'X_outer': self.X_outer.tolist(),
                'Y_outer': self.Y_outer.tolist(),
                'Z_outer': self.Z_outer.tolist(),
                'X_wet': X_wet.tolist() if 'X_wet' in locals() else self.X_wet.tolist(),
                'Y_wet': Y_wet.tolist() if 'Y_wet' in locals() else self.Y_wet.tolist(),
                'Z_wet': Z_wet.tolist() if 'Z_wet' in locals() else self.Z_wet.tolist(),
                'C_eth': C_eth.tolist(),
                'C_wat': C_wat.tolist(),
                'T_liquid': (T_liquid - 273.15).tolist(),  # Convert to °C
                'time': (times[:idx+1] / 3600).tolist(),
                'gas_eth': gas_eth.tolist(),
                'gas_wat': gas_wat.tolist(),
                'C_eth_min_global': float(C_eth_min),
                'C_eth_max_global': float(C_eth_max),
                'C_wat_min_global': float(C_wat_min),
                'C_wat_max_global': float(C_wat_max),
                'total_ethanol': float(total_ethanol),
                'total_water': float(total_water),
                'initial_ethanol_mass': float(self.initial_ethanol_mass) if self.initial_ethanol_mass else 0.0,
                'initial_water_mass': float(self.initial_water_mass) if self.initial_water_mass else 0.0,
                'initial_total_mass': float(self.initial_total_mass) if self.initial_total_mass else 0.0,
                'ethanol_remaining': float(ethanol_remaining),
                'water_remaining': float(water_remaining),
                'ethanol_conc': float(np.mean(C_eth)),
                'water_conc': float(np.mean(C_wat)),
                'evaporated_percent': float(evaporated_percent),
                'current_time': float(time_hours),
                'T_liquid_avg': float(np.mean(T_liquid) - 273.15),
                'T_surface_avg': float(np.mean(T_liquid[-1, :]) - 273.15),
                'T_min': float(np.min(T_liquid) - 273.15),
                'T_max': float(np.max(T_liquid) - 273.15),
                'T_initial': float(constants.T_celsius),
                'wet_radius': float(wet_radius),
                'saturation': float(saturation),
                'saturated': bool(saturated),
                'time_index': int(idx),
                'R_sponge': float(self.current_R_sponge),
                'theta_max': float(constants.theta_max)
            }
        except Exception as e:
            print(f"Error getting 3D data: {e}")
            return self._generate_sample_data(time_hours)
    
    def _generate_sample_data(self, time_hours):
        """Generate sample data for demonstration"""
        N_r, N_theta = 20, 20
        r = np.linspace(0, self.current_R_sponge, N_r)
        theta = np.linspace(0, np.pi, N_theta)
        
        # Create meshgrid for 2D slice
        r_grid, theta_grid = np.meshgrid(r, theta, indexing='ij')
        X_2d = r_grid * np.sin(theta_grid)
        Y_2d = np.zeros_like(X_2d)
        Z_2d = r_grid * np.cos(theta_grid)
        
        # Generate sample concentration fields
        C_eth = np.zeros((N_r, N_theta))
        C_wat = np.zeros((N_r, N_theta))
        T_liquid = np.full((N_r, N_theta), constants.T)
        
        # Create radial concentration profile
        for i in range(N_r):
            for j in range(N_theta):
                r_norm = r[i] / self.current_R_sponge
                theta_norm = theta[j] / np.pi
                
                # Ethanol (more in center, evaporates from outside)
                C_eth[i, j] = 0.1 * np.exp(-(r_norm**2) / 0.3) * (1 - 0.3 * (1 - np.exp(-time_hours/10)))
                
                # Water (more uniform, evaporates slower)
                C_wat[i, j] = 0.05 * (1 - 0.3 * r_norm) * (0.8 + 0.2 * np.cos(theta_norm * np.pi)) * (1 - 0.2 * (1 - np.exp(-time_hours/20)))
                
                # Temperature (cooler at surface due to evaporation)
                T_liquid[i, j] = constants.T - 8 * r_norm * (1 - 0.5 * np.cos(theta_norm * np.pi)) * (1 - np.exp(-time_hours/5))
        
        # Generate spherical surfaces
        phi = np.linspace(0, 2*np.pi, 36)
        theta_surf, phi_surf = np.meshgrid(theta, phi, indexing='ij')
        X_outer = self.current_R_sponge * np.sin(theta_surf) * np.cos(phi_surf)
        Y_outer = self.current_R_sponge * np.sin(theta_surf) * np.sin(phi_surf)
        Z_outer = self.current_R_sponge * np.cos(theta_surf)
        
        # Wet radius (shrinks with time)
        wet_radius = self.current_R_sponge * (1 - 0.3 * (1 - np.exp(-time_hours/15)))
        X_wet = wet_radius * np.sin(theta_surf) * np.cos(phi_surf)
        Y_wet = wet_radius * np.sin(theta_surf) * np.sin(phi_surf)
        Z_wet = wet_radius * np.cos(theta_surf)
        
        # Time series
        time_points = np.linspace(0, time_hours, 10)
        gas_eth = 0.0001 * (1 - np.exp(-time_points/2))
        gas_wat = 0.00005 * (1 - np.exp(-time_points/3))
        
        return {
            'Xc': X_2d.tolist(),
            'Yc': Y_2d.tolist(),
            'Zc': Z_2d.tolist(),
            'X_outer': X_outer.tolist(),
            'Y_outer': Y_outer.tolist(),
            'Z_outer': Z_outer.tolist(),
            'X_wet': X_wet.tolist(),
            'Y_wet': Y_wet.tolist(),
            'Z_wet': Z_wet.tolist(),
            'C_eth': C_eth.tolist(),
            'C_wat': C_wat.tolist(),
            'T_liquid': (T_liquid - 273.15).tolist(),
            'time': time_points.tolist(),
            'gas_eth': gas_eth.tolist(),
            'gas_wat': gas_wat.tolist(),
            'C_eth_min_global': 0.0,
            'C_eth_max_global': 0.15,
            'C_wat_min_global': 0.0,
            'C_wat_max_global': 0.08,
            'total_ethanol': 0.5,
            'total_water': 0.3,
            'initial_ethanol_mass': 0.6,
            'initial_water_mass': 0.4,
            'initial_total_mass': 1.0,
            'ethanol_remaining': 95.0,
            'water_remaining': 96.0,
            'ethanol_conc': 0.08,
            'water_conc': 0.04,
            'evaporated_percent': 5.0,
            'current_time': time_hours,
            'T_liquid_avg': constants.T_celsius - 3.5,
            'T_surface_avg': constants.T_celsius - 5.0,
            'T_min': constants.T_celsius - 8.0,
            'T_max': constants.T_celsius - 2.0,
            'T_initial': constants.T_celsius,
            'wet_radius': float(wet_radius),
            'saturation': 0.85,
            'saturated': time_hours > 20,
            'time_index': 9,
            'R_sponge': float(self.current_R_sponge),
            'theta_max': float(constants.theta_max)
        }

sim_manager = SimulationManager()

# HTML template (same as before, but with correct title)
HTML_TEMPLATE_CORRECTED = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Corrected 3D Spherical Sponge Evaporation Simulation</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { 
            font-family: 'Inter', sans-serif; 
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%); 
            color: #e2e8f0; 
            min-height: 100vh; 
            padding: 20px; 
        }
        .container { 
            max-width: 1800px; 
            margin: 0 auto; 
            padding: 20px; 
        }
        .header { 
            text-align: center; 
            margin-bottom: 30px; 
            padding: 30px; 
            background: linear-gradient(135deg, rgba(30, 41, 59, 0.9) 0%, rgba(15, 23, 42, 0.9) 100%); 
            border-radius: 20px; 
            box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4); 
            border: 1px solid rgba(255, 255, 255, 0.1); 
        }
        .header h1 { 
            font-size: 2.5rem; 
            background: linear-gradient(90deg, #60a5fa, #8b5cf6); 
            -webkit-background-clip: text; 
            -webkit-text-fill-color: transparent; 
            margin-bottom: 15px; 
        }
        .control-panel { 
            background: rgba(30, 41, 59, 0.85); 
            border-radius: 15px; 
            padding: 20px; 
            margin-bottom: 20px; 
        }
        .time-control { 
            display: flex; 
            align-items: center; 
            gap: 20px; 
            flex-wrap: wrap; 
            margin-bottom: 20px;
        }
        .time-display { 
            background: linear-gradient(135deg, #1e40af, #3b82f6); 
            padding: 10px 20px; 
            border-radius: 10px; 
            font-weight: 700; 
            color: white; 
            font-size: 1.2rem; 
            min-width: 120px; 
            text-align: center; 
        }
        .temp-display { 
            background: linear-gradient(135deg, #ef4444, #f97316); 
            padding: 10px 20px; 
            border-radius: 10px; 
            font-weight: 700; 
            color: white; 
            font-size: 1.2rem; 
            min-width: 120px; 
            text-align: center; 
        }
        .simulation-controls { 
            display: flex; 
            gap: 15px; 
            margin-top: 15px; 
            flex-wrap: wrap; 
        }
        .sim-time-input { 
            background: rgba(15, 23, 42, 0.7); 
            border: 2px solid #3b82f6; 
            border-radius: 8px; 
            padding: 10px 15px; 
            color: white; 
            font-size: 1rem; 
            width: 150px; 
        }
        .param-input { 
            background: rgba(15, 23, 42, 0.7); 
            border: 2px solid #10b981; 
            border-radius: 8px; 
            padding: 10px 15px; 
            color: white; 
            font-size: 1rem; 
            width: 180px; 
        }
        .param-label { 
            display: flex; 
            flex-direction: column; 
            gap: 5px; 
        }
        .param-label span { 
            font-size: 0.85rem; 
            color: #94a3b8; 
        }
        input[type="range"] { 
            flex: 1; 
            height: 10px; 
            background: linear-gradient(90deg, #1e40af, #3b82f6); 
            border-radius: 5px; 
            min-width: 400px; 
        }
        .run-button { 
            background: linear-gradient(135deg, #3b82f6, #8b5cf6); 
            color: white; 
            border: none; 
            padding: 12px 30px; 
            border-radius: 10px; 
            font-size: 1.1rem; 
            font-weight: 600; 
            cursor: pointer; 
            transition: all 0.3s ease; 
        }
        .run-button:hover { 
            background: linear-gradient(135deg, #2563eb, #7c3aed); 
            transform: translateY(-2px); 
            box-shadow: 0 5px 15px rgba(59, 130, 246, 0.4); 
        }
        .run-button:active { 
            transform: translateY(0); 
        }
        .param-button { 
            background: linear-gradient(135deg, #10b981, #059669); 
        }
        .param-button:hover { 
            background: linear-gradient(135deg, #059669, #047857); 
        }
        .grid { 
            display: grid; 
            grid-template-columns: repeat(2, 1fr); 
            gap: 20px; 
            margin-bottom: 30px; 
        }
        .panel { 
            background: rgba(30, 41, 59, 0.85); 
            border-radius: 15px; 
            padding: 20px; 
            height: 500px;
        }
        .panel h2 { 
            font-size: 1.5rem; 
            color: #f1f5f9; 
            margin-bottom: 15px; 
            display: flex; 
            align-items: center; 
            gap: 10px; 
        }
        .panel h2 i { 
            color: #60a5fa; 
        }
        .plot-container { 
            width: 100%; 
            height: 400px; 
            background: rgba(15, 23, 42, 0.8); 
            border-radius: 10px; 
            overflow: hidden; 
        }
        .stats { 
            display: grid; 
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); 
            gap: 15px; 
            margin-top: 20px; 
        }
        .stat-card { 
            background: rgba(15, 23, 42, 0.7); 
            border-radius: 10px; 
            padding: 15px; 
            border-left: 4px solid; 
            transition: transform 0.3s ease; 
        }
        .stat-card:hover { 
            transform: translateY(-3px); 
            box-shadow: 0 5px 15px rgba(0, 0, 0, 0.3); 
        }
        .stat-title { 
            font-size: 0.9rem; 
            color: #94a3b8; 
            margin-bottom: 5px; 
        }
        .stat-value { 
            font-size: 1.5rem; 
            font-weight: 700; 
            color: #f1f5f9; 
        }
        .stat-change { 
            font-size: 0.8rem; 
            color: #10b981; 
            margin-top: 5px; 
        }
        .temperature-card { 
            border-left: 4px solid #ef4444; 
        }
        .boundary-card { 
            border-left: 4px solid #8b5cf6; 
        }
        .loading { 
            display: none; 
            position: fixed; 
            top: 0; 
            left: 0; 
            right: 0; 
            bottom: 0; 
            background: rgba(15, 23, 42, 0.95); 
            z-index: 1000; 
            align-items: center; 
            justify-content: center; 
            flex-direction: column; 
        }
        .loading-spinner { 
            width: 60px; 
            height: 60px; 
            border: 5px solid rgba(96, 165, 250, 0.3); 
            border-top: 5px solid #60a5fa; 
            border-radius: 50%; 
            animation: spin 1s linear infinite; 
            margin-bottom: 20px; 
        }
        .notification { 
            position: fixed; 
            top: 20px; 
            right: 20px; 
            background: #10b981; 
            color: white; 
            padding: 15px 25px; 
            border-radius: 10px; 
            box-shadow: 0 5px 15px rgba(0, 0, 0, 0.3); 
            display: none; 
            z-index: 1001; 
            animation: slideIn 0.3s ease; 
        }
        @keyframes slideIn { 
            from { transform: translateX(100%); opacity: 0; } 
            to { transform: translateX(0); opacity: 1; } 
        }
        @keyframes spin { 
            0% { transform: rotate(0deg); } 
            100% { transform: rotate(360deg); } 
        }
        .progress-bar { 
            width: 100%; 
            height: 6px; 
            background: rgba(255, 255, 255, 0.1); 
            border-radius: 3px; 
            margin-top: 10px; 
            overflow: hidden; 
        }
        .progress-fill { 
            height: 100%; 
            background: linear-gradient(90deg, #3b82f6, #8b5cf6); 
            width: 0%; 
            transition: width 0.3s ease; 
        }
        .param-section { 
            display: flex; 
            gap: 15px; 
            margin-top: 15px; 
            flex-wrap: wrap; 
            align-items: flex-end; 
        }
    </style>
</head>
<body>
    <div class="loading" id="loading">
        <div class="loading-spinner"></div>
        <div style="color: #60a5fa; font-size: 1.2rem; margin-bottom: 10px;" id="loading-text">Loading...</div>
        <div class="progress-bar">
            <div class="progress-fill" id="progress-fill"></div>
        </div>
    </div>

    <div class="notification" id="notification"></div>

    <div class="container">
        <div class="header">
            <h1><i class="fas fa-atom"></i> Corrected 3D Spherical Sponge Evaporation Simulation</h1>
            <p>Corrected Heat Transfer + Moving Boundary + Temperature Smoothing (0-100 hours)</p>
        </div>

        <div class="control-panel">
            <div class="time-control">
                <span class="time-display" id="time-display">4.0 hours</span>
                <span class="temp-display" id="temp-display">15.0°C</span>
                <input type="range" id="time-slider" min="0.1" max="100.0" step="0.1" value="4.0">
                <button class="run-button" id="run-button">
                    <i class="fas fa-play"></i> Run Corrected Simulation
                </button>
            </div>
            
            <div class="param-section">
                <div class="param-label">
                    <span>Sponge Radius Ratio (R/Rc): 0.01 - 0.6</span>
                    <input type="number" id="R-sponge-ratio" class="param-input" placeholder="Radius Ratio" min="0.01" max="0.6" step="0.01" value="0.4">
                </div>
                
                <div class="param-label">
                    <span>Temperature (°C): 15 - 35</span>
                    <input type="number" id="T-celsius" class="param-input" placeholder="Temperature" min="15" max="35" step="0.1" value="15.0">
                </div>
                
                <button class="run-button param-button" id="update-params-button">
                    <i class="fas fa-sliders-h"></i> Update Parameters
                </button>
            </div>
            
            <div class="simulation-controls">
                <input type="number" id="sim-time-input" class="sim-time-input" placeholder="Simulation time (hours)" min="0.1" max="100" step="0.1" value="4.0">
                <button class="run-button" id="quick-sim-button">
                    <i class="fas fa-bolt"></i> Quick Sim (4h)
                </button>
                <button class="run-button param-button" id="reload-button">
                    <i class="fas fa-sync-alt"></i> Reload Data
                </button>
            </div>
        </div>

        <div class="grid">
            <div class="panel">
                <h2><i class="fas fa-wine-bottle"></i> Ethanol Concentration</h2>
                <div class="plot-container" id="ethanol-plot"></div>
            </div>
            
            <div class="panel">
                <h2><i class="fas fa-tint"></i> Water Concentration</h2>
                <div class="plot-container" id="water-plot"></div>
            </div>
            
            <div class="panel">
                <h2><i class="fas fa-thermometer-half"></i> Temperature Distribution</h2>
                <div class="plot-container" id="temperature-plot"></div>
            </div>
            
            <div class="panel">
                <h2><i class="fas fa-chart-line"></i> Gas Phase Concentrations</h2>
                <div class="plot-container" id="gas-plot"></div>
            </div>
        </div>

        <div class="stats">
            <div class="stat-card">
                <div class="stat-title">Current Time</div>
                <div class="stat-value" id="current-time">4.0 h</div>
                <div class="stat-change" id="time-index">Step 0/0</div>
            </div>
            <div class="stat-card temperature-card">
                <div class="stat-title">Liquid Temperature</div>
                <div class="stat-value" id="liquid-temp">15.0°C</div>
                <div class="stat-change" id="temp-change">ΔT: 0.0 K</div>
            </div>
            <div class="stat-card">
                <div class="stat-title">Ethanol Remaining</div>
                <div class="stat-value" id="ethanol-remaining">100%</div>
                <div class="stat-change" id="ethanol-change">0.0000 mol/cm³</div>
            </div>
            <div class="stat-card">
                <div class="stat-title">Water Remaining</div>
                <div class="stat-value" id="water-remaining">100%</div>
                <div class="stat-change" id="water-change">0.0000 mol/cm³</div>
            </div>
            <div class="stat-card boundary-card">
                <div class="stat-title">Wet Radius</div>
                <div class="stat-value" id="wet-radius">6.0 cm</div>
                <div class="stat-change" id="saturation-level">100% saturated</div>
            </div>
            <div class="stat-card">
                <div class="stat-title">Evaporated</div>
                <div class="stat-value" id="evaporated-percent">0.0%</div>
                <div class="stat-change" id="simulation-status">Ready</div>
            </div>
        </div>
    </div>

    <script>
        let currentTime = 4.0;
        let simulationData = null;
        let currentRratio = 0.4;
        let currentTemp = 15.0;
        let currentRsponge = 6.0;

        document.addEventListener('DOMContentLoaded', function() {
            loadInitialData();
            setupEventListeners();
        });

        function setupEventListeners() {
            document.getElementById('time-slider').addEventListener('input', function(e) {
                currentTime = parseFloat(e.target.value);
                document.getElementById('time-display').textContent = currentTime.toFixed(1) + ' hours';
                updateData(currentTime);
            });
            
            document.getElementById('run-button').addEventListener('click', function() {
                const simTime = parseFloat(document.getElementById('sim-time-input').value) || currentTime;
                runCorrectedSimulation(simTime);
            });
            
            document.getElementById('quick-sim-button').addEventListener('click', function() {
                runCorrectedSimulation(4.0);
            });
            
            document.getElementById('update-params-button').addEventListener('click', function() {
                updateParameters();
            });
            
            document.getElementById('reload-button').addEventListener('click', function() {
                showNotification('Reloading data...', 'info');
                loadInitialData();
            });
            
            document.getElementById('sim-time-input').addEventListener('change', function(e) {
                let value = parseFloat(e.target.value);
                if (value < 0.1) value = 0.1;
                if (value > 100) value = 100;
                e.target.value = value.toFixed(1);
                document.getElementById('time-slider').value = value;
                currentTime = value;
                document.getElementById('time-display').textContent = value.toFixed(1) + ' hours';
            });
            
            document.getElementById('R-sponge-ratio').addEventListener('change', function(e) {
                let value = parseFloat(e.target.value);
                if (value < 0.01) value = 0.01;
                if (value > 0.6) value = 0.6;
                e.target.value = value.toFixed(2);
                currentRratio = value;
            });
            
            document.getElementById('T-celsius').addEventListener('change', function(e) {
                let value = parseFloat(e.target.value);
                if (value < 15) value = 15;
                if (value > 35) value = 35;
                e.target.value = value.toFixed(1);
                currentTemp = value;
            });
        }

        function showLoading(show, text = 'Loading...') {
            const loading = document.getElementById('loading');
            const textEl = document.getElementById('loading-text');
            if (textEl) textEl.textContent = text;
            loading.style.display = show ? 'flex' : 'none';
        }

        function showNotification(message, type = 'info') {
            const notification = document.getElementById('notification');
            if (!notification) return;
            
            notification.textContent = message;
            notification.style.background = type === 'success' ? '#10b981' : 
                                          type === 'error' ? '#ef4444' : 
                                          type === 'info' ? '#3b82f6' : '#f59e0b';
            notification.style.display = 'block';
            
            setTimeout(() => {
                notification.style.display = 'none';
            }, 3000);
        }

        function updateProgress(percent) {
            const progressFill = document.getElementById('progress-fill');
            if (progressFill) {
                progressFill.style.width = percent + '%';
            }
        }

        function loadInitialData() {
            showLoading(true, 'Loading corrected simulation data...');
            updateProgress(30);
            
            fetch('/get_corrected_params')
                .then(response => response.json())
                .then(data => {
                    if (data.T_celsius) {
                        document.getElementById('liquid-temp').textContent = data.T_celsius + '°C';
                        document.getElementById('temp-display').textContent = data.T_celsius + '°C';
                    }
                    
                    if (data.R_sponge) {
                        currentRsponge = data.R_sponge;
                    }
                    
                    updateProgress(60);
                    updateData(currentTime);
                    updateProgress(100);
                    
                    setTimeout(() => {
                        showLoading(false);
                    }, 500);
                })
                .catch(error => {
                    console.error('Error loading params:', error);
                    showLoading(false);
                    showNotification('Error loading parameters', 'error');
                });
        }

        function updateParameters() {
            const Rratio = parseFloat(document.getElementById('R-sponge-ratio').value);
            const temp = parseFloat(document.getElementById('T-celsius').value);
            
            showLoading(true, 'Updating parameters...');
            updateProgress(30);
            
            fetch('/update_corrected_parameters', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    R_sponge_ratio: Rratio,
                    T_celsius: temp
                })
            })
            .then(response => response.json())
            .then(data => {
                updateProgress(100);
                showLoading(false);
                
                if (data.T_celsius) {
                    document.getElementById('liquid-temp').textContent = data.T_celsius + '°C';
                    document.getElementById('temp-display').textContent = data.T_celsius + '°C';
                }
                
                if (data.R_sponge) {
                    currentRsponge = data.R_sponge;
                }
                
                showNotification('Parameters updated! Run simulation to see effects.', 'success');
            })
            .catch(error => {
                showLoading(false);
                showNotification('Error updating parameters: ' + error.message, 'error');
            });
        }

        function runCorrectedSimulation(simTime) {
            if (simTime > 100) {
                showNotification('Maximum simulation time is 100 hours', 'error');
                return;
            }
            
            showLoading(true, `Running corrected simulation for ${simTime} hours...`);
            updateProgress(10);
            
            let progress = 10;
            const progressInterval = setInterval(() => {
                progress += 2;
                if (progress < 90) {
                    updateProgress(progress);
                    document.getElementById('loading-text').textContent = 
                        `Running corrected simulation... ${progress}%`;
                }
            }, 500);
            
            fetch('/run_corrected_simulation', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ 
                    t_final: simTime,
                    R_sponge_ratio: currentRratio,
                    T_celsius: currentTemp
                })
            })
            .then(response => response.json())
            .then(data => {
                clearInterval(progressInterval);
                updateProgress(100);
                
                setTimeout(() => {
                    currentTime = Math.min(simTime, 100);
                    document.getElementById('time-slider').value = currentTime;
                    document.getElementById('time-display').textContent = currentTime.toFixed(1) + ' hours';
                    document.getElementById('sim-time-input').value = currentTime.toFixed(1);
                    
                    loadInitialData();
                    
                    showNotification('Corrected simulation completed!', 'success');
                }, 1000);
            })
            .catch(error => {
                clearInterval(progressInterval);
                showLoading(false);
                showNotification('Error: ' + error.message, 'error');
            });
        }

        function updateData(time) {
            showLoading(true, `Loading corrected data for ${time.toFixed(1)} hours...`);
            updateProgress(30);
            
            fetch(`/get_corrected_data?time=${time}`)
                .then(response => response.json())
                .then(data => {
                    simulationData = data;
                    createCorrectedPlots(data);
                    updateCorrectedStats(data);
                    updateProgress(100);
                    
                    setTimeout(() => {
                        showLoading(false);
                    }, 300);
                })
                .catch(error => {
                    console.error('Error loading data:', error);
                    showLoading(false);
                    showNotification('Error loading data.', 'error');
                });
        }

        function createCorrectedPlots(data) {
            // Create 3D spherical plots
            create3DSphericalPlot('ethanol-plot', data, 'C_eth', 
                'Ethanol Concentration (mol/cm³)', 'Viridis',
                data.C_eth_min_global, data.C_eth_max_global, true);
            
            create3DSphericalPlot('water-plot', data, 'C_wat',
                'Water Concentration (mol/cm³)', 'Blues',
                data.C_wat_min_global, data.C_wat_max_global, true);
            
            // Create temperature plot
            if (data.T_liquid && data.T_liquid.length > 0) {
                const tempMin = Math.min(data.T_min, data.T_liquid_avg - 10);
                const tempMax = Math.max(data.T_max, data.T_liquid_avg + 10);
                create3DSphericalPlot('temperature-plot', data, 'T_liquid',
                    'Temperature (°C)', 'RdBu',
                    tempMin, tempMax, false);
            }
            
            // Create gas concentrations plot
            createGasPlot(data.time, data.gas_eth, data.gas_wat, data.R_sponge);
        }

        function create3DSphericalPlot(divId, data, valueKey, title, colorscale, zmin, zmax, showWetRadius = false) {
            // Create traces array
            const traces = [];
            
            // Add outer sphere (transparent)
            traces.push({
                type: 'surface',
                x: data.X_outer,
                y: data.Y_outer,
                z: data.Z_outer,
                opacity: 0.1,
                colorscale: [[0, '#cccccc'], [1, '#cccccc']],
                showscale: false,
                hoverinfo: 'none'
            });
            
            // Add wet radius sphere if applicable
            if (showWetRadius && data.wet_radius && data.wet_radius < data.R_sponge) {
                traces.push({
                    type: 'surface',
                    x: data.X_wet,
                    y: data.Y_wet,
                    z: data.Z_wet,
                    opacity: 0.3,
                    colorscale: [[0, '#00ff00'], [1, '#00ff00']],
                    showscale: false,
                    hoverinfo: 'none',
                    name: 'Wet Region'
                });
            }
            
            // Add concentration/temperature surface
            const values = data[valueKey];
            const valueArray = flattenArray(values);
            
            traces.push({
                type: 'scatter3d',
                mode: 'markers',
                x: flattenArray(data.Xc),
                y: flattenArray(data.Yc),
                z: flattenArray(data.Zc),
                marker: {
                    size: 4,
                    color: valueArray,
                    colorscale: colorscale,
                    cmin: zmin,
                    cmax: zmax,
                    showscale: true,
                    colorbar: {
                        title: title,
                        titleside: 'right',
                        thickness: 15
                    }
                },
                hoverinfo: 'x+y+z+text',
                hovertemplate: `<b>${title}</b>: %{text:.2e}<extra></extra>`,
                text: valueArray,
                name: title
            });
            
            // Layout
            const R = data.R_sponge || 6.0;
            const layout = {
                title: {
                    text: title,
                    font: { size: 16, color: '#e2e8f0' }
                },
                scene: {
                    aspectmode: 'data',
                    xaxis: { 
                        title: 'X (cm)', 
                        backgroundcolor: 'rgba(15, 23, 42, 1)',
                        gridcolor: '#4a5568',
                        range: [-R*1.2, R*1.2]
                    },
                    yaxis: { 
                        title: 'Y (cm)', 
                        backgroundcolor: 'rgba(15, 23, 42, 1)',
                        gridcolor: '#4a5568',
                        range: [-R*1.2, R*1.2]
                    },
                    zaxis: { 
                        title: 'Z (cm)', 
                        backgroundcolor: 'rgba(15, 23, 42, 1)',
                        gridcolor: '#4a5568',
                        range: [-R*1.2, R*1.2]
                    },
                    bgcolor: 'rgba(15, 23, 42, 1)',
                    camera: { 
                        eye: { x: 1.8, y: 1.8, z: 1.2 }
                    }
                },
                margin: { l: 0, r: 100, b: 0, t: 40 },
                paper_bgcolor: 'rgba(30, 41, 59, 0)',
                plot_bgcolor: 'rgba(15, 23, 42, 1)',
                font: { color: '#e2e8f0' }
            };
            
            Plotly.newPlot(divId, traces, layout);
        }

        function flattenArray(arr) {
            const result = [];
            function flatten(item) {
                if (Array.isArray(item)) {
                    item.forEach(flatten);
                } else {
                    result.push(item);
                }
            }
            flatten(arr);
            return result;
        }

        function createGasPlot(time, ethData, watData, Rsponge) {
            const trace1 = {
                x: time,
                y: ethData,
                mode: 'lines+markers',
                name: 'Ethanol',
                line: { color: '#ff6b6b', width: 3 },
                marker: { size: 4 }
            };
            
            const trace2 = {
                x: time,
                y: watData,
                mode: 'lines+markers',
                name: 'Water',
                line: { color: '#4ecdc4', width: 3 },
                marker: { size: 4 }
            };
            
            // Add saturation threshold line
            const maxEth = Math.max(...ethData);
            const maxWat = Math.max(...watData);
            const maxVal = Math.max(maxEth, maxWat);
            
            const satTrace = {
                x: [time[0], time[time.length - 1]],
                y: [maxVal * 0.9, maxVal * 0.9],
                mode: 'lines',
                name: 'Saturation Threshold',
                line: { color: '#fbbf24', width: 2, dash: 'dash' }
            };
            
            const layout = {
                title: 'Gas Phase Concentrations',
                xaxis: { 
                    title: 'Time (hours)', 
                    gridcolor: '#4a5568',
                    range: [0, Math.max(...time, currentTime) * 1.05]
                },
                yaxis: { 
                    title: 'Concentration (mol/cm³)', 
                    tickformat: '.1e',
                    gridcolor: '#4a5568'
                },
                paper_bgcolor: 'rgba(30, 41, 59, 0)',
                plot_bgcolor: 'rgba(15, 23, 42, 1)',
                font: { color: '#e2e8f0' },
                legend: { 
                    bgcolor: 'rgba(15, 23, 42, 0.8)',
                    bordercolor: '#4a5568'
                },
                shapes: [{
                    type: 'line',
                    x0: currentTime,
                    x1: currentTime,
                    y0: 0,
                    y1: maxVal * 1.1 || 1e-6,
                    line: {
                        color: '#ffffff',
                        width: 2,
                        dash: 'dot'
                    }
                }]
            };
            
            Plotly.newPlot('gas-plot', [trace1, trace2, satTrace], layout);
        }

        function updateCorrectedStats(data) {
            document.getElementById('current-time').textContent = data.current_time.toFixed(1) + ' h';
            document.getElementById('time-index').textContent = `Step ${data.time_index + 1}`;
            
            if (data.T_liquid_avg !== undefined) {
                document.getElementById('liquid-temp').textContent = data.T_liquid_avg.toFixed(1) + '°C';
                document.getElementById('temp-display').textContent = data.T_liquid_avg.toFixed(1) + '°C';
                const deltaT = (data.T_liquid_avg - data.T_initial).toFixed(2);
                document.getElementById('temp-change').textContent = 'ΔT: ' + deltaT + ' K';
            }
            
            if (data.wet_radius !== undefined) {
                document.getElementById('wet-radius').textContent = data.wet_radius.toFixed(2) + ' cm';
                const saturationPercent = (data.saturation * 100).toFixed(1);
                document.getElementById('saturation-level').textContent = saturationPercent + '% saturated';
            }
            
            document.getElementById('ethanol-remaining').textContent = data.ethanol_remaining.toFixed(1) + '%';
            document.getElementById('water-remaining').textContent = data.water_remaining.toFixed(1) + '%';
            
            document.getElementById('ethanol-change').textContent = data.ethanol_conc.toExponential(4) + ' mol/cm³';
            document.getElementById('water-change').textContent = data.water_conc.toExponential(4) + ' mol/cm³';
            
            document.getElementById('evaporated-percent').textContent = data.evaporated_percent.toFixed(1) + '%';
            
            if (data.saturated) {
                document.getElementById('simulation-status').textContent = 'Gas Saturated - Evaporation Stopped';
                document.getElementById('simulation-status').style.color = '#fbbf24';
            } else if (data.evaporated_percent > 0.1) {
                document.getElementById('simulation-status').textContent = 'Evaporating...';
                document.getElementById('simulation-status').style.color = '#10b981';
            } else {
                document.getElementById('simulation-status').textContent = 'Initial Phase';
                document.getElementById('simulation-status').style.color = '#94a3b8';
            }
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE_CORRECTED)

@app.route('/get_corrected_params')
def get_corrected_params():
    params = {
        'R_sponge_ratio': float(constants.R_sponge_ratio),
        'T_celsius': float(constants.T_celsius),
        'T': float(constants.T),
        'R_sponge': float(constants.R_sponge),
        'R_cylinder': float(constants.R_cylinder),
        'initial_wet_radius': float(constants.initial_wet_radius),
        'corrected_features': True,
        'has_corrected_heat_transfer': True,
        'has_temperature_smoothing': True,
        'has_moving_boundary': True
    }
    return jsonify(params)

@app.route('/update_corrected_parameters', methods=['POST'])
def update_corrected_parameters():
    data = request.json
    R_sponge_ratio = float(data.get('R_sponge_ratio', constants.R_sponge_ratio))
    T_celsius = float(data.get('T_celsius', constants.T_celsius))
    
    # Apply limits
    R_sponge_ratio = np.clip(R_sponge_ratio, 0.01, 0.6)
    T_celsius = np.clip(T_celsius, 15.0, 35.0)
    
    # Update constants
    constants.R_sponge_ratio = R_sponge_ratio
    constants.R_sponge = constants.R_sponge_ratio * constants.R_cylinder
    constants.T_celsius = T_celsius
    constants.T = constants.T_celsius + 273.15
    constants.initial_wet_radius = constants.R_sponge
    
    # Update simulation manager
    sim_manager.current_R_sponge_ratio = R_sponge_ratio
    sim_manager.current_T_celsius = T_celsius
    sim_manager.current_R_sponge = constants.R_sponge
    
    print(f"Corrected parameters updated: R_sponge_ratio={R_sponge_ratio:.3f}, T={T_celsius:.1f}°C")
    
    return jsonify({
        'success': True,
        'R_sponge_ratio': float(constants.R_sponge_ratio),
        'T_celsius': float(constants.T_celsius),
        'R_sponge': float(constants.R_sponge),
        'message': f'Corrected parameters updated: R/Rc={R_sponge_ratio:.2f}, T={T_celsius:.1f}°C'
    })

@app.route('/run_corrected_simulation', methods=['POST'])
def api_run_corrected_simulation():
    try:
        data = request.json
        t_final_hours = float(data.get('t_final', 4.0))
        R_sponge_ratio = float(data.get('R_sponge_ratio', constants.R_sponge_ratio))
        T_celsius = float(data.get('T_celsius', constants.T_celsius))
        
        # Run simulation
        result = run_simulation_corrected(
            t_final=t_final_hours * 3600,
            R_sponge_ratio=R_sponge_ratio,
            T_celsius=T_celsius
        )
        
        # Update simulation manager with new data
        sim_manager.load_data()
        
        return jsonify({
            'success': True,
            'final_time': result['final_time'],
            'liquid_remaining': result['liquid_remaining'],
            'final_wet_radius': result['final_wet_radius'],
            'temperature_drop': result['temperature_drop'],
            'surface_temperature_drop': result['surface_temperature_drop'],
            'message': f'Corrected simulation completed for {t_final_hours:.1f} hours'
        })
        
    except Exception as e:
        print(f"Error running corrected simulation: {e}")
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e),
            'message': 'Error running corrected simulation'
        })

@app.route('/get_corrected_data')
def get_corrected_data():
    time_hours = float(request.args.get('time', 4.0))
    
    # Get data
    data = sim_manager.get_3d_data_for_time(time_hours)
    
    return jsonify(data)
if __name__ == '__main__':
    print("\n" + "="*80)
    print("CORRECTED SPHERICAL SPONGE EVAPORATION SIMULATION - 3D VISUALIZATION READY")
    print("="*80)
    
    print("\nCORRECTED FEATURES:")
    print("  ✓ Corrected spherical Laplacian for heat transfer")
    print("  ✓ Temperature-dependent properties")
    print("  ✓ Gaussian smoothing for temperature field")
    print("  ✓ Proper boundary conditions at poles and center")
    print("  ✓ Composition-dependent thermal properties")
    print("  ✓ Moving boundary with smooth transition")
    print("  ✓ 3D concentration visualization")
    print("  ✓ Realistic temperature distribution")
    
    print("\nPHYSICAL SYSTEM:")
    print(f"  Sponge Radius: {constants.R_sponge:.2f} cm")
    print(f"  Cylinder: R={constants.R_cylinder:.1f} cm, H={constants.H_cylinder:.1f} cm")
    print(f"  Temperature: {constants.T_celsius:.1f} °C ({constants.T:.1f} K)")
    print(f"  Pressure: {constants.P:.3f} bar")
    print(f"  Initial Ethanol Fraction: {constants.x_eth_initial:.3f}")
    print(f"  Porosity: ε = {constants.epsilon}")
    
    print("\nVISUALIZATION FEATURES:")
    print("  ✓ Corrected 3D spherical plots with proper temperature distribution")
    print("  ✓ Wet radius visualization (green sphere)")
    print("  ✓ Outer boundary visualization (gray sphere)")
    print("  ✓ Temperature distribution in 3D with realistic gradients")
    print("  ✓ Gas phase concentration history")
    print("  ✓ Real-time statistics display")
    print("  ✓ Interactive time slider (0-100 hours)")
    
    print("\nWEB INTERFACE:")
    print("  Access at: http://127.0.0.1:5000")
    print("  Use the controls to:")
    print("    - Adjust simulation time (0.1-100 hours)")
    print("    - Change sponge radius ratio (0.01-0.6)")
    print("    - Modify temperature (15-35°C)")
    print("    - Run corrected simulations")
    print("    - View real-time 3D visualizations")
    
    print("\n" + "="*80)
    print("\nStarting Flask web server...")
    print("Open your browser and navigate to: http://127.0.0.1:5000")
    print("Press Ctrl+C to stop the server\n")
    
    # Run the Flask app
    app.run(debug=True, host='127.0.0.1', port=5000)