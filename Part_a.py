import numpy as np
import matplotlib.pyplot as plt
import time
import sys
from flask import Flask, jsonify, render_template_string, request
import os
import json
from matplotlib import cm

def diff(arr):
    result = np.zeros(len(arr)-1)
    for i in range(len(arr)-1):
        result[i] = arr[i+1] - arr[i]
    return result

def linspace(start, stop, num):
    result = np.zeros(num)
    if num == 1:
        result[0] = start
        return result
    step = (stop - start) / (num - 1)
    for i in range(num):
        result[i] = start + i * step
    return result

def meshgrid(x, y, indexing='ij'):
    len_x = len(x)
    len_y = len(y)
    
    if indexing == 'ij':
        X = np.zeros((len_x, len_y))
        Y = np.zeros((len_x, len_y))
        for i in range(len_x):
            for j in range(len_y):
                X[i, j] = x[i]
                Y[i, j] = y[j]
        return X, Y
    else:
        X = np.zeros((len_y, len_x))
        Y = np.zeros((len_y, len_x))
        for i in range(len_y):
            for j in range(len_x):
                X[i, j] = x[j]
                Y[i, j] = y[i]
        return X, Y

def expp(arr):
    result = np.zeros_like(arr)
    if isinstance(arr, np.ndarray):
        for i in range(arr.size):
            result.flat[i] = np.exp(arr.flat[i])
    else:
        result = np.exp(arr)
    return result

class PhysicalConstants:
    R_cylinder = 15
    H_cylinder = 40
    R_sponge_ratio = 0.4
    R_sponge = R_sponge_ratio * R_cylinder
    theta_max = 0.985 * np.pi
    
    SAT_TOL = 1e-6
    
    T_celsius = 15
    T = T_celsius + 273.15
    P = 1.01325
    x_eth_initial = 0.85
    epsilon = 0.3
    
    D_liq = 1.25e-5
    D_eff = epsilon * D_liq
    R_gas = 83.1447
    
    properties = {
        'Water': {'a': -7.76451, 'b': 1.45838, 'c': -2.77580, 'd': -1.23303,'Tc': 647.35, 'Pc': 221.26, 'Theta': 12.22, 'MW': 18.015,'rho_liq': 0.9991},
        'Ethanol': {'a': -8.51838, 'b': 0.34163, 'c': -5.73683, 'd': 8.32581,'Tc': 513.9, 'Pc': 61.4, 'Theta': 51.77, 'MW': 46.069,'rho_liq': 0.7936},
        'Nitrogen': {'Tc': 126.2, 'Pc': 33.9, 'Theta': 9.08, 'MW': 28.013}
        }
    
    @staticmethod
    def calculate_initial_liquid_concentration(x_eth):
        V_w = constants.properties['Water']['MW'] / constants.properties['Water']['rho_liq']
        V_e = constants.properties['Ethanol']['MW'] / constants.properties['Ethanol']['rho_liq']
        x_w = 1.0 - x_eth
        V_mix = x_w * V_w + x_eth * V_e
        return 1.0 / V_mix

constants = PhysicalConstants()

V_sponge = (4/3) * np.pi * constants.R_sponge**3
V_gas = np.pi * constants.R_cylinder**2 * constants.H_cylinder - V_sponge
C_tot_gas = constants.P / (constants.R_gas * constants.T)

class ThermodynamicModel:
    @staticmethod
    def p_sat_wagner(T_K, comp_name):
        comp = constants.properties[comp_name]
        Tc = comp['Tc']
        Pc = comp['Pc']
        a, b, c, d = comp['a'], comp['b'], comp['c'], comp['d']
        
        tau = 1 - T_K / Tc
        numerator = a*tau + b*tau**1.5 + c*tau**3 + d*tau**6
        denominator = 1 - tau
        
        return Pc * expp(numerator/denominator)
    
    @staticmethod
    def activity_coefficients(x_water):
        x_ethanol = 1 - x_water
        ln_gamma_w = (0.9146 + 1.0736 * x_water) * (1 - x_water)**2
        ln_gamma_eth = (1.4514 - 1.0736 * x_ethanol) * x_water**2
        return expp(ln_gamma_w), expp(ln_gamma_eth)
    
    @staticmethod
    def equilibrium_gas_composition(x_w, x_e):
        gamma_w, gamma_e = ThermodynamicModel.activity_coefficients(x_w)
        P_sat_w = ThermodynamicModel.p_sat_wagner(constants.T, 'Water')
        P_sat_e = ThermodynamicModel.p_sat_wagner(constants.T, 'Ethanol')
        phi_i = 1
        
        y_w_eq = gamma_w * x_w * P_sat_w / (constants.P * phi_i)
        y_e_eq = gamma_e * x_e * P_sat_e / (constants.P * phi_i)
        
        total = y_w_eq + y_e_eq
        if total > 1:
            y_w_eq /= total
            y_e_eq /= total
        
        return y_w_eq, y_e_eq
    
    @staticmethod
    def binary_gas_diffusivity(comp1, comp2):
        Theta1 = constants.properties[comp1]['Theta']
        Theta2 = constants.properties[comp2]['Theta']
        MW1 = constants.properties[comp1]['MW']
        MW2 = constants.properties[comp2]['MW']
        
        MW_ij = 2 * (1/MW1 + 1/MW2)**(-1)
        numerator = 0.00143 * constants.T**1.75
        denominator = constants.P * (Theta1**(1/3) + Theta2**(1/3))**2 * np.sqrt(MW_ij)
        
        return numerator / denominator

thermo = ThermodynamicModel()

D_we = thermo.binary_gas_diffusivity('Water', 'Ethanol')
D_wn = thermo.binary_gas_diffusivity('Water', 'Nitrogen')
D_en = thermo.binary_gas_diffusivity('Ethanol', 'Nitrogen')

class SphericalGrid:
    def __init__(self, N_r=15, N_theta=15):
        self.N_r = N_r
        self.N_theta = N_theta
        
        linspace_result = linspace(0, 1, N_r)
        self.r = constants.R_sponge * (linspace_result**1.5)
        self.dr = diff(self.r)
        self.r_mid = 0.5 * (self.r[:-1] + self.r[1:])
        
        self.theta = linspace(0, np.pi, N_theta)
        self.dtheta = diff(self.theta)
        self.theta_mid = 0.5 * (self.theta[:-1] + self.theta[1:])
        
        self.R_grid, self.Theta_grid = meshgrid(self.r, self.theta, indexing='ij')
        
        self.sin_theta = np.sin(self.theta)
        self.cos_theta = np.cos(self.theta)
        self.sin_theta_mid = np.sin(self.theta_mid)
        self.cos_theta_mid = np.cos(self.theta_mid)
        
        self.cell_volumes = self._calculate_cell_volumes_vectorized()
        self.dA_surface = self._calculate_surface_areas()
        
        self.r_interface = np.zeros(N_r + 1)
        self.r_interface[0] = 0
        self.r_interface[1:-1] = self.r_mid
        self.r_interface[-1] = self.r[-1]
        
        self.theta_interface = np.zeros(N_theta + 1)
        self.theta_interface[0] = 0
        for i in range(1, N_theta):
            self.theta_interface[i] = self.theta_mid[i-1]
        self.theta_interface[-1] = np.pi
        
        self.dr_cell = diff(self.r_interface)
        self.dtheta_cell = diff(self.theta_interface)
    
    def _calculate_cell_volumes_vectorized(self):
        volumes = np.zeros((self.N_r, self.N_theta))
        
        r_in = np.zeros(self.N_r)
        r_out = np.zeros(self.N_r)
        
        r_in[0] = 0
        r_out[0] = self.r_mid[0] if self.N_r > 1 else self.r[0]
        
        for i in range(1, self.N_r-1):
            r_in[i] = self.r_mid[i-1]
            r_out[i] = self.r_mid[i]
        
        if self.N_r > 1:
            r_in[-1] = self.r_mid[-1]
            r_out[-1] = self.r[-1]
        
        theta_in = np.zeros(self.N_theta)
        theta_out = np.zeros(self.N_theta)
        
        theta_in[0] = 0
        theta_out[0] = self.theta_mid[0] if self.N_theta > 1 else self.theta[0]
        
        for i in range(1, self.N_theta-1):
            theta_in[i] = self.theta_mid[i-1]
            theta_out[i] = self.theta_mid[i]
        
        if self.N_theta > 1:
            theta_in[-1] = self.theta_mid[-1]
            theta_out[-1] = np.pi
        
        r_out3 = r_out**3
        r_in3 = r_in**3
        cos_theta_in = np.cos(theta_in)
        cos_theta_out = np.cos(theta_out)
        
        for i in range(self.N_r):
            for j in range(self.N_theta):
                volumes[i, j] = (2/3) * np.pi * (r_out3[i] - r_in3[i]) * (cos_theta_in[j] - cos_theta_out[j])
        
        return volumes
    
    def _calculate_surface_areas(self):
        dA_surface = np.zeros(self.N_theta)
        theta_interface = np.zeros(self.N_theta + 1)
        theta_interface[0] = 0
        for i in range(1, self.N_theta):
            theta_interface[i] = self.theta_mid[i-1]
        theta_interface[-1] = np.pi
        
        cos_theta = np.cos(theta_interface)
        for j in range(self.N_theta):
            dA_surface[j] = 2 * np.pi * constants.R_sponge**2 * (cos_theta[j] - cos_theta[j+1])
        
        return dA_surface
    
    def get_surface_indices(self):
        if not hasattr(self, '_surface_indices'):
            indices = []
            for i in range(len(self.theta)):
                if self.theta[i] <= constants.theta_max:
                    indices.append(i)
            self._surface_indices = np.array(indices)
        return self._surface_indices

grid = SphericalGrid(N_r=15, N_theta=15)

def initialize_concentrations():
    C_tot_liq = constants.calculate_initial_liquid_concentration(constants.x_eth_initial)
    x_w0 = 1 - constants.x_eth_initial
    x_e0 = constants.x_eth_initial
    
    C_w_initial = C_tot_liq * x_w0
    C_e_initial = C_tot_liq * x_e0
    
    C_w = np.full((grid.N_r, grid.N_theta), C_w_initial)
    C_e = np.full((grid.N_r, grid.N_theta), C_e_initial)
    
    C_w_gas = 0
    C_e_gas = 0
    
    return C_w, C_e, C_w_gas, C_e_gas

C_w, C_e, C_w_gas, C_e_gas = initialize_concentrations()

y_w_eq_initial, y_e_eq_initial = thermo.equilibrium_gas_composition(1 - constants.x_eth_initial,constants.x_eth_initial)

max_moles_w_gas = y_w_eq_initial * C_tot_gas * V_gas
max_moles_e_gas = y_e_eq_initial * C_tot_gas * V_gas

initial_moles_w = 0
initial_moles_e = 0
for i in range(grid.N_r):
    for j in range(grid.N_theta):
        initial_moles_w += C_w[i, j] * grid.cell_volumes[i, j]
        initial_moles_e += C_e[i, j] * grid.cell_volumes[i, j]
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
        
        self.sin_theta = np.sin(self.theta)
        self.sin_theta_interface = np.sin(self.theta_interface)
        
        self.sin_theta[0] = 1e-10
        self.sin_theta[-1] = 1e-10
        self.sin_theta_interface[0] = 1e-10
        self.sin_theta_interface[-1] = 1e-10
        
        self.A_r = np.zeros((N_r+1, N_theta))
        self.A_theta = np.zeros((N_r, N_theta+1))
        
        r_face_sq = self.r_interface**2
        cos_theta_south = np.cos(self.theta_interface[:-1])
        cos_theta_north = np.cos(self.theta_interface[1:])
        
        for i in range(N_r+1):
            for j in range(N_theta):
                self.A_r[i, j] = 2 * np.pi * r_face_sq[i] * (cos_theta_south[j] - cos_theta_north[j])
        
        for i in range(N_r):
            for j in range(N_theta+1):
                self.A_theta[i, j] = 2 * np.pi * self.r[i] * self.sin_theta_interface[j] * self.dr_cell[i]
        
        self.V_cell = self.grid.cell_volumes
        self.V_cell_inv = np.zeros_like(self.V_cell)
        for i in range(N_r):
            for j in range(N_theta):
                self.V_cell_inv[i, j] = 1.0 / self.V_cell[i, j]
        
        self.dr_inv = 1.0 / diff(self.r)
        self.dtheta_inv = 1.0 / diff(self.theta)
    
    def solve_step_optimized(self, C_old, dt, J_evap=None):
        N_r, N_theta = self.grid.N_r, self.grid.N_theta
        C_new = C_old.copy()
        
        theta_cn = 0.5
        alpha = self.D_eff * dt * theta_cn
        omega = 1.5
        max_iter = 300
        tol = 1e-6
        
        rhs = self._compute_rhs_optimized(C_old, dt)
        
        for iteration in range(max_iter):
            max_change = 0
            
            for i in range(1, N_r-1):
                for j in range(1, N_theta-1):
                    coeff_east = alpha * self.A_r[i+1, j] * self.dr_inv[i] * self.V_cell_inv[i, j]
                    coeff_west = alpha * self.A_r[i, j] * self.dr_inv[i-1] * self.V_cell_inv[i, j]
                    coeff_north = alpha * self.A_theta[i, j+1] * self.dtheta_inv[j] * self.V_cell_inv[i, j]
                    coeff_south = alpha * self.A_theta[i, j] * self.dtheta_inv[j-1] * self.V_cell_inv[i, j]
                    
                    coeff_center = 1 + coeff_east + coeff_west + coeff_north + coeff_south
                    
                    gs_update = (rhs[i, j] + 
                                coeff_east * C_new[i+1, j] +
                                coeff_west * C_new[i-1, j] +
                                coeff_north * C_new[i, j+1] +
                                coeff_south * C_new[i, j-1]) / coeff_center
                    
                    change = omega * (gs_update - C_new[i, j])
                    C_new[i, j] += change
                    
                    if abs(change) > max_change:
                        max_change = abs(change)
            
            self._apply_corrected_boundary_conditions(C_new, C_old, dt, J_evap)
            
            if max_change < tol:
                break
        
        return C_new
    
    def _compute_rhs_optimized(self, C_old, dt):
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
        
        for i in range(N_r):
            rhs[i, 0] = C_old[i, 0]
            rhs[i, -1] = C_old[i, -1]
        
        for j in range(N_theta):
            rhs[0, j] = C_old[0, j]
            rhs[-1, j] = C_old[-1, j]
        
        return rhs
    
    def _apply_corrected_boundary_conditions(self, C_new, C_old, dt, J_evap):
        N_r, N_theta = self.grid.N_r, self.grid.N_theta
        
        for j in range(1, N_theta-1):
            C_new[0, j] = C_new[1, j]
        
        surface_row = N_r - 1
        dr = self.r[surface_row] - self.r[surface_row-1]
        
        if J_evap is not None:
            for j in range(1, N_theta-1):
                if self.grid.theta[j] <= constants.theta_max and J_evap[j] > 0 and C_old[surface_row, j] > 0:
                    max_J_evap_available = max(C_old[surface_row, j] * dr / dt, 0)
                    max_J_evap_gradient = max(C_old[surface_row-1, j] * self.D_eff / dr, 0)
                    J_evap_limited = min(J_evap[j], max_J_evap_available, max_J_evap_gradient)
                    C_surface_calc = C_new[surface_row-1, j] - J_evap_limited * dr / self.D_eff
                    max_allowed = min(C_old[surface_row, j], C_new[surface_row-1, j])
                    C_surface_calc = min(C_surface_calc, max_allowed)
                    C_new[surface_row, j] = max(0.0, C_surface_calc)
                else:
                    C_new[surface_row, j] = C_new[surface_row-1, j]
        
        for i in range(N_r):
            C_new[i, 0] = C_new[i, 1]
            C_new[i, -1] = C_new[i, -2]
        
        return C_new

diffusion_solver = DiffusionSolverOptimized(grid, constants.D_eff)

class EvaporationModelOptimized:
    k_mass_w_base = 2 * D_we / constants.R_sponge
    k_mass_e_base = 2 * D_en / constants.R_sponge
    
    @staticmethod
    def calculate_effective_gas_diffusivity(y_w, y_e):
        y_n = max(1 - y_w - y_e, 1e-12)
        D_we_inv = 1 / D_we
        D_wn_inv = 1 / D_wn
        D_en_inv = 1 / D_en
        
        D_wm = 1 / (y_e * D_we_inv + y_n * D_wn_inv)
        D_em = 1 / (y_w * D_we_inv + y_n * D_en_inv)
        
        return D_wm, D_em
    
    @staticmethod
    def calculate_evaporation_flux_optimized(C_w_surf, C_e_surf, y_w_gas, y_e_gas):
        N_theta = len(C_w_surf)
        J_w = np.zeros(N_theta)
        J_e = np.zeros(N_theta)
        
        D_wm, D_em = EvaporationModelOptimized.calculate_effective_gas_diffusivity(y_w_gas, y_e_gas)
        k_mass_w = 2 * D_wm / constants.R_sponge
        k_mass_e = 2 * D_em / constants.R_sponge
        
        evap_region_mask = np.zeros(N_theta, dtype=bool)
        for j in range(N_theta):
            evap_region_mask[j] = grid.theta[j] <= constants.theta_max
        
        C_total = np.zeros(N_theta)
        for j in range(N_theta):
            C_total[j] = C_w_surf[j] + C_e_surf[j]
        
        valid_liquid_mask = np.zeros(N_theta, dtype=bool)
        for j in range(N_theta):
            valid_liquid_mask[j] = C_total[j] > 1e-10
        
        active_mask = np.zeros(N_theta, dtype=bool)
        for j in range(N_theta):
            active_mask[j] = evap_region_mask[j] and valid_liquid_mask[j]
        
        has_active = False
        for val in active_mask:
            if val:
                has_active = True
                break
        
        if has_active:
            for j in range(N_theta):
                if active_mask[j]:
                    x_w = C_w_surf[j] / C_total[j]
                    x_e = C_e_surf[j] / C_total[j]
                    y_w_eq, y_e_eq = thermo.equilibrium_gas_composition(x_w, x_e)
                    
                    delta_w = y_w_eq - y_w_gas
                    delta_e = y_e_eq - y_e_gas
                    
                    if abs(delta_w) < constants.SAT_TOL:
                        J_w[j] = 0
                    else:
                        J_w[j] = k_mass_w * C_tot_gas * delta_w
                    
                    if abs(delta_e) < constants.SAT_TOL:
                        J_e[j] = 0
                    else:
                        J_e[j] = k_mass_e * C_tot_gas * delta_e
        
        for j in range(N_theta):
            J_w[j] = max(J_w[j], 0)
            J_e[j] = max(J_e[j], 0)
        
        return J_w, J_e, k_mass_w, k_mass_e
    
    @staticmethod
    def update_gas_phase_optimized(C_w_gas, C_e_gas, J_w, J_e, dt):
        total_evap_w = 0
        total_evap_e = 0
        
        for j in range(len(J_w)):
            total_evap_w += J_w[j] * grid.dA_surface[j]
            total_evap_e += J_e[j] * grid.dA_surface[j]
        
        total_evap_w *= dt
        total_evap_e *= dt
        
        C_w_gas_new = C_w_gas + total_evap_w / V_gas
        C_e_gas_new = C_e_gas + total_evap_e / V_gas
        
        evap_rate_w = total_evap_w / dt if dt > 0 else 0
        evap_rate_e = total_evap_e / dt if dt > 0 else 0
        
        return C_w_gas_new, C_e_gas_new, evap_rate_w, evap_rate_e

evap_model = EvaporationModelOptimized()

class AdaptiveTimeStepperOptimized:
    def __init__(self, dt_initial=20, dt_min=2, dt_max=180, tolerance=5e-4):
        self.dt = dt_initial
        self.dt_min = dt_min
        self.dt_max = dt_max
        self.tolerance = tolerance
        self.safety_factor = 0.9
        self.C_ref = C_w[0,0] + C_e[0,0]
        self.consecutive_success = 0
    
    def adjust_time_step(self, error_estimate):
        if error_estimate < self.tolerance * 0.5:
            self.consecutive_success += 1
            
            if self.consecutive_success > 3:
                dt_new = min(self.dt * 1.3, self.dt_max)
            else:
                dt_new = min(self.dt * 1.1, self.dt_max)
        else:
            self.consecutive_success = 0
            dt_new = max(self.dt * 0.7, self.dt_min)
        
        dt_diffusive = 0.25 * (min(grid.dr)**2) / constants.D_eff
        dt_new = min(dt_new, dt_diffusive)
        
        if abs(dt_new - self.dt) / self.dt > 0.05:
            self.dt = dt_new
            return True
        
        return False
    
    def get_error_estimate(self, C_old, C_new):
        max_change = 0
        for i in range(C_old.shape[0]):
            for j in range(C_old.shape[1]):
                change = abs(C_new[i, j] - C_old[i, j]) / (abs(C_old[i, j]) + 1e-10)
                if change > max_change:
                    max_change = change
        return max_change

class ThreeDDataStorageOptimized:
    def __init__(self, grid, save_threshold=0.01):
        self.grid = grid
        self.save_threshold = save_threshold
        self.times = []
        self.ethanol_3d_data = []
        self.water_3d_data = []
        self.gas_concentrations = []
        self.evaporation_rates = []
        self.last_gas_state = None
        self.global_C_eth_min = float('inf')
        self.global_C_eth_max = float('-inf')
        self.global_C_wat_min = float('inf')
        self.global_C_wat_max = float('-inf')
        self.debug_info = []
    
    def store_time_step_optimized(self, time, C_ethanol, C_water, C_w_gas, C_e_gas, evap_rate_w, evap_rate_e, gas_saturated=False, force_store=False):
        current_gas_state = (C_w_gas, C_e_gas)
        
        eth_min = float('inf')
        eth_max = float('-inf')
        wat_min = float('inf')
        wat_max = float('-inf')
        
        for i in range(C_ethanol.shape[0]):
            for j in range(C_ethanol.shape[1]):
                val = C_ethanol[i, j]
                if val < eth_min:
                    eth_min = val
                if val > eth_max:
                    eth_max = val
                
                val2 = C_water[i, j]
                if val2 < wat_min:
                    wat_min = val2
                if val2 > wat_max:
                    wat_max = val2
        
        self.global_C_eth_min = min(self.global_C_eth_min, eth_min)
        self.global_C_eth_max = max(self.global_C_eth_max, eth_max)
        self.global_C_wat_min = min(self.global_C_wat_min, wat_min)
        self.global_C_wat_max = max(self.global_C_wat_max, wat_max)
        
        eth_mean = 0
        wat_mean = 0
        count = 0
        for i in range(C_ethanol.shape[0]):
            for j in range(C_ethanol.shape[1]):
                eth_mean += C_ethanol[i, j]
                wat_mean += C_water[i, j]
                count += 1
        eth_mean /= count
        wat_mean /= count
        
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
        
        if force_store:
            should_save = True
        elif len(self.times) == 0:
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
            self.gas_concentrations.append({'water': C_w_gas,'ethanol': C_e_gas})
            self.evaporation_rates.append({'water': evap_rate_w,'ethanol': evap_rate_e,'saturated': gas_saturated})
            self.last_gas_state = current_gas_state
    
    def save_to_file_optimized(self, filename="spherical_sponge_3d_data_optimized.npz"):
        save_data = {
            'times': np.array(self.times),'ethanol_3d_data': np.array(self.ethanol_3d_data),
            'water_3d_data': np.array(self.water_3d_data),'gas_water': np.array([d['water'] for d in self.gas_concentrations]),
            'gas_ethanol': np.array([d['ethanol'] for d in self.gas_concentrations]),'evap_rate_water': np.array([d['water'] for d in self.evaporation_rates]),
            'evap_rate_ethanol': np.array([d['ethanol'] for d in self.evaporation_rates]),'grid_r': self.grid.r,
            'grid_theta': self.grid.theta,'R_sponge': constants.R_sponge,'theta_max': constants.theta_max,
            'global_C_eth_min': self.global_C_eth_min,'global_C_eth_max': self.global_C_eth_max,'global_C_wat_min': self.global_C_wat_min,
            'global_C_wat_max': self.global_C_wat_max,'debug_info': np.array(self.debug_info, dtype=object)
        }
        np.savez_compressed(filename, **save_data)
        print(f"Optimized 3D data saved to {filename}")

def run_simulation_corrected(t_final=14400, R_sponge_ratio=None, T_celsius=None):
    if R_sponge_ratio is not None:
        constants.R_sponge_ratio = R_sponge_ratio
        constants.R_sponge = constants.R_sponge_ratio * constants.R_cylinder
    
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
    
    global grid
    grid = SphericalGrid(N_r=15, N_theta=15)
    
    global C_w, C_e, C_w_gas, C_e_gas
    C_w, C_e, C_w_gas, C_e_gas = initialize_concentrations()
    
    global initial_moles_w, initial_moles_e, initial_total_moles
    initial_moles_w = 0
    initial_moles_e = 0
    for i in range(grid.N_r):
        for j in range(grid.N_theta):
            initial_moles_w += C_w[i, j] * grid.cell_volumes[i, j]
            initial_moles_e += C_e[i, j] * grid.cell_volumes[i, j]
    initial_total_moles = initial_moles_w + initial_moles_e
    
    y_w_eq_initial, y_e_eq_initial = thermo.equilibrium_gas_composition(
        1.0 - constants.x_eth_initial, 
        constants.x_eth_initial
    )
    
    global max_moles_w_gas, max_moles_e_gas
    max_moles_w_gas = y_w_eq_initial * C_tot_gas * V_gas
    max_moles_e_gas = y_e_eq_initial * C_tot_gas * V_gas
    
    global diffusion_solver
    diffusion_solver = DiffusionSolverOptimized(grid, constants.D_eff)
    
    time_stepper = AdaptiveTimeStepperOptimized(dt_initial=20.0, tolerance=5e-4)
    
    data_storage = ThreeDDataStorageOptimized(grid, save_threshold=0.005)
    
    C_w_current = C_w.copy()
    C_e_current = C_e.copy()
    C_w_gas_current = C_w_gas
    C_e_gas_current = C_e_gas
    
    data_storage.store_time_step_optimized(0, C_e_current, C_w_current, C_w_gas_current, C_e_gas_current, 0, 0, False, True)
    
    t_current = 0
    step_count = 0
    last_print_time = 0
    
    simulation_start_time = time.time()
    
    N_theta = grid.N_theta
    C_w_surface = np.zeros(N_theta)
    C_e_surface = np.zeros(N_theta)
    
    print(f"Starting simulation for {t_final/3600:.1f} hours...")
    print(f"Parameters: R_sponge_ratio={constants.R_sponge_ratio:.2f}, T={constants.T_celsius:.1f}°C")
    
    eth_mean_initial = 0
    wat_mean_initial = 0
    count = 0
    for i in range(C_e_current.shape[0]):
        for j in range(C_e_current.shape[1]):
            eth_mean_initial += C_e_current[i, j]
            wat_mean_initial += C_w_current[i, j]
            count += 1
    eth_mean_initial /= count
    wat_mean_initial /= count
    
    print(f"Initial ethanol concentration: {eth_mean_initial:.6f} mol/cm³")
    print(f"Initial water concentration: {wat_mean_initial:.6f} mol/cm³")
    
    gas_saturated = False
    saturation_counter = 0
    
    while t_current < t_final - 1e-10:
        step_count += 1
        
        dt = min(time_stepper.dt, t_final - t_current)
        if dt < 1e-6:
            t_current = t_final
            break
        
        C_w_old = C_w_current.copy()
        C_e_old = C_e_current.copy()
        
        try:
            for j in range(N_theta):
                C_w_surface[j] = C_w_current[-1, j]
                C_e_surface[j] = C_e_current[-1, j]
            
            y_w_gas = C_w_gas_current / C_tot_gas
            y_e_gas = C_e_gas_current / C_tot_gas
            
            if not gas_saturated or saturation_counter < 3:
                total_surface = np.zeros(N_theta)
                for j in range(N_theta):
                    total_surface[j] = C_w_surface[j] + C_e_surface[j]
                
                valid_mask = np.zeros(N_theta, dtype=bool)
                for j in range(N_theta):
                    valid_mask[j] = (grid.theta[j] <= constants.theta_max) and (total_surface[j] > 1e-10)
                
                any_valid = False
                for val in valid_mask:
                    if val:
                        any_valid = True
                        break
                
                all_saturated = True
                
                if any_valid:
                    for j in range(N_theta):
                        if valid_mask[j]:
                            x_w = C_w_surface[j] / total_surface[j]
                            x_e = C_e_surface[j] / total_surface[j]
                            y_w_eq, y_e_eq = thermo.equilibrium_gas_composition(x_w, x_e)
                            
                            cell_saturated = (abs(y_w_eq - y_w_gas) < constants.SAT_TOL and
                                            abs(y_e_eq - y_e_gas) < constants.SAT_TOL)
                            
                            if not cell_saturated:
                                all_saturated = False
                                if (y_w_eq > y_w_gas and C_w_surface[j] > 1e-10) or \
                                   (y_e_eq > y_e_gas and C_e_surface[j] > 1e-10):
                                    break
                
                if all_saturated and any_valid:
                    saturation_counter += 1
                    if saturation_counter >= 3:
                        gas_saturated = True
                else:
                    saturation_counter = 0
                    gas_saturated = False
                    
                    total_gas_moles = C_w_gas_current + C_e_gas_current
                    max_possible_gas = C_tot_gas * 0.999
                    if total_gas_moles >= max_possible_gas:
                        gas_saturated = True
            
            if gas_saturated:
                J_w = np.zeros(N_theta)
                J_e = np.zeros(N_theta)
                _, _, k_mass_w, k_mass_e = evap_model.calculate_evaporation_flux_optimized(
                    C_w_surface, C_e_surface, y_w_gas, y_e_gas
                )
            else:
                J_w, J_e, k_mass_w, k_mass_e = evap_model.calculate_evaporation_flux_optimized(
                    C_w_surface, C_e_surface, y_w_gas, y_e_gas
                )
            
            for j in range(N_theta):
                if grid.theta[j] <= constants.theta_max:
                    max_J_w = C_w_current[-1, j] * grid.dr_cell[-1] / dt
                    max_J_e = C_e_current[-1, j] * grid.dr_cell[-1] / dt
                    
                    J_w[j] = min(J_w[j], max_J_w) if max_J_w > 0 else 0
                    J_e[j] = min(J_e[j], max_J_e) if max_J_e > 0 else 0
            
            total_w_before = 0
            total_e_before = 0
            for i in range(grid.N_r):
                for j in range(grid.N_theta):
                    total_w_before += C_w_current[i, j] * grid.cell_volumes[i, j]
                    total_e_before += C_e_current[i, j] * grid.cell_volumes[i, j]
            
            total_mass_before = (
                total_w_before + total_e_before +
                C_w_gas_current * V_gas +
                C_e_gas_current * V_gas
            )
            
            C_w_new = diffusion_solver.solve_step_optimized(C_w_current, dt, J_w)
            C_e_new = diffusion_solver.solve_step_optimized(C_e_current, dt, J_e)
            
            for i in range(C_w_new.shape[0]):
                for j in range(C_w_new.shape[1]):
                    C_w_new[i, j] = max(C_w_new[i, j], 0)
                    C_e_new[i, j] = max(C_e_new[i, j], 0)
            
            total_J_w = 0.0
            total_J_e = 0.0
            for j in range(N_theta):
                total_J_w += J_w[j] * grid.dA_surface[j]
                total_J_e += J_e[j] * grid.dA_surface[j]
            total_J_w *= dt
            total_J_e *= dt
            
            delta_w_sponge = 0
            delta_e_sponge = 0
            for i in range(grid.N_r):
                for j in range(grid.N_theta):
                    delta_w_sponge += (C_w_new[i, j] - C_w_current[i, j]) * grid.cell_volumes[i, j]
                    delta_e_sponge += (C_e_new[i, j] - C_e_current[i, j]) * grid.cell_volumes[i, j]
            
            C_w_gas_new, C_e_gas_new, evap_rate_w, evap_rate_e = \
                evap_model.update_gas_phase_optimized(C_w_gas_current, C_e_gas_current, J_w, J_e, dt)
            
            expected_delta_w = -total_J_w - (C_w_gas_new - C_w_gas_current) * V_gas
            expected_delta_e = -total_J_e - (C_e_gas_new - C_e_gas_current) * V_gas
            
            mass_error_w = delta_w_sponge - expected_delta_w
            mass_error_e = delta_e_sponge - expected_delta_e
            
            if abs(mass_error_w) > 1e-10:
                total_w = 0
                for i in range(C_w_new.shape[0]):
                    for j in range(C_w_new.shape[1]):
                        total_w += C_w_new[i, j] * grid.cell_volumes[i, j]
                
                if total_w > 0:
                    correction = 1 - mass_error_w / total_w
                    for i in range(C_w_new.shape[0]):
                        for j in range(C_w_new.shape[1]):
                            C_w_new[i, j] *= correction
            
            if abs(mass_error_e) > 1e-10:
                total_e = 0
                for i in range(C_e_new.shape[0]):
                    for j in range(C_e_new.shape[1]):
                        total_e += C_e_new[i, j] * grid.cell_volumes[i, j]
                
                if total_e > 0:
                    correction = 1 - mass_error_e / total_e
                    for i in range(C_e_new.shape[0]):
                        for j in range(C_e_new.shape[1]):
                            C_e_new[i, j] *= correction
            
            total_w_after = 0
            total_e_after = 0
            for i in range(grid.N_r):
                for j in range(grid.N_theta):
                    total_w_after += C_w_new[i, j] * grid.cell_volumes[i, j]
                    total_e_after += C_e_new[i, j] * grid.cell_volumes[i, j]
            
            total_mass_after = (
                total_w_after + total_e_after +
                C_w_gas_new * V_gas +
                C_e_gas_new * V_gas
            )
            
            mass_error = abs(total_mass_after - total_mass_before) / (total_mass_before + 1e-10)
            if mass_error > 1e-6:
                print(f"Warning: Mass error {mass_error:.2e} at step {step_count}")
                correction_factor = total_mass_before / (total_mass_after + 1e-10)
                for i in range(C_w_new.shape[0]):
                    for j in range(C_w_new.shape[1]):
                        C_w_new[i, j] *= correction_factor
                        C_e_new[i, j] *= correction_factor
            
            error_w = time_stepper.get_error_estimate(C_w_old, C_w_new)
            error_e = time_stepper.get_error_estimate(C_e_old, C_e_new)
            max_error = max(error_w, error_e)
            
            if max_error < time_stepper.tolerance or dt <= time_stepper.dt_min:
                t_current += dt
                C_w_current = C_w_new
                C_e_current = C_e_new
                C_w_gas_current = C_w_gas_new
                C_e_gas_current = C_e_gas_new
                
                time_stepper.adjust_time_step(max_error)
                
                is_final_step = abs(t_current - t_final) < 1e-6
                
                data_storage.store_time_step_optimized(t_current, C_e_current, C_w_current,C_w_gas_current, C_e_gas_current,evap_rate_w, evap_rate_e, gas_saturated, is_final_step)
            else:
                time_stepper.dt = max(time_stepper.dt * 0.5, time_stepper.dt_min)
        
        except Exception as e:
            print(f"Warning: Error at step {step_count}: {e}")
            time_stepper.dt = max(time_stepper.dt * 0.5, time_stepper.dt_min)
        
        if t_current - last_print_time >= 1800:
            hours = t_current / 3600
            total_w = 0
            total_e = 0
            for i in range(grid.N_r):
                for j in range(grid.N_theta):
                    total_w += C_w_current[i, j] * grid.cell_volumes[i, j]
                    total_e += C_e_current[i, j] * grid.cell_volumes[i, j]
            initial_total = initial_moles_w + initial_moles_e
            current_total = total_w + total_e
            fraction_remaining = current_total / initial_total
            
            eth_mean = 0
            count = 0
            for i in range(grid.N_r):
                for j in range(grid.N_theta):
                    eth_mean += C_e_current[i, j]
                    count += 1
            eth_mean /= count
            
            print(f"Time: {hours:.1f}h, Liquid: {fraction_remaining*100:.1f}%, Ethanol: {eth_mean:.6f}, Saturated: {gas_saturated}")
            last_print_time = t_current
    
    if abs(t_current - t_final) > 1e-6:
        t_current = t_final
    
    data_storage.store_time_step_optimized(t_current, C_e_current, C_w_current,C_w_gas_current, C_e_gas_current,0, 0, gas_saturated, True)
    
    simulation_time = time.time() - simulation_start_time
    
    data_storage.save_to_file_optimized()
    
    total_w_final = 0
    total_e_final = 0
    for i in range(grid.N_r):
        for j in range(grid.N_theta):
            total_w_final += C_w_current[i, j] * grid.cell_volumes[i, j]
            total_e_final += C_e_current[i, j] * grid.cell_volumes[i, j]
    fraction_remaining = (total_w_final + total_e_final) / (initial_moles_w + initial_moles_e)
    
    eth_mean_final = 0
    wat_mean_final = 0
    count = 0
    for i in range(grid.N_r):
        for j in range(grid.N_theta):
            eth_mean_final += C_e_current[i, j]
            wat_mean_final += C_w_current[i, j]
            count += 1
    eth_mean_final /= count
    wat_mean_final /= count
    
    print(f"Simulation completed in {simulation_time:.1f} seconds")
    print(f"Final ethanol concentration: {eth_mean_final:.6f} mol/cm³")
    print(f"Final water concentration: {wat_mean_final:.6f} mol/cm³")
    print(f"Liquid remaining: {fraction_remaining*100:.1f}%")
    
    return {
        'simulation_time': simulation_time,
        'final_time': t_current/3600,
        'total_steps': step_count,
        'data_points': len(data_storage.times),
        'liquid_remaining': fraction_remaining*100,
        'data_storage': data_storage,
        'final_eth_concentration': float(eth_mean_final),
        'final_wat_concentration': float(wat_mean_final),
        'R_sponge_ratio': float(constants.R_sponge_ratio),
        'T_celsius': float(constants.T_celsius)
    }

app = Flask(__name__)

simulation_data = None
simulation_results = None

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
        self.load_data()
    
    def load_data(self):
        try:
            self.data = np.load("spherical_sponge_3d_data_optimized.npz", allow_pickle=True)
            
            cell_volumes = grid.cell_volumes
            eth_data_0 = self.data['ethanol_3d_data'][0]
            wat_data_0 = self.data['water_3d_data'][0]
            
            self.initial_ethanol_mass = 0.0
            self.initial_water_mass = 0.0
            for i in range(eth_data_0.shape[0]):
                for j in range(eth_data_0.shape[1]):
                    self.initial_ethanol_mass += eth_data_0[i, j] * cell_volumes[i, j]
                    self.initial_water_mass += wat_data_0[i, j] * cell_volumes[i, j]
            
            self.initial_total_mass = self.initial_ethanol_mass + self.initial_water_mass
            
            
            if self.last_ethanol_avg is not None:
                eth_data_last = self.data['ethanol_3d_data'][-1]
                current_avg = 0.0
                count = 0
                for i in range(eth_data_last.shape[0]):
                    for j in range(eth_data_last.shape[1]):
                        current_avg += eth_data_last[i, j]
                        count += 1
                current_avg /= count
                print(f"Ethanol concentration changed: {self.last_ethanol_avg:.6f} -> {current_avg:.6f} mol/cm³")
                print(f"Change: {((current_avg - self.last_ethanol_avg)/self.last_ethanol_avg*100):.2f}%")
            else:
                eth_data_0 = self.data['ethanol_3d_data'][0]
                current_avg = 0
                count = 0
                for i in range(eth_data_0.shape[0]):
                    for j in range(eth_data_0.shape[1]):
                        current_avg += eth_data_0[i, j]
                        count += 1
                current_avg /= count
            
            eth_data_last = self.data['ethanol_3d_data'][-1]
            last_avg = 0.0
            count = 0
            for i in range(eth_data_last.shape[0]):
                for j in range(eth_data_last.shape[1]):
                    last_avg += eth_data_last[i, j]
                    count += 1
            last_avg /= count
            self.last_ethanol_avg = last_avg
            
            
        except FileNotFoundError:
            print("No simulation data found. Running initial simulation...")
            self.data = None
            self.run_new_simulation(4.0, self.current_R_sponge_ratio, self.current_T_celsius)
    
    def get_3d_data_for_time(self, time_hours):
        if self.data is None:
            return self._generate_dummy_data(time_hours)
        
        time_seconds = time_hours * 3600
        times = self.data['times']
        
        idx = 0
        min_diff = abs(times[0] - time_seconds)
        
        for i in range(1, len(times)):
            diff = abs(times[i] - time_seconds)
            if diff < min_diff:
                min_diff = diff
                idx = i
        
        if time_seconds > times[-1]:
            idx = len(times) - 1
        
        C_eth = self.data['ethanol_3d_data'][idx]
        C_wat = self.data['water_3d_data'][idx]
        gas_eth = self.data['gas_ethanol'][:idx+1]
        gas_wat = self.data['gas_water'][:idx+1]
        
        r = self.data['grid_r']
        theta = self.data['grid_theta']
        R = self.data['R_sponge']
        
        R2, T2 = meshgrid(r, theta, indexing="ij")
        X_cut = R2 * np.sin(T2)
        Y_cut = np.zeros_like(X_cut)
        Z_cut = R2 * np.cos(T2)
        
        phi = linspace(0, 2*np.pi, 30)
        T_s, P_s = meshgrid(theta, phi, indexing="ij")
        X_s = R * np.sin(T_s) * np.cos(P_s)
        Y_s = R * np.sin(T_s) * np.sin(P_s)
        Z_s = R * np.cos(T_s)
        
        if 'global_C_eth_min' in self.data:
            C_eth_min_global = float(self.data['global_C_eth_min'])
            C_eth_max_global = float(self.data['global_C_eth_max'])
            C_wat_min_global = float(self.data['global_C_wat_min'])
            C_wat_max_global = float(self.data['global_C_wat_max'])
        else:
            C_eth_min_global = float('inf')
            C_eth_max_global = float('-inf')
            C_wat_min_global = float('inf')
            C_wat_max_global = float('-inf')
            
            for i in range(len(self.data['ethanol_3d_data'])):
                eth_data = self.data['ethanol_3d_data'][i]
                wat_data = self.data['water_3d_data'][i]
                
                eth_min = float('inf')
                eth_max = float('-inf')
                wat_min = float('inf')
                wat_max = float('-inf')
                
                for m in range(eth_data.shape[0]):
                    for n in range(eth_data.shape[1]):
                        val = eth_data[m, n]
                        if val < eth_min:
                            eth_min = val
                        if val > eth_max:
                            eth_max = val
                        
                        val2 = wat_data[m, n]
                        if val2 < wat_min:
                            wat_min = val2
                        if val2 > wat_max:
                            wat_max = val2
                
                C_eth_min_global = min(C_eth_min_global, eth_min)
                C_eth_max_global = max(C_eth_max_global, eth_max)
                C_wat_min_global = min(C_wat_min_global, wat_min)
                C_wat_max_global = max(C_wat_max_global, wat_max)
        
        cell_volumes = grid.cell_volumes
        total_ethanol = 0.0
        total_water = 0.0
        for i in range(C_eth.shape[0]):
            for j in range(C_eth.shape[1]):
                total_ethanol += C_eth[i, j] * cell_volumes[i, j]
                total_water += C_wat[i, j] * cell_volumes[i, j]
        
        if self.initial_ethanol_mass is not None and self.initial_ethanol_mass > 0:
            percent_change_ethanol = (1 - total_ethanol / self.initial_ethanol_mass) * 100
            percent_change_water = (1 - total_water / self.initial_water_mass) * 100
            percent_change_total = (1 - (total_ethanol + total_water) / self.initial_total_mass) * 100
        else:
            percent_change_ethanol = 0
            percent_change_water = 0
            percent_change_total = 0
        
        is_saturated = False
        if 'evaporation_rates' in self.data and len(self.data['evaporation_rates']) > idx:
            evap_data = self.data['evaporation_rates'][idx]
            if isinstance(evap_data, dict) and 'saturated' in evap_data:
                is_saturated = bool(evap_data['saturated'])
            else:
                is_saturated = (self.data['evap_rate_water'][idx] < 1e-12 and 
                               self.data['evap_rate_ethanol'][idx] < 1e-12)
        elif 'evap_rate_water' in self.data and 'evap_rate_ethanol' in self.data:
            is_saturated = (self.data['evap_rate_water'][idx] < 1e-12 and 
                           self.data['evap_rate_ethanol'][idx] < 1e-12)
        
        C_eth_min_current = float('inf')
        C_eth_max_current = float('-inf')
        C_wat_min_current = float('inf')
        C_wat_max_current = float('-inf')
        
        for i in range(C_eth.shape[0]):
            for j in range(C_eth.shape[1]):
                val = C_eth[i, j]
                if val < C_eth_min_current:
                    C_eth_min_current = val
                if val > C_eth_max_current:
                    C_eth_max_current = val
                
                val2 = C_wat[i, j]
                if val2 < C_wat_min_current:
                    C_wat_min_current = val2
                if val2 > C_wat_max_current:
                    C_wat_max_current = val2
        
        return {
            'Xs': X_s.tolist(),
            'Ys': Y_s.tolist(),
            'Zs': Z_s.tolist(),
            'Xc': X_cut.tolist(),
            'Yc': Y_cut.tolist(),
            'Zc': Z_cut.tolist(),
            'C_eth': C_eth.tolist(),
            'C_wat': C_wat.tolist(),
            'time': (times[:idx+1] / 3600).tolist(),
            'gas_eth': gas_eth.tolist(),
            'gas_wat': gas_wat.tolist(),
            'C_eth_min_global': C_eth_min_global,
            'C_eth_max_global': C_eth_max_global,
            'C_wat_min_global': C_wat_min_global,
            'C_wat_max_global': C_wat_max_global,
            'C_eth_min_current': C_eth_min_current,
            'C_eth_max_current': C_eth_max_current,
            'C_wat_min_current': C_wat_min_current,
            'C_wat_max_current': C_wat_max_current,
            'total_ethanol': total_ethanol,
            'total_water': total_water,
            'initial_ethanol_mass': float(self.initial_ethanol_mass) if self.initial_ethanol_mass is not None else 0,
            'initial_water_mass': float(self.initial_water_mass) if self.initial_water_mass is not None else 0,
            'initial_total_mass': float(self.initial_total_mass) if self.initial_total_mass is not None else 0,
            'percent_evaporated': float(percent_change_total),
            'percent_evaporated_ethanol': float(percent_change_ethanol),
            'percent_evaporated_water': float(percent_change_water),
            'current_time': float(times[idx] / 3600),
            'time_index': int(idx),
            'saturated': bool(is_saturated),
            'R_sponge_ratio': float(self.current_R_sponge_ratio),
            'T_celsius': float(self.current_T_celsius)
        }
    
    def _generate_dummy_data(self, time_hours):
        print(f"Generating dummy data for {time_hours} hours")
        
        r = linspace(0, constants.R_sponge, 15)
        theta = linspace(0, np.pi, 15)
        R2, T2 = meshgrid(r, theta, indexing="ij")
        
        X_cut = R2 * np.sin(T2)
        Y_cut = np.zeros_like(X_cut)
        Z_cut = R2 * np.cos(T2)
        
        C_eth = np.zeros_like(R2)
        C_wat = np.zeros_like(R2)
        for i in range(R2.shape[0]):
            for j in range(R2.shape[1]):
                C_eth[i, j] = 0.01 * np.exp(-R2[i, j]**2 / (2*(constants.R_sponge/3)**2))
                C_wat[i, j] = 0.005 * (1 - np.exp(-R2[i, j]**2 / (2*(constants.R_sponge/2)**2)))
        
        times = linspace(0, time_hours, 10)
        gas_eth = np.zeros_like(times)
        gas_wat = np.zeros_like(times)
        for i in range(len(times)):
            gas_eth[i] = 0.0001 * (1 - np.exp(-times[i]/2))
            gas_wat[i] = 0.00005 * (1 - np.exp(-times[i]/3))
        
        phi = linspace(0, 2*np.pi, 30)
        T_s, P_s = meshgrid(theta, phi, indexing="ij")
        X_s = constants.R_sponge * np.sin(T_s) * np.cos(P_s)
        Y_s = constants.R_sponge * np.sin(T_s) * np.sin(P_s)
        Z_s = constants.R_sponge * np.cos(T_s)
        
        cell_volumes = grid.cell_volumes
        initial_ethanol = 0
        initial_water = 0
        for i in range(C_eth.shape[0]):
            for j in range(C_eth.shape[1]):
                initial_ethanol += C_eth[i, j] * cell_volumes[i, j]
                initial_water += C_wat[i, j] * cell_volumes[i, j]
        
        C_eth_min = float('inf')
        C_eth_max = float('-inf')
        C_wat_min = float('inf')
        C_wat_max = float('-inf')
        for i in range(C_eth.shape[0]):
            for j in range(C_eth.shape[1]):
                val = C_eth[i, j]
                if val < C_eth_min:
                    C_eth_min = val
                if val > C_eth_max:
                    C_eth_max = val
                
                val2 = C_wat[i, j]
                if val2 < C_wat_min:
                    C_wat_min = val2
                if val2 > C_wat_max:
                    C_wat_max = val2
        
        return {
            'Xs': X_s.tolist(),
            'Ys': Y_s.tolist(),
            'Zs': Z_s.tolist(),
            'Xc': X_cut.tolist(),
            'Yc': Y_cut.tolist(),
            'Zc': Z_cut.tolist(),
            'C_eth': C_eth.tolist(),
            'C_wat': C_wat.tolist(),
            'time': times.tolist(),
            'gas_eth': gas_eth.tolist(),
            'gas_wat': gas_wat.tolist(),
            'C_eth_min_global': C_eth_min,
            'C_eth_max_global': C_eth_max,
            'C_wat_min_global': C_wat_min,
            'C_wat_max_global': C_wat_max,
            'C_eth_min_current': C_eth_min,
            'C_eth_max_current': C_eth_max,
            'C_wat_min_current': C_wat_min,
            'C_wat_max_current': C_wat_max,
            'total_ethanol': initial_ethanol,
            'total_water': initial_water,
            'initial_ethanol_mass': initial_ethanol,
            'initial_water_mass': initial_water,
            'initial_total_mass': initial_ethanol + initial_water,
            'percent_evaporated': 0.0,
            'percent_evaporated_ethanol': 0.0,
            'percent_evaporated_water': 0.0,
            'current_time': float(time_hours),
            'time_index': 0,
            'saturated': False,
            'R_sponge_ratio': float(self.current_R_sponge_ratio),
            'T_celsius': float(self.current_T_celsius)
        }
    
    def run_new_simulation(self, t_final_hours, R_sponge_ratio=None, T_celsius=None):
        print(f"Starting new simulation for {t_final_hours} hours")
        if R_sponge_ratio is not None or T_celsius is not None:
            print(f"Parameters: R_sponge_ratio={R_sponge_ratio if R_sponge_ratio else constants.R_sponge_ratio:.2f}, "
                  f"T={T_celsius if T_celsius else constants.T_celsius:.1f}°C")
        
        if R_sponge_ratio is not None:
            self.current_R_sponge_ratio = R_sponge_ratio
        if T_celsius is not None:
            self.current_T_celsius = T_celsius
        
        t_final_seconds = t_final_hours * 3600
        
        results = run_simulation_corrected(t_final_seconds, self.current_R_sponge_ratio, self.current_T_celsius)
        
        self.load_data()
        
        return {
            'success': True,
            'simulation_time': results['simulation_time'],
            'final_time': results['final_time'],
            'liquid_remaining': results['liquid_remaining'],
            'final_eth_concentration': results['final_eth_concentration'],
            'final_wat_concentration': results['final_wat_concentration'],
            'total_steps': results['total_steps'],
            'data_points': results['data_points'],
            'R_sponge_ratio': results['R_sponge_ratio'],
            'T_celsius': results['T_celsius'],
            'message': f'Simulation completed for {t_final_hours:.2f} hours'
        }

sim_manager = SimulationManager()

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>3D Sponge Evaporation Simulation - 100H RANGE</title>
    <script src="https://cdn.plot.ly/plotly-2.27.0.min.js"></script>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap" rel="stylesheet">
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.4.0/css/all.min.css">
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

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

        .grid {
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 30px;
        }

        .panel {
            background: rgba(30, 41, 59, 0.85);
            border-radius: 15px;
            padding: 20px;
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
            height: 500px;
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
            border-left: 4px solid #60a5fa;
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

        .param-card {
            border-left: 4px solid #10b981;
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
            <h1><i class="fas fa-atom"></i> 3D Spherical Sponge Evaporation</h1>
            <p>Interactive visualization of ethanol-water mixture evaporation (0-100 hours)</p>
        </div>

        <div class="control-panel">
            <div class="time-control">
                <span class="time-display" id="time-display">4.0 hours</span>
                <input type="range" id="time-slider" min="0.1" max="100.0" step="0.1" value="4.0">
                <button class="run-button" id="run-button">
                    Run Simulation
                </button>
            </div>
            
            <div class="param-section">
                <div class="param-label">
                    <span>Sponge Radius Ratio (R/Rc): 0.0 - 0.6</span>
                    <input type="number" id="R-sponge-ratio" class="param-input" placeholder="Radius Ratio" min="0.01" max="0.6" step="0.01" value="0.4">
                </div>
                
                <div class="param-label">
                    <span>Temperature (°C): 15 - 35</span>
                    <input type="number" id="T-celsius" class="param-input" placeholder="Temperature" min="15" max="35" step="0.1" value="15.0">
                </div>
                
                <div class="param-label">
                    <span>Time of Simulation (hours): 0.1 - 100</span>
                    <input type="number" id="sim-time-input" class="param-input" placeholder="Simulation time" min="0.1" max="100" step="0.1" value="4.0">
                </div>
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
            
            <div class="panel" style="grid-column: span 2;">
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
            <div class="stat-card">
                <div class="stat-title">Ethanol Remaining</div>
                <div class="stat-value" id="ethanol-remaining">100.00000%</div>
                <div class="stat-change" id="ethanol-change">0.00000 mol/cm³</div>
            </div>
            <div class="stat-card">
                <div class="stat-title">Water Remaining</div>
                <div class="stat-value" id="water-remaining">100.00000%</div>
                <div class="stat-change" id="water-change">0.00000 mol/cm³</div>
            </div>
            <div class="stat-card param-card">
                <div class="stat-title">Sponge Radius Ratio</div>
                <div class="stat-value" id="sponge-ratio">0.40</div>
                <div class="stat-change" id="sponge-radius-calc">6.0 cm</div>
            </div>
            <div class="stat-card param-card">
                <div class="stat-title">Temperature</div>
                <div class="stat-value" id="temperature">15.0°C</div>
                <div class="stat-change">288.2 K</div>
            </div>
            <div class="stat-card">
                <div class="stat-title">Evaporated</div>
                <div class="stat-value" id="evaporated-percent">0.00000%</div>
                <div class="stat-change" id="simulation-status">Ready</div>
            </div>
        </div>
    </div>

    <script>
        let currentTime = 4.0;
        let simulationData = null;
        let maxAvailableTime = 4.0;
        let currentRratio = 0.4;
        let currentTemp = 15.0;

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
                runSimulation(simTime);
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
            document.getElementById('loading-text').textContent = text;
            document.getElementById('loading').style.display = show ? 'flex' : 'none';
        }

        function showNotification(message, type = 'info') {
            const notification = document.getElementById('notification');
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
            document.getElementById('progress-fill').style.width = percent + '%';
        }

        function loadInitialData() {
            showLoading(true, 'Loading simulation data...');
            updateProgress(30);
            
            fetch('/get_simulation_params')
                .then(response => response.json())
                .then(data => {
                    document.getElementById('temperature').textContent = data.T_celsius + '°C';
                    document.getElementById('sponge-ratio').textContent = data.R_sponge_ratio.toFixed(2);
                    document.getElementById('sponge-radius-calc').textContent = (data.R_sponge_ratio * 15).toFixed(1) + ' cm';
                    
                    document.getElementById('R-sponge-ratio').value = data.R_sponge_ratio.toFixed(2);
                    document.getElementById('T-celsius').value = data.T_celsius.toFixed(1);
                    
                    currentRratio = data.R_sponge_ratio;
                    currentTemp = data.T_celsius;
                    
                    fetch('/get_max_time')
                        .then(response => response.json())
                        .then(timeData => {
                            maxAvailableTime = Math.min(timeData.max_time, 100);
                            updateProgress(60);
                            
                            const slider = document.getElementById('time-slider');
                            slider.max = maxAvailableTime.toFixed(1);
                            
                            updateData(currentTime);
                            updateProgress(100);
                            
                            setTimeout(() => {
                                showLoading(false);
                            }, 500);
                        })
                        .catch(error => {
                            console.error('Error loading max time:', error);
                            showLoading(false);
                        });
                })
                .catch(error => {
                    console.error('Error loading params:', error);
                    showLoading(false);
                });
        }

        function runSimulation(simTime) {
            if (simTime > 100) {
                showNotification('Maximum simulation time is 100 hours', 'error');
                return;
            }
            
            showLoading(true, `Running simulation for ${simTime} hours...`);
            updateProgress(10);
            
            let progress = 10;
            const progressInterval = setInterval(() => {
                progress += 2;
                if (progress < 90) {
                    updateProgress(progress);
                    document.getElementById('loading-text').textContent = 
                        `Running simulation... ${progress}%`;
                }
            }, 500);
            
            fetch('/run_simulation', {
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
                
                showLoading(true, 'Simulation completed! Loading results...');
                
                setTimeout(() => {
                    if (simTime > maxAvailableTime) {
                        maxAvailableTime = Math.min(simTime, 100);
                        document.getElementById('time-slider').max = maxAvailableTime.toFixed(1);
                    }
                    
                    currentTime = Math.min(simTime, maxAvailableTime);
                    document.getElementById('time-slider').value = currentTime;
                    document.getElementById('time-display').textContent = currentTime.toFixed(1) + ' hours';
                    document.getElementById('sim-time-input').value = currentTime.toFixed(1);
                    
                    if (data.R_sponge_ratio) {
                        document.getElementById('sponge-ratio').textContent = data.R_sponge_ratio.toFixed(2);
                        document.getElementById('sponge-radius-calc').textContent = (data.R_sponge_ratio * 15).toFixed(1) + ' cm';
                    }
                    if (data.T_celsius) {
                        document.getElementById('temperature').textContent = data.T_celsius + '°C';
                    }
                    
                    loadInitialData();
                    
                    showNotification(data.message + ` (${data.final_time?.toFixed(1)}h simulated)`, 'success');
                    document.getElementById('simulation-status').textContent = 'Completed';
                }, 1000);
            })
            .catch(error => {
                clearInterval(progressInterval);
                showLoading(false);
                showNotification('Error: ' + error.message, 'error');
                console.error('Error running simulation:', error);
            });
        }

        function updateData(time) {
            showLoading(true, `Loading data for ${time.toFixed(1)} hours...`);
            updateProgress(30);
            
            fetch(`/get_data?time=${time}`)
                .then(response => response.json())
                .then(data => {
                    simulationData = data;
                    updatePlots(data);
                    updateStats(data);
                    updateProgress(100);
                    
                    setTimeout(() => {
                        showLoading(false);
                    }, 300);
                })
                .catch(error => {
                    console.error('Error loading data:', error);
                    showLoading(false);
                    showNotification('Error loading data. Please try again.', 'error');
                });
        }

        function updatePlots(data) {
            plotConcentration('ethanol-plot', data.Xc, data.Yc, data.Zc, data.C_eth, 
                            'Ethanol Concentration (mol/cm³)', 
                            data.C_eth_min_global, data.C_eth_max_global,
                            [[0, '#ff0000'], [0.5, '#ffff00'], [1, '#00ff00']],
                            data.Xs, data.Ys, data.Zs);
            
            plotConcentration('water-plot', data.Xc, data.Yc, data.Zc, data.C_wat,
                            'Water Concentration (mol/cm³)',
                            data.C_wat_min_global, data.C_wat_max_global,
                            [[0, '#0000ff'], [0.5, '#00ffff'], [1, '#ffffff']],
                            data.Xs, data.Ys, data.Zs);
            
            plotGasConcentrations(data.time, data.gas_eth, data.gas_wat);
        }

        function plotConcentration(divId, X, Y, Z, C, title, cmin, cmax, colorscale, Xs, Ys, Zs) {
            const sphereTrace = {
                type: 'surface',
                x: Xs,
                y: Ys,
                z: Zs,
                opacity: 0.1,
                colorscale: [[0, '#cccccc'], [1, '#cccccc']],
                showscale: false,
                hoverinfo: 'skip'
            };
            
            const concentrationTrace = {
                type: 'surface',
                x: X,
                y: Y,
                z: Z,
                surfacecolor: C,
                colorscale: colorscale,
                cmin: cmin,
                cmax: cmax,
                colorbar: {
                    title: title,
                    titleside: 'right',
                    tickformat: '.1e'
                },
                opacity: 0.8,
                contours: {
                    z: { show: true, width: 1, color: 'white' }
                },
                hoverinfo: 'x+y+z+text',
                hovertemplate: 'Conc: %{text:.2e} mol/cm³<extra></extra>',
                text: C
            };
            
            const layout = {
                title: title,
                scene: {
                    aspectmode: 'data',
                    xaxis: { 
                        title: 'X (cm)', 
                        backgroundcolor: 'rgba(15, 23, 42, 1)',
                        gridcolor: '#4a5568'
                    },
                    yaxis: { 
                        title: 'Y (cm)', 
                        backgroundcolor: 'rgba(15, 23, 42, 1)',
                        gridcolor: '#4a5568'
                    },
                    zaxis: { 
                        title: 'Z (cm)', 
                        backgroundcolor: 'rgba(15, 23, 42, 1)',
                        gridcolor: '#4a5568'
                    },
                    bgcolor: 'rgba(15, 23, 42, 1)',
                    camera: { eye: { x: 1.5, y: 1.5, z: 1 } }
                },
                margin: { l: 0, r: 100, b: 0, t: 50 },
                paper_bgcolor: 'rgba(30, 41, 59, 0)',
                plot_bgcolor: 'rgba(15, 23, 42, 1)',
                font: { color: '#e2e8f0' }
            };
            
            Plotly.newPlot(divId, [sphereTrace, concentrationTrace], layout);
        }

        function plotGasConcentrations(time, ethData, watData) {
            let maxVal = 0;
            for (let i = 0; i < ethData.length; i++) {
                if (ethData[i] > maxVal) maxVal = ethData[i];
                if (watData[i] > maxVal) maxVal = watData[i];
            }
            
            const trace1 = {
                x: time,
                y: ethData,
                mode: 'lines',
                name: 'Ethanol',
                line: { color: '#ff6b6b', width: 3 }
            };
            
            const trace2 = {
                x: time,
                y: watData,
                mode: 'lines',
                name: 'Water',
                line: { color: '#4ecdc4', width: 3 }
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
                    gridcolor: '#4a5568',
                    range: [0, maxVal * 1.1]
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
                    y1: maxVal * 1.1,
                    line: {
                        color: '#fbbf24',
                        width: 2,
                        dash: 'dash'
                    }
                }]
            };
            
            Plotly.newPlot('gas-plot', [trace1, trace2], layout);
        }

        function updateStats(data) {
            document.getElementById('current-time').textContent = data.current_time.toFixed(1) + ' h';
            document.getElementById('time-index').textContent = `Step ${data.time_index + 1}/${data.time.length}`;
            
            document.getElementById('temperature').textContent = data.T_celsius + '°C';
            document.getElementById('sponge-ratio').textContent = data.R_sponge_ratio.toFixed(2);
            document.getElementById('sponge-radius-calc').textContent = (data.R_sponge_ratio * 15).toFixed(1) + ' cm';
            
            document.getElementById('R-sponge-ratio').value = data.R_sponge_ratio.toFixed(2);
            document.getElementById('T-celsius').value = data.T_celsius.toFixed(1);
            
            currentRratio = data.R_sponge_ratio;
            currentTemp = data.T_celsius;
            
            const ethPercent = data.initial_ethanol_mass > 0 ? 
                (data.total_ethanol / data.initial_ethanol_mass * 100).toFixed(5) : '100.00000';
            const watPercent = data.initial_water_mass > 0 ? 
                (data.total_water / data.initial_water_mass * 100).toFixed(5) : '100.00000';
            
            document.getElementById('ethanol-remaining').textContent = ethPercent + '%';
            document.getElementById('water-remaining').textContent = watPercent + '%';
            
            const ethAvg = (data.C_eth_min_current + data.C_eth_max_current) / 2;
            const watAvg = (data.C_wat_min_current + data.C_wat_max_current) / 2;
            
            document.getElementById('ethanol-change').textContent = ethAvg.toExponential(5) + ' mol/cm³';
            document.getElementById('water-change').textContent = watAvg.toExponential(5) + ' mol/cm³';
            
            const evaporatedPercent = data.percent_evaporated.toFixed(5);
            
            document.getElementById('evaporated-percent').textContent = evaporatedPercent + '%';
            
            if (data.saturated) {
                document.getElementById('simulation-status').textContent = 'Gas Saturated - Evaporation Blocked';
                document.getElementById('simulation-status').style.color = '#fbbf24';
            } else if (parseFloat(evaporatedPercent) > 0.00001) {
                document.getElementById('simulation-status').textContent = 'Evaporating';
                document.getElementById('simulation-status').style.color = '#10b981';
            } else {
                document.getElementById('simulation-status').textContent = 'Ready';
                document.getElementById('simulation-status').style.color = '#94a3b8';
            }
        }
    </script>
</body>
</html>
'''

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/get_simulation_params')
def get_simulation_params():
    params = {
        'R_sponge': float(constants.R_sponge),
        'R_sponge_ratio': float(constants.R_sponge_ratio),
        'theta_max_deg': float(constants.theta_max * 180 / np.pi),
        'T_celsius': float(constants.T_celsius),
        'T': float(constants.T),
        'P': float(constants.P),
        'x_eth_initial': float(constants.x_eth_initial),
        'epsilon': float(constants.epsilon),
        'D_eff': float(constants.D_eff),
        'R_cylinder': float(constants.R_cylinder),
        'H_cylinder': float(constants.H_cylinder),
        'V_sponge': float(V_sponge),
        'V_gas': float(V_gas),
        'initial_moles_w': float(initial_moles_w),
        'initial_moles_e': float(initial_moles_e),
        'initial_total_moles': float(initial_total_moles),
        'max_moles_w_gas': float(max_moles_w_gas),
        'max_moles_e_gas': float(max_moles_e_gas),
        'C_tot_gas': float(C_tot_gas)
    }
    return jsonify(params)

@app.route('/update_parameters', methods=['POST'])
def update_parameters():
    data = request.json
    R_sponge_ratio = float(data.get('R_sponge_ratio', constants.R_sponge_ratio))
    T_celsius = float(data.get('T_celsius', constants.T_celsius))
    
    R_sponge_ratio = min(max(R_sponge_ratio, 0.01), 0.6)
    T_celsius = min(max(T_celsius, 15.0), 35.0)
    
    constants.R_sponge_ratio = R_sponge_ratio
    constants.R_sponge = constants.R_sponge_ratio * constants.R_cylinder
    constants.T_celsius = T_celsius
    constants.T = constants.T_celsius + 273.15
    
    sim_manager.current_R_sponge_ratio = R_sponge_ratio
    sim_manager.current_T_celsius = T_celsius
    
    print(f"Parameters updated: R_sponge_ratio={R_sponge_ratio:.3f}, T={T_celsius:.1f}°C")
    
    return jsonify({
        'success': True,
        'R_sponge_ratio': float(constants.R_sponge_ratio),
        'T_celsius': float(constants.T_celsius),
        'R_sponge': float(constants.R_sponge),
        'message': f'Parameters updated: R/Rc={R_sponge_ratio:.2f}, T={T_celsius:.1f}°C'
    })

@app.route('/run_simulation', methods=['POST'])
def run_simulation():
    data = request.json
    t_final_hours = float(data.get('t_final', 4.0))
    R_sponge_ratio = float(data.get('R_sponge_ratio', constants.R_sponge_ratio))
    T_celsius = float(data.get('T_celsius', constants.T_celsius))
    
    t_final_hours = min(max(t_final_hours, 0.1), 100.0)
    R_sponge_ratio = min(max(R_sponge_ratio, 0.01), 0.6)
    T_celsius = min(max(T_celsius, 15.0), 35.0)
    
    print(f"WEB REQUEST: Running simulation for {t_final_hours:.1f} hours")
    print(f"PARAMETERS: R_sponge_ratio={R_sponge_ratio:.2f}, T={T_celsius:.1f}°C")
    
    result = sim_manager.run_new_simulation(t_final_hours, R_sponge_ratio, T_celsius)
    
    sim_manager.load_data()
    
    return jsonify(result)

@app.route('/get_data')
def get_data():
    time_hours = float(request.args.get('time', 4.0))
    data = sim_manager.get_3d_data_for_time(time_hours)
    return jsonify(data)

@app.route('/get_max_time')
def get_max_time():
    if sim_manager.data is not None:
        max_time = sim_manager.data['times'][-1] / 3600
        return jsonify({'max_time': float(max_time)})
    else:
        return jsonify({'max_time': 4.0})

@app.route('/get_debug_info')
def get_debug_info():
    if sim_manager.data is not None and 'debug_info' in sim_manager.data:
        debug_data = sim_manager.data['debug_info'].tolist()
        return jsonify({
            'debug_info': debug_data,
            'has_data': True
        })
    else:
        return jsonify({
            'has_data': False,
            'message': 'No debug information available'
        })

if __name__ == '__main__':
    print("\n=== Physical system parameters ===")
    print(f"  Sponge Radius: {constants.R_sponge:.2f} cm")
    print(f"  Sponge Radius Ratio (R/Rc): {constants.R_sponge_ratio:.2f}")
    print(f"  Cylinder: R={constants.R_cylinder:.1f} cm, H={constants.H_cylinder:.1f} cm")
    print(f"  Sponge Volume: {V_sponge:.1f} cm³")
    print(f"  Gas Volume: {V_gas:.1f} cm³")
    print(f"  Temperature: {constants.T_celsius:.1f} °C")
    print(f"  Pressure: {constants.P:.3f} bar")
    print(f"  Initial Ethanol Fraction: {constants.x_eth_initial:.3f}")
    print(f"  Porosity: ε = {constants.epsilon}")
    print(f"  Effective Diffusivity: {constants.D_eff:.2e} cm²/s")
    
    print("\n=== Thermodynamic properties ===")
    print(f"  Binary diffusivities (gas phase):")
    print(f"    Water-Ethanol: {D_we:.2e} cm²/s")
    print(f"    Water-Nitrogen: {D_wn:.2e} cm²/s")
    print(f"    Ethanol-Nitrogen: {D_en:.2e} cm²/s")
    
    print("\n=== Numerical discretization ===")
    print(f"  Grid resolution: {grid.N_r} radial * {grid.N_theta} angular points")
    dr_min = float('inf')
    dr_max = float('-inf')
    for i in range(len(grid.dr)):
        if grid.dr[i] < dr_min:
            dr_min = grid.dr[i]
        if grid.dr[i] > dr_max:
            dr_max = grid.dr[i]
    print(f"  Radial spacing: min={dr_min:.3e} cm, max={dr_max:.3e} cm")
    dtheta_mean = 0.0
    for val in grid.dtheta:
        dtheta_mean += val
    dtheta_mean /= len(grid.dtheta)
    print(f"  Angular spacing: {dtheta_mean:.3f} rad")
    
    print("\n=== Initial conditions ===")
    C_tot_liq = constants.calculate_initial_liquid_concentration(constants.x_eth_initial)
    print(f"  Total liquid concentration: {C_tot_liq:.6f} mol/cm³")
    print(f"  Initial moles in sponge:")
    print(f"    Water: {initial_moles_w:.6f} mol")
    print(f"    Ethanol: {initial_moles_e:.6f} mol")
    print(f"    Total: {initial_total_moles:.6f} mol")
    
    print("\nAccess the web interface at: http://127.0.0.1:5000")
    
    app.run(debug=True, host='0.0.0.0', port=5000, threaded=True)
































