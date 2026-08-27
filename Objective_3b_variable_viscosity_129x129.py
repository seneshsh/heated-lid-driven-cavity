# -*- coding: utf-8 -*-

"""
Study Project
Objective 3(b)

Temperature-dependent viscosity using the final validated
129 x 129 staggered-grid Re = 400 solution.

Working fluid:
    50 vol.% ethylene glycol / water mixture

Baseline:
    - validated constant-viscosity Re = 400 flow
    - converged Objective 3(a) variable k(T), cp(T) temperature field

Variable-viscosity case:
    - k(T), cp(T) remain temperature dependent
    - viscosity varies with temperature
    - temperature and velocity are solved together

IMPORTANT MODELLING CHOICE
--------------------------
The physical viscosity data are used for their RELATIVE temperature
dependence. The kinematic viscosity is normalized so that:

    nu(T_ref = 325 K) = U_lid * L / 400

Therefore the reference Reynolds number remains Re_ref = 400.

The momentum diffusion extension used here is the simplified
conservative variable-coefficient form:

    div( nu(T) grad(u) )
    div( nu(T) grad(v) )

This is consistent with the simplified Objective 3(b) formulation
used previously in this study.

Required files in the same folder:
    Re400_staggered_129x129_flow.npz
    Objective3a_Solutions.npz
"""

import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.fft import dctn, idctn


# ============================================================
# 1. FILES
# ============================================================

FLOW_FILE = "Re400_staggered_129x129_flow.npz"
THERMAL_FILE = "Objective3a_Solutions.npz"


# ============================================================
# 2. PHYSICAL / REFERENCE SETTINGS
# ============================================================

Re_ref = 400.0

T_bottom = 350.0
T_top = 300.0
Delta_T = T_bottom - T_top

T_ref = 325.0

rho = 1057.87   # kg/m^3, retained from Objective 3(a)


# ============================================================
# 3. PROPERTY DATA
#
# 50 vol.% ethylene glycol / water mixture
#
# Same property dataset used in the earlier Objective 3 work.
# ============================================================

T_property = np.array([
    300.0,
    310.0,
    320.0,
    330.0,
    340.0,
    350.0
])


# Dynamic viscosity [Pa s]

mu_property = np.array([
    3.68146e-3,
    2.59799e-3,
    1.99281e-3,
    1.60757e-3,
    1.25875e-3,
    1.07039e-3
])


# Thermal conductivity [W/(m K)]

k_property = np.array([
    0.38436,
    0.39146,
    0.39713,
    0.40213,
    0.40677,
    0.40985
])


# Specific heat capacity [J/(kg K)]

cp_property = np.array([
    3310.15,
    3348.82,
    3387.30,
    3425.70,
    3464.18,
    3502.98
])


def mu_of_T(T):

    return np.interp(
        T,
        T_property,
        mu_property
    )


def k_of_T(T):

    return np.interp(
        T,
        T_property,
        k_property
    )


def cp_of_T(T):

    return np.interp(
        T,
        T_property,
        cp_property
    )


# ============================================================
# 4. LOAD VALIDATED FLOW
# ============================================================

if not os.path.exists(FLOW_FILE):

    raise FileNotFoundError(
        f"Could not find {FLOW_FILE}"
    )


flow = np.load(
    FLOW_FILE
)


u_stored = flow[
    "u_staggered"
]

v_stored = flow[
    "v_staggered"
]

x_cell = flow[
    "x_cell"
]

y_cell = flow[
    "y_cell"
]

U_lid = float(
    flow["U_lid"]
)

L = float(
    flow["L"]
)

nu_ref = float(
    flow["nu"]
)


nx = len(
    x_cell
)

ny = len(
    y_cell
)


dx = L / nx
dy = L / ny


# Physical staggered face arrays

u_base = u_stored[
    1:ny + 1,
    0:nx + 1
].copy()


v_base = v_stored[
    0:ny + 1,
    1:nx + 1
].copy()


# Enforce normal wall velocities exactly

u_base[:, 0] = 0.0
u_base[:, -1] = 0.0

v_base[0, :] = 0.0
v_base[-1, :] = 0.0


# ============================================================
# 5. LOAD CONVERGED OBJECTIVE 3(a) TEMPERATURE
# ============================================================

if not os.path.exists(THERMAL_FILE):

    raise FileNotFoundError(
        f"Could not find {THERMAL_FILE}"
    )


thermal = np.load(
    THERMAL_FILE
)


T_base = thermal[
    "T_variable"
].copy()


if T_base.shape != (ny, nx):

    raise ValueError(
        "Objective3a temperature field does not match "
        "the 129 x 129 validated flow grid."
    )


# ============================================================
# 6. REFERENCE PROPERTIES
# ============================================================

mu_ref = float(
    mu_of_T(T_ref)
)

k_ref = float(
    k_of_T(T_ref)
)

cp_ref = float(
    cp_of_T(T_ref)
)


def nu_of_T(T):

    """
    Scaled local kinematic viscosity.

    nu(T_ref) = nu_ref

    Thus the reference Re remains 400.
    """

    return (

        nu_ref
        *
        mu_of_T(T)
        /
        mu_ref

    )


print()
print("===================================================")
print("OBJECTIVE 3(b) - VARIABLE VISCOSITY")
print("===================================================")

print(
    f"Grid                   : {nx} x {ny}"
)

print(
    f"Reference Re           : {U_lid * L / nu_ref:.3f}"
)

print(
    f"Reference temperature  : {T_ref:.2f} K"
)

print(
    f"mu_ref                 : {mu_ref:.6e} Pa s"
)

print(
    f"nu_ref                 : {nu_ref:.6e} m^2/s"
)

print(
    f"nu(300 K)              : {float(nu_of_T(300.0)):.6e} m^2/s"
)

print(
    f"nu(350 K)              : {float(nu_of_T(350.0)):.6e} m^2/s"
)

print("===================================================")


# ============================================================
# 7. NUMERICAL SETTINGS
# ============================================================

dt_u = 1.0e-4

temperature_safety = 0.80

velocity_tol = 1.0e-7
temperature_tol = 1.0e-6

min_steps = 2000
max_steps = 400000

print_interval = 5000


# ============================================================
# 8. PRESSURE POISSON SOLVER
#
# Cell-centred pressure with homogeneous Neumann boundaries.
# DCT solution, same projection concept as the validated solver.
# ============================================================

lambda_x = (

    2.0
    *
    (
        np.cos(
            np.pi
            *
            np.arange(nx)
            /
            nx
        )
        -
        1.0
    )
    /
    dx**2

)


lambda_y = (

    2.0
    *
    (
        np.cos(
            np.pi
            *
            np.arange(ny)
            /
            ny
        )
        -
        1.0
    )
    /
    dy**2

)


poisson_denominator = (

    lambda_y[:, None]
    +
    lambda_x[None, :]

)


def solve_pressure_neumann(rhs):

    rhs = rhs - np.mean(
        rhs
    )

    rhs_hat = dctn(
        rhs,
        type=2,
        norm="ortho"
    )

    p_hat = np.zeros_like(
        rhs_hat
    )

    mask = np.abs(
        poisson_denominator
    ) > 1.0e-30

    p_hat[mask] = (

        rhs_hat[mask]
        /
        poisson_denominator[mask]

    )

    p_hat[0, 0] = 0.0

    p = idctn(
        p_hat,
        type=2,
        norm="ortho"
    )

    p -= np.mean(
        p
    )

    return p


# ============================================================
# 9. VELOCITY GHOST VALUES
# ============================================================

def make_u_ghost(u):

    """
    u is stored at vertical faces:
        shape = (ny, nx+1)

    Ghost rows enforce tangential wall velocity:
        bottom U = 0
        top    U = U_lid
    """

    ug = np.zeros(
        (ny + 2, nx + 1)
    )

    ug[1:-1, :] = u

    ug[0, :] = (
        -u[0, :]
    )

    ug[-1, :] = (

        2.0
        *
        U_lid

        -
        u[-1, :]

    )

    return ug


def make_v_ghost(v):

    """
    v is stored at horizontal faces:
        shape = (ny+1, nx)

    Ghost columns enforce zero tangential velocity
    on left and right walls.
    """

    vg = np.zeros(
        (ny + 1, nx + 2)
    )

    vg[:, 1:-1] = v

    vg[:, 0] = (
        -v[:, 0]
    )

    vg[:, -1] = (
        -v[:, -1]
    )

    return vg


# ============================================================
# 10. MOMENTUM CONVECTION
#
# Conservative central fluxes on staggered grid.
# ============================================================

def convection_u(u, v):

    ug = make_u_ghost(
        u
    )

    # x flux: d(u^2)/dx

    u_e = 0.5 * (
        u[:, 1:nx]
        +
        u[:, 2:nx + 1]
    )

    u_w = 0.5 * (
        u[:, 0:nx - 1]
        +
        u[:, 1:nx]
    )

    conv_x = (
        u_e**2
        -
        u_w**2
    ) / dx


    # y flux: d(uv)/dy

    u_n = 0.5 * (
        ug[1:ny + 1, 1:nx]
        +
        ug[2:ny + 2, 1:nx]
    )

    u_s = 0.5 * (
        ug[0:ny, 1:nx]
        +
        ug[1:ny + 1, 1:nx]
    )

    v_n = 0.5 * (
        v[1:ny + 1, 0:nx - 1]
        +
        v[1:ny + 1, 1:nx]
    )

    v_s = 0.5 * (
        v[0:ny, 0:nx - 1]
        +
        v[0:ny, 1:nx]
    )

    conv_y = (
        u_n * v_n
        -
        u_s * v_s
    ) / dy

    return (
        conv_x
        +
        conv_y
    )


def convection_v(u, v):

    vg = make_v_ghost(
        v
    )

    # y flux: d(v^2)/dy

    v_n = 0.5 * (
        v[1:ny, :]
        +
        v[2:ny + 1, :]
    )

    v_s = 0.5 * (
        v[0:ny - 1, :]
        +
        v[1:ny, :]
    )

    conv_y = (
        v_n**2
        -
        v_s**2
    ) / dy


    # x flux: d(uv)/dx

    v_e = 0.5 * (
        vg[1:ny, 1:nx + 1]
        +
        vg[1:ny, 2:nx + 2]
    )

    v_w = 0.5 * (
        vg[1:ny, 0:nx]
        +
        vg[1:ny, 1:nx + 1]
    )

    u_e = 0.5 * (
        u[0:ny - 1, 1:nx + 1]
        +
        u[1:ny, 1:nx + 1]
    )

    u_w = 0.5 * (
        u[0:ny - 1, 0:nx]
        +
        u[1:ny, 0:nx]
    )

    conv_x = (
        u_e * v_e
        -
        u_w * v_w
    ) / dx

    return (
        conv_x
        +
        conv_y
    )


# ============================================================
# 11. VARIABLE-VISCOSITY MOMENTUM DIFFUSION
#
# Simplified conservative model:
#
#     div( nu(T) grad(u) )
#     div( nu(T) grad(v) )
# ============================================================

def diffusion_u(u, nu_cell):

    ug = make_u_ghost(
        u
    )

    # nu interpolated to u locations

    nu_u = np.zeros(
        (ny, nx + 1)
    )

    nu_u[:, 1:nx] = 0.5 * (
        nu_cell[:, :-1]
        +
        nu_cell[:, 1:]
    )

    nu_u[:, 0] = nu_cell[:, 0]
    nu_u[:, nx] = nu_cell[:, -1]


    # x contribution for interior u faces

    nu_e = 0.5 * (
        nu_u[:, 1:nx]
        +
        nu_u[:, 2:nx + 1]
    )

    nu_w = 0.5 * (
        nu_u[:, 0:nx - 1]
        +
        nu_u[:, 1:nx]
    )

    diff_x = (

        nu_e
        *
        (
            u[:, 2:nx + 1]
            -
            u[:, 1:nx]
        )

        -

        nu_w
        *
        (
            u[:, 1:nx]
            -
            u[:, 0:nx - 1]
        )

    ) / dx**2


    # y contribution

    nu_bottom = float(
        nu_of_T(T_bottom)
    )

    nu_top = float(
        nu_of_T(T_top)
    )

    nu_ug = np.zeros(
        (ny + 2, nx + 1)
    )

    nu_ug[1:-1, :] = nu_u

    nu_ug[0, :] = nu_bottom
    nu_ug[-1, :] = nu_top


    nu_n = 0.5 * (
        nu_ug[1:ny + 1, 1:nx]
        +
        nu_ug[2:ny + 2, 1:nx]
    )

    nu_s = 0.5 * (
        nu_ug[0:ny, 1:nx]
        +
        nu_ug[1:ny + 1, 1:nx]
    )

    diff_y = (

        nu_n
        *
        (
            ug[2:ny + 2, 1:nx]
            -
            ug[1:ny + 1, 1:nx]
        )

        -

        nu_s
        *
        (
            ug[1:ny + 1, 1:nx]
            -
            ug[0:ny, 1:nx]
        )

    ) / dy**2


    return (
        diff_x
        +
        diff_y
    )


def diffusion_v(v, nu_cell):

    vg = make_v_ghost(
        v
    )

    # nu interpolated to v locations

    nu_v = np.zeros(
        (ny + 1, nx)
    )

    nu_v[1:ny, :] = 0.5 * (
        nu_cell[:-1, :]
        +
        nu_cell[1:, :]
    )

    nu_v[0, :] = float(
        nu_of_T(T_bottom)
    )

    nu_v[ny, :] = float(
        nu_of_T(T_top)
    )


    # y contribution for interior v faces

    nu_n = 0.5 * (
        nu_v[1:ny, :]
        +
        nu_v[2:ny + 1, :]
    )

    nu_s = 0.5 * (
        nu_v[0:ny - 1, :]
        +
        nu_v[1:ny, :]
    )

    diff_y = (

        nu_n
        *
        (
            v[2:ny + 1, :]
            -
            v[1:ny, :]
        )

        -

        nu_s
        *
        (
            v[1:ny, :]
            -
            v[0:ny - 1, :]
        )

    ) / dy**2


    # x contribution

    nu_vg = np.zeros(
        (ny + 1, nx + 2)
    )

    nu_vg[:, 1:-1] = nu_v

    nu_vg[:, 0] = nu_v[:, 0]
    nu_vg[:, -1] = nu_v[:, -1]


    nu_e = 0.5 * (
        nu_vg[1:ny, 1:nx + 1]
        +
        nu_vg[1:ny, 2:nx + 2]
    )

    nu_w = 0.5 * (
        nu_vg[1:ny, 0:nx]
        +
        nu_vg[1:ny, 1:nx + 1]
    )

    diff_x = (

        nu_e
        *
        (
            vg[1:ny, 2:nx + 2]
            -
            vg[1:ny, 1:nx + 1]
        )

        -

        nu_w
        *
        (
            vg[1:ny, 1:nx + 1]
            -
            vg[1:ny, 0:nx]
        )

    ) / dx**2


    return (
        diff_x
        +
        diff_y
    )


# ============================================================
# 12. TEMPERATURE TRANSPORT
#
# Same variable-k(T), cp(T) equation as Objective 3(a).
# ============================================================

def temperature_advection(T, u, v):

    T_xface = np.zeros(
        (ny, nx + 1)
    )

    T_xface[:, 1:nx] = np.where(

        u[:, 1:nx] >= 0.0,

        T[:, 0:nx - 1],

        T[:, 1:nx]
    )

    T_xface[:, 0] = T[:, 0]
    T_xface[:, nx] = T[:, -1]

    flux_x = (
        u
        *
        T_xface
    )


    T_yface = np.zeros(
        (ny + 1, nx)
    )

    T_yface[1:ny, :] = np.where(

        v[1:ny, :] >= 0.0,

        T[0:ny - 1, :],

        T[1:ny, :]
    )

    T_yface[0, :] = T_bottom
    T_yface[ny, :] = T_top

    flux_y = (
        v
        *
        T_yface
    )


    return (

        (
            flux_x[:, 1:]
            -
            flux_x[:, :-1]
        )
        /
        dx

        +

        (
            flux_y[1:, :]
            -
            flux_y[:-1, :]
        )
        /
        dy
    )


def variable_conduction(T):

    k_cell = k_of_T(
        T
    )

    Fx = np.zeros(
        (ny, nx + 1)
    )

    Fy = np.zeros(
        (ny + 1, nx)
    )


    # Interior x faces

    k_xface = 0.5 * (
        k_cell[:, :-1]
        +
        k_cell[:, 1:]
    )

    Fx[:, 1:nx] = (

        k_xface
        *
        (
            T[:, 1:]
            -
            T[:, :-1]
        )
        /
        dx

    )

    # Adiabatic side walls

    Fx[:, 0] = 0.0
    Fx[:, nx] = 0.0


    # Interior y faces

    k_yface = 0.5 * (
        k_cell[:-1, :]
        +
        k_cell[1:, :]
    )

    Fy[1:ny, :] = (

        k_yface
        *
        (
            T[1:, :]
            -
            T[:-1, :]
        )
        /
        dy

    )


    # Bottom wall

    k_bottom = float(
        k_of_T(T_bottom)
    )

    Fy[0, :] = (

        k_bottom
        *
        (
            T[0, :]
            -
            T_bottom
        )
        /
        (0.5 * dy)

    )


    # Top wall

    k_top = float(
        k_of_T(T_top)
    )

    Fy[ny, :] = (

        k_top
        *
        (
            T_top
            -
            T[-1, :]
        )
        /
        (0.5 * dy)

    )


    return (

        (
            Fx[:, 1:]
            -
            Fx[:, :-1]
        )
        /
        dx

        +

        (
            Fy[1:, :]
            -
            Fy[:-1, :]
        )
        /
        dy

    )


def calculate_temperature_dt(u, v, T):

    alpha_local = (

        k_of_T(T)
        /
        (
            rho
            *
            cp_of_T(T)
        )

    )

    u_max = np.max(
        np.abs(u)
    )

    v_max = np.max(
        np.abs(v)
    )

    alpha_max = np.max(
        alpha_local
    )

    rate = (

        u_max / dx

        +

        v_max / dy

        +

        2.0
        *
        alpha_max
        *
        (
            1.0 / dx**2
            +
            1.0 / dy**2
        )

    )

    return (

        temperature_safety
        /
        rate

    )


# ============================================================
# 13. NUSSELT NUMBER
#
# Same definition used in Objective 3(a).
# ============================================================

def calculate_nusselt(T):

    dTdy_bottom = (

        T[0, :]
        -
        T_bottom

    ) / (

        0.5
        *
        dy

    )

    k_bottom = float(
        k_of_T(T_bottom)
    )

    Nu_local = (

        -
        k_bottom
        /
        k_ref

        *
        L
        /
        Delta_T

        *
        dTdy_bottom

    )

    Nu_average = np.mean(
        Nu_local
    )

    return (
        Nu_local,
        Nu_average
    )


# ============================================================
# 14. BASELINE METRICS
# ============================================================

Nu_base_local, Nu_base_avg = calculate_nusselt(
    T_base
)


u_base_cell = 0.5 * (
    u_base[:, :-1]
    +
    u_base[:, 1:]
)

v_base_cell = 0.5 * (
    v_base[:-1, :]
    +
    v_base[1:, :]
)


print()
print(
    f"Baseline Objective 3(a) Nu = {Nu_base_avg:.6f}"
)

print(
    "Expected value is approximately 63.103."
)


# ============================================================
# 15. COUPLED VARIABLE-VISCOSITY RUN
# ============================================================

u = u_base.copy()
v = v_base.copy()
T = T_base.copy()

p = np.zeros(
    (ny, nx)
)


velocity_history = []
temperature_history = []
continuity_history = []


start_clock = time.perf_counter()

converged = False


for n in range(
        max_steps):


    u_old = u.copy()
    v_old = v.copy()
    T_old = T.copy()


    # ========================================================
    # 15.1 VARIABLE VISCOSITY
    # ========================================================

    nu_cell = nu_of_T(
        T_old
    )


    # ========================================================
    # 15.2 MOMENTUM PREDICTOR
    # ========================================================

    conv_u = convection_u(
        u_old,
        v_old
    )

    conv_v = convection_v(
        u_old,
        v_old
    )


    diff_u = diffusion_u(
        u_old,
        nu_cell
    )

    diff_v = diffusion_v(
        v_old,
        nu_cell
    )


    u_star = u_old.copy()
    v_star = v_old.copy()


    u_star[:, 1:nx] = (

        u_old[:, 1:nx]

        +

        dt_u
        *
        (
            -conv_u
            +
            diff_u
        )

    )


    v_star[1:ny, :] = (

        v_old[1:ny, :]

        +

        dt_u
        *
        (
            -conv_v
            +
            diff_v
        )

    )


    # Normal wall velocities

    u_star[:, 0] = 0.0
    u_star[:, nx] = 0.0

    v_star[0, :] = 0.0
    v_star[ny, :] = 0.0


    # ========================================================
    # 15.3 PRESSURE PROJECTION
    # ========================================================

    divergence_star = (

        (
            u_star[:, 1:]
            -
            u_star[:, :-1]
        )
        /
        dx

        +

        (
            v_star[1:, :]
            -
            v_star[:-1, :]
        )
        /
        dy

    )


    rhs = (
        divergence_star
        /
        dt_u
    )


    p = solve_pressure_neumann(
        rhs
    )


    u[:, 1:nx] = (

        u_star[:, 1:nx]

        -

        dt_u
        *
        (
            p[:, 1:]
            -
            p[:, :-1]
        )
        /
        dx

    )


    v[1:ny, :] = (

        v_star[1:ny, :]

        -

        dt_u
        *
        (
            p[1:, :]
            -
            p[:-1, :]
        )
        /
        dy

    )


    # Normal velocity BC

    u[:, 0] = 0.0
    u[:, nx] = 0.0

    v[0, :] = 0.0
    v[ny, :] = 0.0


    # ========================================================
    # 15.4 TEMPERATURE UPDATE
    # ========================================================

    dt_T = calculate_temperature_dt(
        u,
        v,
        T_old
    )


    advection_T = temperature_advection(
        T_old,
        u,
        v
    )


    conduction_T = variable_conduction(
        T_old
    )


    cp_cell = cp_of_T(
        T_old
    )


    dTdt = (

        -advection_T

        +

        conduction_T
        /
        (
            rho
            *
            cp_cell
        )

    )


    T = (

        T_old

        +

        dt_T
        *
        dTdt

    )


    # ========================================================
    # 15.5 SAFETY CHECK
    # ========================================================

    if (

        not np.all(
            np.isfinite(u)
        )

        or

        not np.all(
            np.isfinite(v)
        )

        or

        not np.all(
            np.isfinite(T)
        )

    ):

        raise RuntimeError(
            "Numerical instability detected."
        )


    if (

        np.min(T) < 250.0

        or

        np.max(T) > 400.0

    ):

        raise RuntimeError(
            "Temperature exceeded expected bounds."
        )


    # ========================================================
    # 15.6 RESIDUALS / CONTINUITY
    # ========================================================

    velocity_change = max(

        np.max(
            np.abs(
                u
                -
                u_old
            )
        ),

        np.max(
            np.abs(
                v
                -
                v_old
            )
        )
    )


    temperature_change = np.max(

        np.abs(
            T
            -
            T_old
        )

    )


    divergence = (

        (
            u[:, 1:]
            -
            u[:, :-1]
        )
        /
        dx

        +

        (
            v[1:, :]
            -
            v[:-1, :]
        )
        /
        dy

    )


    continuity_linf = (

        np.max(
            np.abs(
                divergence
            )
        )

        *
        L
        /
        U_lid

    )


    velocity_history.append(
        velocity_change
    )

    temperature_history.append(
        temperature_change
    )

    continuity_history.append(
        continuity_linf
    )


    if n % print_interval == 0:

        print(

            f"Step {n:7d} | "
            f"U-change = {velocity_change:.3e} | "
            f"T-change = {temperature_change:.3e} K | "
            f"Div Linf = {continuity_linf:.3e} | "
            f"dt_T = {dt_T:.3e}"

        )


    if (

        n >= min_steps

        and

        velocity_change < velocity_tol

        and

        temperature_change < temperature_tol

    ):

        converged = True

        break


elapsed = (

    time.perf_counter()

    -
    start_clock

)


# ============================================================
# 16. FINAL POST-PROCESSING
# ============================================================

Nu_variable_local, Nu_variable_avg = calculate_nusselt(
    T
)


u_cell = 0.5 * (
    u[:, :-1]
    +
    u[:, 1:]
)

v_cell = 0.5 * (
    v[:-1, :]
    +
    v[1:, :]
)


speed_base = np.sqrt(
    u_base_cell**2
    +
    v_base_cell**2
)

speed_variable = np.sqrt(
    u_cell**2
    +
    v_cell**2
)


max_velocity_difference = np.max(

    np.abs(
        speed_variable
        -
        speed_base
    )

)


max_temperature_difference = np.max(

    np.abs(
        T
        -
        T_base
    )

)


Nu_change_percent = (

    (
        Nu_variable_avg
        -
        Nu_base_avg
    )

    /
    Nu_base_avg

    *
    100.0

)


mu_final = mu_of_T(
    T
)


nu_final = nu_of_T(
    T
)


# ============================================================
# 17. FINAL RESULTS
# ============================================================

print()
print("===================================================")
print("OBJECTIVE 3(b) FINAL RESULTS")
print("===================================================")

print()
print("BASELINE: CONSTANT VISCOSITY + VARIABLE k(T), cp(T)")

print(
    f"Average Nu             = {Nu_base_avg:.6f}"
)


print()
print("VARIABLE VISCOSITY + VARIABLE k(T), cp(T)")

print(
    f"Average Nu             = {Nu_variable_avg:.6f}"
)

print(
    f"Converged              = {converged}"
)

print(
    f"Steps                  = {n + 1}"
)

print(
    f"Final velocity change  = {velocity_change:.6e}"
)

print(
    f"Final temperature dT   = {temperature_change:.6e} K"
)

print(
    f"Final continuity Linf  = {continuity_linf:.6e}"
)


print()
print("COMPARISON")

print(
    f"Nu change              = {Nu_change_percent:.3f} %"
)

print(
    f"Max velocity change    = {max_velocity_difference:.6e} m/s"
)

print(
    f"Max temperature change = {max_temperature_difference:.6f} K"
)

print(
    f"mu minimum             = {np.min(mu_final):.6e} Pa s"
)

print(
    f"mu maximum             = {np.max(mu_final):.6e} Pa s"
)

print(
    f"Execution time         = {elapsed:.2f} s"
)

print("===================================================")


# ============================================================
# 18. SAVE RESULTS
# ============================================================

summary = pd.DataFrame({

    "Quantity": [
        "Nu baseline",
        "Nu variable viscosity",
        "Nu change percent",
        "Max velocity change m/s",
        "Max temperature change K",
        "Final velocity change",
        "Final temperature change K",
        "Final continuity Linf",
        "Steps",
        "Execution time s"
    ],

    "Value": [
        Nu_base_avg,
        Nu_variable_avg,
        Nu_change_percent,
        max_velocity_difference,
        max_temperature_difference,
        velocity_change,
        temperature_change,
        continuity_linf,
        n + 1,
        elapsed
    ]
})


summary.to_csv(
    "Objective3b_Results.csv",
    index=False
)


np.savez(

    "Objective3b_Solution.npz",

    u=u,

    v=v,

    p=p,

    T=T,

    nu=nu_final,

    mu=mu_final,

    Nu_local=Nu_variable_local,

    Nu_average=Nu_variable_avg,

    u_baseline=u_base,

    v_baseline=v_base,

    T_baseline=T_base,

    Nu_baseline=Nu_base_local,

    x_cell=x_cell,

    y_cell=y_cell
)


# ============================================================
# 19. PLOTS
# ============================================================

mid_x = nx // 2


# Dynamic viscosity versus temperature

plt.figure(
    figsize=(7, 5)
)

plt.plot(
    T_property,
    mu_property * 1000.0,
    marker="o"
)

plt.xlabel(
    "Temperature [K]"
)

plt.ylabel(
    r"Dynamic viscosity $\mu$ [mPa s]"
)

plt.title(
    "Temperature-Dependent Dynamic Viscosity"
)

plt.grid()

plt.tight_layout()

plt.savefig(
    "Objective3b_mu_vs_T.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Centreline horizontal velocity

plt.figure(
    figsize=(7, 6)
)

plt.plot(

    u_base_cell[:, mid_x]
    /
    U_lid,

    y_cell
    /
    L,

    linewidth=2.2,

    label="Constant viscosity"
)

plt.plot(

    u_cell[:, mid_x]
    /
    U_lid,

    y_cell
    /
    L,

    "--",

    linewidth=2.2,

    label=r"Variable $\mu(T)$"
)

plt.xlabel(
    r"$u/U_{\mathrm{lid}}$"
)

plt.ylabel(
    r"$y/L$"
)

plt.title(
    r"Centreline Velocity Comparison, $Re_{\mathrm{ref}}=400$"
)

plt.grid()

plt.legend()

plt.tight_layout()

plt.savefig(
    "Objective3b_u_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Centreline temperature

plt.figure(
    figsize=(7, 6)
)

plt.plot(

    T_base[:, mid_x],

    y_cell
    /
    L,

    linewidth=2.2,

    label="Constant viscosity"
)

plt.plot(

    T[:, mid_x],

    y_cell
    /
    L,

    "--",

    linewidth=2.2,

    label=r"Variable $\mu(T)$"
)

plt.xlabel(
    "Temperature [K]"
)

plt.ylabel(
    r"$y/L$"
)

plt.title(
    "Temperature Effect of Variable Viscosity"
)

plt.grid()

plt.legend()

plt.tight_layout()

plt.savefig(
    "Objective3b_Temperature_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Local Nusselt

plt.figure(
    figsize=(8, 5)
)

plt.plot(

    x_cell
    /
    L,

    Nu_base_local,

    linewidth=2.2,

    label="Constant viscosity"
)

plt.plot(

    x_cell
    /
    L,

    Nu_variable_local,

    "--",

    linewidth=2.2,

    label=r"Variable $\mu(T)$"
)

plt.xlabel(
    r"$x/L$"
)

plt.ylabel(
    r"$Nu_x$"
)

plt.title(
    "Effect of Temperature-Dependent Viscosity on Heat Transfer"
)

plt.grid()

plt.legend()

plt.tight_layout()

plt.savefig(
    "Objective3b_Nusselt_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# Viscosity field

X, Y = np.meshgrid(
    x_cell / L,
    y_cell / L
)

plt.figure(
    figsize=(7, 6)
)

contour = plt.contourf(

    X,
    Y,

    mu_final * 1000.0,

    levels=30
)

plt.colorbar(
    contour,
    label=r"$\mu$ [mPa s]"
)

plt.xlabel(
    r"$x/L$"
)

plt.ylabel(
    r"$y/L$"
)

plt.title(
    "Temperature-Dependent Viscosity Field"
)

plt.axis(
    "equal"
)

plt.tight_layout()

plt.savefig(
    "Objective3b_Viscosity_Field.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ============================================================
# 20. FINAL MESSAGE
# ============================================================

print()
print("Files created:")

print(
    "Objective3b_Results.csv"
)

print(
    "Objective3b_Solution.npz"
)

print(
    "Objective3b_mu_vs_T.png"
)

print(
    "Objective3b_u_Comparison.png"
)

print(
    "Objective3b_Temperature_Comparison.png"
)

print(
    "Objective3b_Nusselt_Comparison.png"
)

print(
    "Objective3b_Viscosity_Field.png"
)
