# -*- coding: utf-8 -*-
"""
Created on Mon Aug 24 03:40:49 2026

@author: HP
"""

# -*- coding: utf-8 -*-

"""
Study Project
Objective 3(a)

Temperature-dependent thermal conductivity k(T)
and specific heat capacity cp(T)

Fixed hydrodynamic solution:
    Re = 400
    Grid = 129 x 129
    U_lid = 1.0 m/s
    L = 0.1 m

Thermal BCs:
    Bottom = 350 K
    Top    = 300 K
    Left/right = adiabatic

Working fluid:
    50 vol.% ethylene glycol / water mixture

Two cases:
    1. Constant k and cp at T_ref = 325 K
    2. Variable k(T) and cp(T)

Density remains constant.
Velocity remains fixed.
Viscosity is NOT temperature dependent yet.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time


# ============================================================
# 1. SETTINGS
# ============================================================

FLOW_FILE = "Re400_staggered_129x129_flow.npz"

T_bottom = 350.0
T_top = 300.0

Delta_T = T_bottom - T_top

rho = 1057.87

temperature_tol = 1.0e-6
max_steps = 2000000

time_safety = 0.80


# ============================================================
# 2. PROPERTY DATA
#
# 50 vol.% ethylene glycol / water
# ============================================================

T_property = np.array([
    300.0,
    310.0,
    320.0,
    330.0,
    340.0,
    350.0
])


k_property = np.array([
    0.38436,
    0.39146,
    0.39713,
    0.40213,
    0.40677,
    0.40985
])


cp_property = np.array([
    3310.15,
    3348.82,
    3387.30,
    3425.70,
    3464.18,
    3502.98
])


# ============================================================
# 3. PROPERTY FUNCTIONS
# ============================================================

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
# 4. REFERENCE PROPERTIES AT 325 K
# ============================================================

T_reference = 0.5 * (
    T_bottom + T_top
)


k_reference = float(
    k_of_T(T_reference)
)


cp_reference = float(
    cp_of_T(T_reference)
)


alpha_reference = (
    k_reference
    /
    (
        rho
        *
        cp_reference
    )
)


# ============================================================
# 5. LOAD VALIDATED STAGGERED FLOW
# ============================================================

flow = np.load(
    FLOW_FILE
)


u = flow["u_staggered"]

v = flow["v_staggered"]

x_cell = flow["x_cell"]

y_cell = flow["y_cell"]

U_lid = float(
    flow["U_lid"]
)

L = float(
    flow["L"]
)

nu = float(
    flow["nu"]
)


nx = len(x_cell)

ny = len(y_cell)


dx = L / nx

dy = L / ny


Re = U_lid * L / nu


# ============================================================
# 6. EXTRACT FACE VELOCITIES
# ============================================================

u_face = u[
    1:ny + 1,
    0:nx + 1
].copy()


v_face = v[
    0:ny + 1,
    1:nx + 1
].copy()


# ============================================================
# 7. BASIC INFORMATION
# ============================================================

Pr_reference = (
    nu
    /
    alpha_reference
)


print()
print("===================================================")
print("OBJECTIVE 3(a)")
print("===================================================")

print(
    f"Grid                   : {nx} x {ny}"
)

print(
    f"Re                     : {Re:.3f}"
)

print(
    f"Reference temperature  : {T_reference:.2f} K"
)

print(
    f"Density                : {rho:.2f} kg/m^3"
)

print(
    f"k reference            : {k_reference:.6f} W/(m K)"
)

print(
    f"cp reference           : {cp_reference:.2f} J/(kg K)"
)

print(
    f"alpha reference        : {alpha_reference:.6e} m^2/s"
)

print(
    f"Effective Pr reference : {Pr_reference:.2f}"
)

print("===================================================")


# ============================================================
# 8. SAVE PROPERTY TABLE
# ============================================================

alpha_property = (
    k_property
    /
    (
        rho
        *
        cp_property
    )
)


property_table = pd.DataFrame({

    "Temperature_K":
        T_property,

    "k_W_mK":
        k_property,

    "cp_J_kgK":
        cp_property,

    "alpha_m2_s":
        alpha_property
})


property_table.to_csv(
    "Objective3a_Property_Data.csv",
    index=False
)


# ============================================================
# 9. INITIAL TEMPERATURE FIELD
#
# Linear profile between hot and cold walls
# ============================================================

def initial_temperature():

    T = np.zeros(
        (ny, nx)
    )

    for j in range(ny):

        T[j, :] = (

            T_bottom

            +

            (
                T_top
                -
                T_bottom
            )

            *
            y_cell[j]
            /
            L
        )

    return T


# ============================================================
# 10. UPWIND CONVECTIVE FLUX
#
# Same treatment as validated thermal solver
# ============================================================

def calculate_advection(T):


    # --------------------------------------------------------
    # X faces
    # --------------------------------------------------------

    T_xface = np.zeros(
        (ny, nx + 1)
    )


    T_xface[:, 1:nx] = np.where(

        u_face[:, 1:nx] >= 0.0,

        T[:, 0:nx - 1],

        T[:, 1:nx]
    )


    # Adiabatic side boundaries

    T_xface[:, 0] = T[:, 0]

    T_xface[:, nx] = T[:, -1]


    flux_x = (
        u_face
        *
        T_xface
    )


    # --------------------------------------------------------
    # Y faces
    # --------------------------------------------------------

    T_yface = np.zeros(
        (ny + 1, nx)
    )


    T_yface[1:ny, :] = np.where(

        v_face[1:ny, :] >= 0.0,

        T[0:ny - 1, :],

        T[1:ny, :]
    )


    T_yface[0, :] = T_bottom

    T_yface[ny, :] = T_top


    flux_y = (
        v_face
        *
        T_yface
    )


    advection = (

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


    return advection


# ============================================================
# 11. CONSTANT-CONDUCTIVITY DIFFUSION
# ============================================================

def constant_conduction(T):


    Fx = np.zeros(
        (ny, nx + 1)
    )


    Fy = np.zeros(
        (ny + 1, nx)
    )


    # Interior x faces

    Fx[:, 1:nx] = (

        k_reference

        *

        (
            T[:, 1:]
            -
            T[:, :-1]
        )

        /
        dx
    )


    # Left/right walls are adiabatic

    Fx[:, 0] = 0.0

    Fx[:, nx] = 0.0


    # Interior y faces

    Fy[1:ny, :] = (

        k_reference

        *

        (
            T[1:, :]
            -
            T[:-1, :]
        )

        /
        dy
    )


    # Bottom fixed-temperature wall

    Fy[0, :] = (

        k_reference

        *

        (
            T[0, :]
            -
            T_bottom
        )

        /
        (0.5 * dy)
    )


    # Top fixed-temperature wall

    Fy[ny, :] = (

        k_reference

        *

        (
            T_top
            -
            T[-1, :]
        )

        /
        (0.5 * dy)
    )


    div_k_grad_T = (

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


    return div_k_grad_T


# ============================================================
# 12. VARIABLE-CONDUCTIVITY DIFFUSION
#
# div(k(T) grad(T))
# ============================================================

def variable_conduction(T):


    k_cell = k_of_T(T)


    Fx = np.zeros(
        (ny, nx + 1)
    )


    Fy = np.zeros(
        (ny + 1, nx)
    )


    # --------------------------------------------------------
    # Interior x faces
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Interior y faces
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Bottom wall
    # --------------------------------------------------------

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


    # --------------------------------------------------------
    # Top wall
    # --------------------------------------------------------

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


    div_k_grad_T = (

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


    return div_k_grad_T


# ============================================================
# 13. CALCULATE STABLE DT
# ============================================================

def calculate_dt(alpha_max):


    u_max = np.max(
        np.abs(u_face)
    )


    v_max = np.max(
        np.abs(v_face)
    )


    stability_rate = (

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
        time_safety
        /
        stability_rate
    )


# ============================================================
# 14. GENERAL TEMPERATURE SOLVER
# ============================================================

def solve_temperature(variable=False):


    if variable:

        case_name = "Variable k(T), cp(T)"

        alpha_max = np.max(
            alpha_property
        )

    else:

        case_name = "Constant properties"

        alpha_max = alpha_reference


    dt = calculate_dt(
        alpha_max
    )


    print()
    print("===================================================")

    print(
        f"RUNNING: {case_name}"
    )

    print("===================================================")

    print(
        f"dt = {dt:.6e} s"
    )


    T = initial_temperature()


    converged = False

    start_clock = time.perf_counter()


    for n in range(max_steps):


        T_old = T.copy()


        # ----------------------------------------------------
        # Convection
        # ----------------------------------------------------

        advection = calculate_advection(
            T_old
        )


        # ----------------------------------------------------
        # Properties and conduction
        # ----------------------------------------------------

        if variable:


            cp_cell = cp_of_T(
                T_old
            )


            conduction = variable_conduction(
                T_old
            )


        else:


            cp_cell = np.full(

                (ny, nx),

                cp_reference
            )


            conduction = constant_conduction(
                T_old
            )


        # ----------------------------------------------------
        # Energy equation
        #
        # rho cp(T) [dT/dt + div(uT)]
        #
        # =
        #
        # div(k grad T)
        # ----------------------------------------------------

        dTdt = (

            -advection

            +

            conduction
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

            dt
            *
            dTdt
        )


        # ----------------------------------------------------
        # Numerical checks
        # ----------------------------------------------------

        if not np.all(
            np.isfinite(T)
        ):

            raise RuntimeError(
                f"{case_name} became unstable."
            )


        max_dT = np.max(

            np.abs(
                T
                -
                T_old
            )
        )


        if n % 20000 == 0:

            print(

                f"Step {n:8d} | "

                f"max dT = {max_dT:.3e} K | "

                f"Tmin = {np.min(T):.3f} K | "

                f"Tmax = {np.max(T):.3f} K"
            )


        if (

            n >= 1000

            and

            max_dT
            <
            temperature_tol

        ):

            converged = True

            break


    execution_time = (

        time.perf_counter()

        -

        start_clock
    )


    pseudo_time = (
        (n + 1)
        *
        dt
    )


    print()
    print(
        f"Converged       : {converged}"
    )

    print(
        f"Steps           : {n + 1}"
    )

    print(
        f"Pseudo time     : {pseudo_time:.6f} s"
    )

    print(
        f"Final max dT    : {max_dT:.6e} K"
    )

    print(
        f"Execution time  : {execution_time:.2f} s"
    )


    return {

        "T":
            T,

        "converged":
            converged,

        "steps":
            n + 1,

        "dt":
            dt,

        "pseudo_time":
            pseudo_time,

        "max_dT":
            max_dT,

        "execution_time":
            execution_time
    }


# ============================================================
# 15. NUSSELT NUMBER
# ============================================================

def calculate_nusselt(
        T,
        variable=False):


    # Same wall gradient treatment used in validated
    # passive-temperature calculations

    dTdy_bottom = (

        T[0, :]

        -

        T_bottom

    ) / (

        0.5
        *
        dy
    )


    if variable:


        # Actual heat flux divided by reference conductivity

        k_bottom = float(
            k_of_T(T_bottom)
        )


        Nu_local = (

            -

            k_bottom
            /
            k_reference

            *

            L
            /
            Delta_T

            *

            dTdy_bottom
        )


    else:


        Nu_local = (

            -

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
# 16. RUN BOTH CASES
# ============================================================

constant_result = solve_temperature(
    variable=False
)


variable_result = solve_temperature(
    variable=True
)


# ============================================================
# 17. NUSSELT NUMBERS
# ============================================================

Nu_constant, Nu_avg_constant = calculate_nusselt(

    constant_result["T"],

    variable=False
)


Nu_variable, Nu_avg_variable = calculate_nusselt(

    variable_result["T"],

    variable=True
)


# ============================================================
# 18. DIFFERENCES
# ============================================================

temperature_difference = (

    variable_result["T"]

    -

    constant_result["T"]
)


max_temperature_difference = np.max(

    np.abs(
        temperature_difference
    )
)


Nu_difference_percent = (

    (
        Nu_avg_variable

        -

        Nu_avg_constant
    )

    /

    Nu_avg_constant

    *

    100.0
)


# ============================================================
# 19. FINAL RESULTS
# ============================================================

print()
print("===================================================")
print("OBJECTIVE 3(a) FINAL RESULTS")
print("===================================================")

print()
print("CONSTANT PROPERTIES")

print(
    f"Average Nu       = {Nu_avg_constant:.6f}"
)

print(
    f"Converged        = {constant_result['converged']}"
)


print()
print("VARIABLE k(T), cp(T)")

print(
    f"Average Nu       = {Nu_avg_variable:.6f}"
)

print(
    f"Converged        = {variable_result['converged']}"
)


print()
print("COMPARISON")

print(
    f"Nu change        = {Nu_difference_percent:.3f} %"
)

print(
    f"Max |Delta T|    = {max_temperature_difference:.6f} K"
)

print("===================================================")


# ============================================================
# 20. SAVE RESULTS
# ============================================================

summary = pd.DataFrame({

    "Case": [
        "Constant properties",
        "Variable k(T), cp(T)"
    ],

    "Average_Nu": [
        Nu_avg_constant,
        Nu_avg_variable
    ],

    "Steps": [
        constant_result["steps"],
        variable_result["steps"]
    ],

    "dt_s": [
        constant_result["dt"],
        variable_result["dt"]
    ],

    "Pseudo_Time_s": [
        constant_result["pseudo_time"],
        variable_result["pseudo_time"]
    ],

    "Final_max_dT_K": [
        constant_result["max_dT"],
        variable_result["max_dT"]
    ],

    "Converged": [
        constant_result["converged"],
        variable_result["converged"]
    ]
})


summary.to_csv(
    "Objective3a_Results.csv",
    index=False
)


np.savez(

    "Objective3a_Solutions.npz",

    T_constant=constant_result["T"],

    T_variable=variable_result["T"],

    Nu_constant=Nu_constant,

    Nu_variable=Nu_variable,

    x_cell=x_cell,

    y_cell=y_cell
)


# ============================================================
# 21. CENTRELINE TEMPERATURE
# ============================================================

mid_x = nx // 2


plt.figure(
    figsize=(7, 5)
)


plt.plot(

    constant_result["T"][:, mid_x],

    y_cell / L,

    linewidth=2.2,

    label="Constant properties"
)


plt.plot(

    variable_result["T"][:, mid_x],

    y_cell / L,

    "--",

    linewidth=2.2,

    label="Variable k(T), cp(T)"
)


plt.xlabel(
    "Temperature [K]"
)

plt.ylabel(
    r"$y/L$"
)

plt.title(
    r"Centreline Temperature Comparison, $Re=400$"
)

plt.grid()

plt.legend()

plt.tight_layout()


plt.savefig(
    "Objective3a_Temperature_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ============================================================
# 22. LOCAL NUSSELT NUMBER
# ============================================================

plt.figure(
    figsize=(8, 5)
)


plt.plot(

    x_cell / L,

    Nu_constant,

    linewidth=2.2,

    label="Constant properties"
)


plt.plot(

    x_cell / L,

    Nu_variable,

    "--",

    linewidth=2.2,

    label="Variable k(T), cp(T)"
)


plt.xlabel(
    r"$x/L$"
)

plt.ylabel(
    r"$Nu_x$"
)

plt.title(
    "Bottom-Wall Nusselt Number Comparison"
)

plt.grid()

plt.legend()

plt.tight_layout()


plt.savefig(
    "Objective3a_Nusselt_Comparison.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()


# ============================================================
# 23. TEMPERATURE DIFFERENCE FIELD
# ============================================================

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

    temperature_difference,

    levels=30
)


plt.colorbar(

    contour,

    label=r"$T_{variable}-T_{constant}$ [K]"
)


plt.xlabel(
    r"$x/L$"
)

plt.ylabel(
    r"$y/L$"
)

plt.title(
    "Effect of Temperature-Dependent Thermal Properties"
)

plt.axis(
    "equal"
)

plt.tight_layout()


plt.savefig(
    "Objective3a_Temperature_Difference.png",
    dpi=300,
    bbox_inches="tight"
)


plt.show()


print()
print("Files created:")

print("Objective3a_Property_Data.csv")

print("Objective3a_Results.csv")

print("Objective3a_Solutions.npz")

print("Objective3a_Temperature_Comparison.png")

print("Objective3a_Nusselt_Comparison.png")

print("Objective3a_Temperature_Difference.png")