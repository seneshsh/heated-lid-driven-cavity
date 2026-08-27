# -*- coding: utf-8 -*-
"""
Created on Sun Aug 23 02:36:56 2026

@author: HP
"""

# -*- coding: utf-8 -*-

"""
Study Project
Objective 1(b): Passive Temperature Transport

2D Heated Lid-Driven Cavity
Re = 400
Pr = 0.71

This script:

1. Loads the validated 129 x 129 staggered-grid flow field.
2. Keeps the velocity field fixed.
3. Solves passive temperature transport.
4. Uses:
       Bottom wall : T = 350 K
       Top wall    : T = 300 K
       Left wall   : adiabatic
       Right wall  : adiabatic
5. Calculates local and average Nusselt numbers.
6. Saves all important plots and CSV files.

Temperature is passive:

    velocity --> temperature

but

    temperature --X--> velocity
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import os
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# 2. USER SETTINGS
# ============================================================

FLOW_FILE = "Re400_staggered_129x129_flow.npz"

Re = 400.0
Pr = 0.71

T_bottom = 350.0       # K
T_top = 300.0          # K

# Temperature convergence criterion
temperature_tol = 1.0e-6     # K

# Do not stop too early
min_steps = 1000

# Maximum allowed temperature iterations
max_steps = 200000

# Print progress every N iterations
print_interval = 2000

# Safety factor for explicit temperature time step
time_safety = 0.80


# ============================================================
# 3. LOAD VALIDATED HYDRODYNAMIC SOLUTION
# ============================================================

if not os.path.exists(FLOW_FILE):

    raise FileNotFoundError(

        f"\nCould not find '{FLOW_FILE}'.\n"
        "Place this Python script in the same folder as the "
        "validated 129x129 flow-field file."

    )


data = np.load(
    FLOW_FILE
)


# ------------------------------------------------------------
# Load staggered velocity components
# ------------------------------------------------------------

u = data[
    "u_staggered"
]

v = data[
    "v_staggered"
]


# ------------------------------------------------------------
# Cell-centre coordinates
# ------------------------------------------------------------

x_cell = data[
    "x_cell"
]

y_cell = data[
    "y_cell"
]


# ------------------------------------------------------------
# Physical parameters from validated flow
# ------------------------------------------------------------

U_lid = float(
    data["U_lid"]
)

L = float(
    data["L"]
)

nu = float(
    data["nu"]
)


# ------------------------------------------------------------
# Grid size
# ------------------------------------------------------------

nx = len(
    x_cell
)

ny = len(
    y_cell
)


dx = L / nx
dy = L / ny


# ------------------------------------------------------------
# Check loaded Reynolds number
# ------------------------------------------------------------

loaded_Re = (

    U_lid
    *
    L
    /
    nu

)


print(
    "==================================================="
)

print(
    "PASSIVE TEMPERATURE TRANSPORT"
)

print(
    "==================================================="
)

print(
    f"Loaded flow file       : {FLOW_FILE}"
)

print(
    f"Grid                   : {nx} x {ny}"
)

print(
    f"U_lid                  : {U_lid:.6f} m/s"
)

print(
    f"L                      : {L:.6f} m"
)

print(
    f"nu                     : {nu:.6e} m^2/s"
)

print(
    f"Loaded Reynolds number : {loaded_Re:.6f}"
)

print(
    f"Prandtl number         : {Pr:.6f}"
)


if nx != 129 or ny != 129:

    print(
        "\nWARNING:"
    )

    print(
        f"The loaded grid is {nx} x {ny}, "
        "not 129 x 129."
    )


# ============================================================
# 4. THERMAL DIFFUSIVITY
# ============================================================

# Pr = nu / alpha
#
# Therefore:
#
# alpha = nu / Pr

alpha = (

    nu
    /
    Pr

)


print(
    f"alpha = nu / Pr        : {alpha:.6e} m^2/s"
)


# ============================================================
# 5. EXTRACT PHYSICAL FACE VELOCITIES
# ============================================================

"""
Validated staggered arrangement:

u:
stored on vertical cell faces

v:
stored on horizontal cell faces

Temperature:
stored at pressure-cell centres
"""


# ------------------------------------------------------------
# Vertical faces
#
# Shape:
#
# ny x (nx+1)
# ------------------------------------------------------------

u_face = (

    u[
        1:ny + 1,
        0:nx + 1
    ].copy()

)


# ------------------------------------------------------------
# Horizontal faces
#
# Shape:
#
# (ny+1) x nx
# ------------------------------------------------------------

v_face = (

    v[
        0:ny + 1,
        1:nx + 1
    ].copy()

)


# ============================================================
# 6. CHECK CONTINUITY OF LOADED FLOW
# ============================================================

divergence = (

    (

        u_face[:, 1:]

        -

        u_face[:, :-1]

    ) / dx

    +

    (

        v_face[1:, :]

        -

        v_face[:-1, :]

    ) / dy

)


continuity_L2 = (

    np.sqrt(

        np.mean(
            divergence**2
        )

    )

    *
    L
    /
    U_lid

)


continuity_Linf = (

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


print(
    f"Flow continuity L2     : {continuity_L2:.6e}"
)

print(
    f"Flow continuity L-inf  : {continuity_Linf:.6e}"
)


# ============================================================
# 7. AUTOMATICALLY SELECT STABLE TEMPERATURE TIME STEP
# ============================================================

u_max = np.max(
    np.abs(
        u_face
    )
)


v_max = np.max(
    np.abs(
        v_face
    )
)


"""
Conservative explicit stability estimate:

dt * [

    |u|max / dx

    +

    |v|max / dy

    +

    2 alpha (
        1/dx^2
        +
        1/dy^2
    )

] < safety
"""


stability_rate = (

    u_max / dx

    +

    v_max / dy

    +

    2.0
    *
    alpha
    *
    (

        1.0 / dx**2

        +

        1.0 / dy**2

    )

)


dt_T = (

    time_safety
    /
    stability_rate

)


# ------------------------------------------------------------
# Diagnostic stability numbers
# ------------------------------------------------------------

CFL_x = (

    u_max
    *
    dt_T
    /
    dx

)


CFL_y = (

    v_max
    *
    dt_T
    /
    dy

)


diffusion_number = (

    alpha
    *
    dt_T
    *
    (

        1.0 / dx**2

        +

        1.0 / dy**2

    )

)


print(
    f"Temperature dt         : {dt_T:.6e} s"
)

print(
    f"Thermal CFL_x          : {CFL_x:.6e}"
)

print(
    f"Thermal CFL_y          : {CFL_y:.6e}"
)

print(
    f"Thermal diffusion no.  : {diffusion_number:.6e}"
)

print(
    "===================================================\n"
)


# ============================================================
# 8. INITIAL TEMPERATURE FIELD
# ============================================================

"""
Use a linear conduction profile as the initial field.

At y = 0:

T = 350 K

At y = L:

T = 300 K

This is a better initial condition than setting the whole cavity
to one uniform temperature.
"""


T = np.zeros(

    (
        ny,
        nx
    )

)


for j in range(
        ny
):

    T[
        j,
        :
    ] = (

        T_bottom

        +

        (

            T_top
            -
            T_bottom

        )

        *

        (
            y_cell[j]
            /
            L
        )

    )


# ============================================================
# 9. TEMPERATURE GHOST CELLS
# ============================================================

def make_temperature_ghosts(
        T):


    """
    Temperature boundary conditions:

    Bottom:
        T = T_bottom

    Top:
        T = T_top

    Left:
        dT/dx = 0

    Right:
        dT/dx = 0
    """


    Tg = np.zeros(

        (

            T.shape[0] + 2,

            T.shape[1] + 2

        )

    )


    # --------------------------------------------------------
    # Interior temperature
    # --------------------------------------------------------

    Tg[
        1:-1,
        1:-1
    ] = T


    # --------------------------------------------------------
    # LEFT WALL
    #
    # Adiabatic:
    #
    # dT/dx = 0
    #
    # Therefore ghost = neighbouring cell
    # --------------------------------------------------------

    Tg[
        1:-1,
        0
    ] = T[
        :,
        0
    ]


    # --------------------------------------------------------
    # RIGHT WALL
    # --------------------------------------------------------

    Tg[
        1:-1,
        -1
    ] = T[
        :,
        -1
    ]


    # --------------------------------------------------------
    # BOTTOM WALL
    #
    # Fixed temperature:
    #
    # T_wall = T_bottom
    #
    # Wall lies halfway between ghost and first cell centre.
    #
    # Therefore:
    #
    # T_ghost = 2*T_wall - T_inside
    # --------------------------------------------------------

    Tg[
        0,
        1:-1
    ] = (

        2.0
        *
        T_bottom

        -

        T[
            0,
            :
        ]

    )


    # --------------------------------------------------------
    # TOP WALL
    # --------------------------------------------------------

    Tg[
        -1,
        1:-1
    ] = (

        2.0
        *
        T_top

        -

        T[
            -1,
            :
        ]

    )


    # --------------------------------------------------------
    # Corners
    # --------------------------------------------------------

    Tg[
        0,
        0
    ] = Tg[
        0,
        1
    ]


    Tg[
        0,
        -1
    ] = Tg[
        0,
        -2
    ]


    Tg[
        -1,
        0
    ] = Tg[
        -1,
        1
    ]


    Tg[
        -1,
        -1
    ] = Tg[
        -1,
        -2
    ]


    return Tg


# ============================================================
# 10. CONVERGENCE STORAGE
# ============================================================

temperature_change_history = []

thermal_residual_history = []


# ============================================================
# 11. TIMER
# ============================================================

start_time = time.perf_counter()


temperature_converged = False


# ============================================================
# 12. TEMPERATURE SOLUTION LOOP
# ============================================================

for n in range(
        max_steps):


    # --------------------------------------------------------
    # Previous temperature field
    # --------------------------------------------------------

    T_old = T.copy()


    # ========================================================
    # 12.1 TEMPERATURE ON VERTICAL FACES
    #
    # FIRST-ORDER UPWIND
    # ========================================================

    T_xface = np.zeros(

        (
            ny,
            nx + 1
        )

    )


    # --------------------------------------------------------
    # Interior vertical faces
    # --------------------------------------------------------

    T_xface[
        :,
        1:nx
    ] = np.where(

        u_face[
            :,
            1:nx
        ] >= 0.0,

        # Flow from left to right
        T_old[
            :,
            0:nx - 1
        ],

        # Flow from right to left
        T_old[
            :,
            1:nx
        ]

    )


    # --------------------------------------------------------
    # Wall-face values
    #
    # Normal velocity at side walls is zero,
    # therefore convective flux is zero.
    # --------------------------------------------------------

    T_xface[
        :,
        0
    ] = T_old[
        :,
        0
    ]


    T_xface[
        :,
        nx
    ] = T_old[
        :,
        -1
    ]


    # --------------------------------------------------------
    # x-direction convective flux
    # --------------------------------------------------------

    convective_flux_x = (

        u_face

        *

        T_xface

    )


    # ========================================================
    # 12.2 TEMPERATURE ON HORIZONTAL FACES
    #
    # FIRST-ORDER UPWIND
    # ========================================================

    T_yface = np.zeros(

        (
            ny + 1,
            nx
        )

    )


    # --------------------------------------------------------
    # Interior horizontal faces
    # --------------------------------------------------------

    T_yface[
        1:ny,
        :
    ] = np.where(

        v_face[
            1:ny,
            :
        ] >= 0.0,

        # Upward velocity:
        # use temperature below face
        T_old[
            0:ny - 1,
            :
        ],

        # Downward velocity:
        # use temperature above face
        T_old[
            1:ny,
            :
        ]

    )


    # --------------------------------------------------------
    # Bottom and top faces
    #
    # Normal velocity = 0
    # --------------------------------------------------------

    T_yface[
        0,
        :
    ] = T_bottom


    T_yface[
        ny,
        :
    ] = T_top


    # --------------------------------------------------------
    # y-direction convective flux
    # --------------------------------------------------------

    convective_flux_y = (

        v_face

        *

        T_yface

    )


    # ========================================================
    # 12.3 CONSERVATIVE ADVECTION TERM
    # ========================================================

    advection = (

        (

            convective_flux_x[
                :,
                1:
            ]

            -

            convective_flux_x[
                :,
                :-1
            ]

        ) / dx

        +

        (

            convective_flux_y[
                1:,
                :
            ]

            -

            convective_flux_y[
                :-1,
                :
            ]

        ) / dy

    )


    # ========================================================
    # 12.4 TEMPERATURE DIFFUSION
    # ========================================================

    Tg = make_temperature_ghosts(
        T_old
    )


    laplacian_T = (

        (

            Tg[
                1:-1,
                2:
            ]

            -

            2.0
            *
            T_old

            +

            Tg[
                1:-1,
                :-2
            ]

        ) / dx**2

        +

        (

            Tg[
                2:,
                1:-1
            ]

            -

            2.0
            *
            T_old

            +

            Tg[
                :-2,
                1:-1
            ]

        ) / dy**2

    )


    # ========================================================
    # 12.5 TEMPERATURE TRANSPORT EQUATION
    #
    # dT/dt
    #
    # +
    #
    # div(uT)
    #
    # =
    #
    # alpha * Laplacian(T)
    # ========================================================

    dTdt = (

        -advection

        +

        alpha
        *
        laplacian_T

    )


    # --------------------------------------------------------
    # Explicit Euler update
    # --------------------------------------------------------

    T = (

        T_old

        +

        dt_T
        *
        dTdt

    )


    # ========================================================
    # 12.6 NUMERICAL FAILURE CHECK
    # ========================================================

    if not np.all(

        np.isfinite(
            T
        )

    ):

        raise RuntimeError(

            f"Temperature solution became unstable "
            f"at step {n}."

        )


    # ========================================================
    # 12.7 TEMPERATURE CHANGE
    # ========================================================

    temperature_change = np.max(

        np.abs(

            T

            -

            T_old

        )

    )


    # ========================================================
    # 12.8 THERMAL EQUATION RESIDUAL
    # ========================================================

    thermal_residual = np.sqrt(

        np.mean(

            dTdt**2

        )

    )


    temperature_change_history.append(

        temperature_change

    )


    thermal_residual_history.append(

        thermal_residual

    )


    # ========================================================
    # 12.9 PRINT PROGRESS
    # ========================================================

    if n % print_interval == 0:

        print(

            f"Step {n:7d} | "

            f"max dT = "
            f"{temperature_change:.3e} K | "

            f"R_T = "
            f"{thermal_residual:.3e} K/s"

        )


    # ========================================================
    # 12.10 STEADY-STATE CHECK
    # ========================================================

    if (

        n >= min_steps

        and

        temperature_change
        <
        temperature_tol

    ):

        temperature_converged = True


        print(
            "\nTemperature solution converged."
        )


        print(
            f"Converged at step = {n}"
        )


        break


# ============================================================
# 13. END TIMER
# ============================================================

elapsed_time = (

    time.perf_counter()

    -

    start_time

)


steps_executed = (

    n + 1

)


physical_pseudo_time = (

    steps_executed

    *

    dt_T

)


# ============================================================
# 14. FINAL THERMAL SUMMARY
# ============================================================

print(
    "\n==================================================="
)

print(
    "THERMAL SOLUTION SUMMARY"
)

print(
    "==================================================="
)


print(
    f"Re                     : {loaded_Re:.6f}"
)

print(
    f"Pr                     : {Pr:.6f}"
)

print(
    f"Grid                   : {nx} x {ny}"
)

print(
    f"T_bottom               : {T_bottom:.6f} K"
)

print(
    f"T_top                  : {T_top:.6f} K"
)

print(
    f"alpha                  : {alpha:.6e} m^2/s"
)

print(
    f"Temperature dt         : {dt_T:.6e} s"
)

print(
    f"Steps executed         : {steps_executed}"
)

print(
    f"Pseudo physical time   : "
    f"{physical_pseudo_time:.6f} s"
)

print(
    f"Final max dT           : "
    f"{temperature_change:.6e} K"
)

print(
    f"Final thermal residual : "
    f"{thermal_residual:.6e} K/s"
)

print(
    f"Execution time         : "
    f"{elapsed_time:.2f} s"
)


if temperature_converged:

    print(
        "Status                 : CONVERGED"
    )

else:

    print(
        "Status                 : MAX STEPS"
    )


print(
    "==================================================="
)


# ============================================================
# 15. DIMENSIONLESS TEMPERATURE
# ============================================================

Delta_T = (

    T_bottom

    -

    T_top

)


theta = (

    (

        T

        -

        T_top

    )

    /

    Delta_T

)


# ============================================================
# 16. LOCAL NUSSELT NUMBER AT BOTTOM WALL
# ============================================================

"""
Definition:

Nu_x =

    - L / (T_hot - T_cold)

      * dT/dy |_bottom


The first cell centre lies dy/2 above the wall.

Therefore:

dT/dy |_wall

approximately equals

(T_first_cell - T_bottom)/(dy/2)
"""


dTdy_bottom = (

    T[
        0,
        :
    ]

    -

    T_bottom

) / (

    0.5
    *
    dy

)


Nu_local = (

    -L

    /

    Delta_T

    *

    dTdy_bottom

)


# ============================================================
# 17. AVERAGE NUSSELT NUMBER
# ============================================================

# Uniform wall-face spacing:
#
# area-weighted average = arithmetic mean

Nu_average = np.mean(

    Nu_local

)


print()

print(
    "==================================================="
)

print(
    "NUSSELT NUMBER"
)

print(
    "==================================================="
)

print(
    f"Average Nu (bottom)    : "
    f"{Nu_average:.6f}"
)

print(
    f"Minimum local Nu       : "
    f"{np.min(Nu_local):.6f}"
)

print(
    f"Maximum local Nu       : "
    f"{np.max(Nu_local):.6f}"
)

print(
    "==================================================="
)


# ============================================================
# 18. MESH FOR PLOTTING
# ============================================================

X, Y = np.meshgrid(

    x_cell / L,

    y_cell / L

)


# ============================================================
# 19. TEMPERATURE FIELD
# ============================================================

plt.figure(

    figsize=(7, 6)

)


temperature_plot = plt.contourf(

    X,

    Y,

    T,

    levels=30

)


plt.colorbar(

    temperature_plot,

    label="Temperature [K]"

)


plt.xlabel(

    r"$x/L$"

)


plt.ylabel(

    r"$y/L$"

)


plt.title(

    r"Temperature Field, "
    r"$Re=400$, $Pr=0.71$"

)


plt.axis(

    "equal"

)


plt.tight_layout()


plt.savefig(

    "Temperature_Field_Re400_Pr071_129x129.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 20. DIMENSIONLESS TEMPERATURE ISOTHERMS
# ============================================================

plt.figure(

    figsize=(7, 6)

)


isotherms = plt.contour(

    X,

    Y,

    theta,

    levels=np.linspace(

        0.0,

        1.0,

        11

    )

)


plt.clabel(

    isotherms,

    inline=True,

    fontsize=8

)


plt.xlabel(

    r"$x/L$"

)


plt.ylabel(

    r"$y/L$"

)


plt.title(

    r"Dimensionless Temperature Isotherms, "
    r"$Re=400$, $Pr=0.71$"

)


plt.axis(

    "equal"

)


plt.tight_layout()


plt.savefig(

    "Temperature_Isotherms_Re400_Pr071_129x129.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 21. VERTICAL CENTRELINE TEMPERATURE
# ============================================================

mid_x = np.argmin(

    np.abs(

        x_cell

        -

        0.5
        *
        L

    )

)


temperature_y = np.concatenate(

    (

        [0.0],

        y_cell / L,

        [1.0]

    )

)


temperature_centreline = np.concatenate(

    (

        [T_bottom],

        T[
            :,
            mid_x
        ],

        [T_top]

    )

)


theta_centreline = (

    (

        temperature_centreline

        -

        T_top

    )

    /

    Delta_T

)


plt.figure(

    figsize=(7, 6)

)


plt.plot(

    theta_centreline,

    temperature_y,

    linewidth=2.5

)


plt.xlabel(

    r"$\theta=(T-T_c)/(T_h-T_c)$"

)


plt.ylabel(

    r"$y/L$"

)


plt.title(

    r"Vertical Centreline Temperature, "
    r"$Re=400$, $Pr=0.71$"

)


plt.grid()


plt.tight_layout()


plt.savefig(

    "Temperature_Centreline_Re400_Pr071_129x129.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 22. LOCAL NUSSELT NUMBER PLOT
# ============================================================

plt.figure(

    figsize=(8, 5)

)


plt.plot(

    x_cell / L,

    Nu_local,

    linewidth=2.5,

    label="Python CFD"

)


plt.xlabel(

    r"$x/L$"

)


plt.ylabel(

    r"$Nu_x$"

)


plt.title(

    r"Local Bottom-Wall Nusselt Number, "
    r"$Re=400$, $Pr=0.71$"

)


plt.grid()


plt.legend()


plt.tight_layout()


plt.savefig(

    "Local_Nusselt_Re400_Pr071_129x129.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 23. TEMPERATURE CONVERGENCE HISTORY
# ============================================================

plt.figure(

    figsize=(8, 5)

)


plt.semilogy(

    temperature_change_history,

    linewidth=2.0

)


plt.xlabel(

    "Temperature iteration"

)


plt.ylabel(

    r"Maximum $|T^{n+1}-T^n|$ [K]"

)


plt.title(

    r"Temperature Convergence, "
    r"$Re=400$, $Pr=0.71$"

)


plt.grid()


plt.tight_layout()


plt.savefig(

    "Temperature_Convergence_Re400_Pr071_129x129.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 24. SAVE LOCAL NUSSELT DATA
# ============================================================

nusselt_table = pd.DataFrame(

    {

        "x_over_L":
            x_cell / L,

        "Nu_local":
            Nu_local

    }

)


nusselt_table.to_csv(

    "Python_Local_Nusselt_Re400_Pr071_129x129.csv",

    index=False

)


# ============================================================
# 25. SAVE CENTRELINE TEMPERATURE
# ============================================================

temperature_table = pd.DataFrame(

    {

        "y_over_L":
            temperature_y,

        "Temperature_K":
            temperature_centreline,

        "theta":
            theta_centreline

    }

)


temperature_table.to_csv(

    "Python_Temperature_Centreline_Re400_Pr071_129x129.csv",

    index=False

)


# ============================================================
# 26. SAVE THERMAL SUMMARY
# ============================================================

summary_table = pd.DataFrame(

    [

        {

            "Re":
                loaded_Re,

            "Pr":
                Pr,

            "Grid":
                f"{nx}x{ny}",

            "nu_m2_s":
                nu,

            "alpha_m2_s":
                alpha,

            "T_bottom_K":
                T_bottom,

            "T_top_K":
                T_top,

            "dt_temperature_s":
                dt_T,

            "steps":
                steps_executed,

            "max_dT_K":
                temperature_change,

            "thermal_residual_K_s":
                thermal_residual,

            "Nu_average_bottom":
                Nu_average,

            "Nu_min_bottom":
                np.min(
                    Nu_local
                ),

            "Nu_max_bottom":
                np.max(
                    Nu_local
                ),

            "continuity_L2_flow":
                continuity_L2,

            "continuity_Linf_flow":
                continuity_Linf,

            "status":

                (
                    "CONVERGED"

                    if temperature_converged

                    else "MAX STEPS"
                )

        }

    ]

)


summary_table.to_csv(

    "Thermal_Summary_Re400_Pr071_129x129.csv",

    index=False

)


# ============================================================
# 27. SAVE COMPLETE THERMAL FIELD
# ============================================================

np.savez(

    "Re400_Pr071_129x129_passive_temperature.npz",

    T=T,

    theta=theta,

    x_cell=x_cell,

    y_cell=y_cell,

    Nu_local=Nu_local,

    Nu_average=Nu_average,

    Re=loaded_Re,

    Pr=Pr,

    nu=nu,

    alpha=alpha,

    T_bottom=T_bottom,

    T_top=T_top,

    dt_temperature=dt_T

)


# ============================================================
# 28. FINAL FILE LIST
# ============================================================

print()

print(
    "==================================================="
)

print(
    "FILES SAVED"
)

print(
    "==================================================="
)


print(
    "Temperature_Field_Re400_Pr071_129x129.png"
)

print(
    "Temperature_Isotherms_Re400_Pr071_129x129.png"
)

print(
    "Temperature_Centreline_Re400_Pr071_129x129.png"
)

print(
    "Local_Nusselt_Re400_Pr071_129x129.png"
)

print(
    "Temperature_Convergence_Re400_Pr071_129x129.png"
)

print(
    "Python_Local_Nusselt_Re400_Pr071_129x129.csv"
)

print(
    "Python_Temperature_Centreline_Re400_Pr071_129x129.csv"
)

print(
    "Thermal_Summary_Re400_Pr071_129x129.csv"
)

print(
    "Re400_Pr071_129x129_passive_temperature.npz"
)

print(
    "==================================================="
)