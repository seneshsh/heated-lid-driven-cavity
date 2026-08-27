# -*- coding: utf-8 -*-
"""
Created on Mon Aug 24 01:41:51 2026

@author: HP
"""

# -*- coding: utf-8 -*-

"""
Study Project
Objective 2

Influence of Prandtl Number on Passive Temperature Transport

2D Heated Lid-Driven Cavity
Re = 400

Validated hydrodynamic field:
    129 x 129 staggered-grid solution

Prandtl numbers:
    0.10
    0.30
    0.71
    1.00
    3.00
    7.00

Thermal boundary conditions:
    Bottom wall : 350 K
    Top wall    : 300 K
    Left wall   : adiabatic
    Right wall  : adiabatic

For each Pr:
    alpha = nu / Pr

The velocity field is kept fixed.
Temperature is therefore a passive scalar.

Outputs:
- Average Nusselt number versus Pr
- Local Nusselt distributions
- Temperature fields for selected Pr
- Temperature centreline comparison
- CSV summary table
- Individual thermal solution files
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


# Prandtl numbers to investigate

Pr_values = [

    0.10,
    0.30,
    0.71,
    1.00,
    3.00,
    7.00

]


# Thermal boundary conditions

T_bottom = 350.0       # K

T_top = 300.0          # K


# Convergence

temperature_tol = 1.0e-6

min_steps = 1000

max_steps = 250000


# Print interval

print_interval = 5000


# Explicit time-step safety factor

time_safety = 0.80


# ============================================================
# 3. LOAD VALIDATED FLOW FIELD
# ============================================================

if not os.path.exists(FLOW_FILE):

    raise FileNotFoundError(

        f"\nCould not find '{FLOW_FILE}'.\n"
        "Place this script in the same folder as the "
        "validated 129x129 hydrodynamic solution."

    )


data = np.load(
    FLOW_FILE
)


u = data[
    "u_staggered"
]


v = data[
    "v_staggered"
]


x_cell = data[
    "x_cell"
]


y_cell = data[
    "y_cell"
]


U_lid = float(
    data["U_lid"]
)


L = float(
    data["L"]
)


nu = float(
    data["nu"]
)


nx = len(
    x_cell
)


ny = len(
    y_cell
)


dx = L / nx

dy = L / ny


Re = (

    U_lid
    *
    L
    /
    nu

)


# ============================================================
# 4. EXTRACT STAGGERED FACE VELOCITIES
# ============================================================

u_face = (

    u[
        1:ny + 1,
        0:nx + 1
    ].copy()

)


v_face = (

    v[
        0:ny + 1,
        1:nx + 1
    ].copy()

)


# ============================================================
# 5. CHECK LOADED VELOCITY FIELD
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
    "==================================================="
)

print(
    "OBJECTIVE 2 - PRANDTL NUMBER STUDY"
)

print(
    "==================================================="
)

print(
    f"Flow file              : {FLOW_FILE}"
)

print(
    f"Grid                   : {nx} x {ny}"
)

print(
    f"Re                     : {Re:.6f}"
)

print(
    f"nu                     : {nu:.6e} m^2/s"
)

print(
    f"Continuity L2          : {continuity_L2:.6e}"
)

print(
    f"Continuity L-inf       : {continuity_Linf:.6e}"
)

print(
    "===================================================\n"
)


# ============================================================
# 6. TEMPERATURE GHOST CELLS
# ============================================================

def make_temperature_ghosts(
        T):


    Tg = np.zeros(

        (

            T.shape[0] + 2,

            T.shape[1] + 2

        )

    )


    # Interior

    Tg[
        1:-1,
        1:-1
    ] = T


    # --------------------------------------------------------
    # Adiabatic side walls
    #
    # dT/dx = 0
    # --------------------------------------------------------

    Tg[
        1:-1,
        0
    ] = T[
        :,
        0
    ]


    Tg[
        1:-1,
        -1
    ] = T[
        :,
        -1
    ]


    # --------------------------------------------------------
    # Bottom wall:
    #
    # T = 350 K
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
    # Top wall:
    #
    # T = 300 K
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


    # Corners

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
# 7. SINGLE PRANDTL-NUMBER SOLVER
# ============================================================

def solve_temperature_for_Pr(
        Pr):


    # ========================================================
    # THERMAL DIFFUSIVITY
    # ========================================================

    alpha = (

        nu
        /
        Pr

    )


    # ========================================================
    # STABLE EXPLICIT TEMPERATURE TIME STEP
    # ========================================================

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


    print()
    print(
        "==================================================="
    )

    print(
        f"RUNNING Pr = {Pr:.2f}"
    )

    print(
        "==================================================="
    )

    print(
        f"alpha                  : {alpha:.6e} m^2/s"
    )

    print(
        f"dt_T                   : {dt_T:.6e} s"
    )

    print(
        f"CFL_x                  : {CFL_x:.6e}"
    )

    print(
        f"CFL_y                  : {CFL_y:.6e}"
    )

    print(
        f"Diffusion number       : {diffusion_number:.6e}"
    )


    # ========================================================
    # INITIAL TEMPERATURE FIELD
    #
    # Linear conduction profile
    # ========================================================

    T = np.zeros(

        (
            ny,
            nx
        )

    )


    for j in range(
            ny):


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


    # ========================================================
    # STORAGE
    # ========================================================

    temperature_change_history = []


    thermal_residual_history = []


    start_time = time.perf_counter()


    converged = False


    # ========================================================
    # TEMPERATURE ITERATION
    # ========================================================

    for n in range(
            max_steps):


        T_old = T.copy()


        # ====================================================
        # TEMPERATURE AT VERTICAL FACES
        #
        # First-order upwind
        # ====================================================

        T_xface = np.zeros(

            (
                ny,
                nx + 1
            )

        )


        T_xface[
            :,
            1:nx
        ] = np.where(

            u_face[
                :,
                1:nx
            ] >= 0.0,

            T_old[
                :,
                0:nx - 1
            ],

            T_old[
                :,
                1:nx
            ]

        )


        # Side boundaries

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


        convective_flux_x = (

            u_face

            *

            T_xface

        )


        # ====================================================
        # TEMPERATURE AT HORIZONTAL FACES
        #
        # First-order upwind
        # ====================================================

        T_yface = np.zeros(

            (
                ny + 1,
                nx
            )

        )


        T_yface[
            1:ny,
            :
        ] = np.where(

            v_face[
                1:ny,
                :
            ] >= 0.0,

            T_old[
                0:ny - 1,
                :
            ],

            T_old[
                1:ny,
                :
            ]

        )


        T_yface[
            0,
            :
        ] = T_bottom


        T_yface[
            ny,
            :
        ] = T_top


        convective_flux_y = (

            v_face

            *

            T_yface

        )


        # ====================================================
        # CONSERVATIVE ADVECTION
        # ====================================================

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


        # ====================================================
        # THERMAL DIFFUSION
        # ====================================================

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


        # ====================================================
        # TEMPERATURE EQUATION
        # ====================================================

        dTdt = (

            -advection

            +

            alpha
            *
            laplacian_T

        )


        T = (

            T_old

            +

            dt_T
            *
            dTdt

        )


        # ====================================================
        # STABILITY CHECK
        # ====================================================

        if not np.all(

            np.isfinite(
                T
            )

        ):

            raise RuntimeError(

                f"Temperature solution became unstable "
                f"for Pr = {Pr} at step {n}."

            )


        # ====================================================
        # CONVERGENCE
        # ====================================================

        temperature_change = np.max(

            np.abs(

                T

                -

                T_old

            )

        )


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


        if n % print_interval == 0:

            print(

                f"Step {n:7d} | "

                f"max dT = "
                f"{temperature_change:.3e} K | "

                f"R_T = "
                f"{thermal_residual:.3e} K/s"

            )


        if (

            n >= min_steps

            and

            temperature_change
            <
            temperature_tol

        ):


            converged = True


            print(

                f"Converged at step {n}"

            )


            break


    # ========================================================
    # EXECUTION INFORMATION
    # ========================================================

    elapsed_time = (

        time.perf_counter()

        -

        start_time

    )


    steps_executed = (

        n + 1

    )


    pseudo_time = (

        steps_executed

        *

        dt_T

    )


    # ========================================================
    # NUSSELT NUMBER
    # ========================================================

    Delta_T = (

        T_bottom

        -

        T_top

    )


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


    Nu_average = np.mean(

        Nu_local

    )


    Nu_min = np.min(

        Nu_local

    )


    Nu_max = np.max(

        Nu_local

    )


    # ========================================================
    # CENTRELINE TEMPERATURE
    # ========================================================

    mid_x = np.argmin(

        np.abs(

            x_cell

            -

            0.5
            *
            L

        )

    )


    centreline_T = np.concatenate(

        (

            [T_bottom],

            T[
                :,
                mid_x
            ],

            [T_top]

        )

    )


    centreline_y = np.concatenate(

        (

            [0.0],

            y_cell / L,

            [1.0]

        )

    )


    theta_centreline = (

        (

            centreline_T

            -

            T_top

        )

        /

        Delta_T

    )


    # ========================================================
    # SAVE INDIVIDUAL SOLUTION
    # ========================================================

    Pr_name = (

        str(
            Pr
        )

        .replace(
            ".",
            "p"
        )

    )


    np.savez(

        f"Objective2_Pr_{Pr_name}_Re400_129x129.npz",

        T=T,

        Nu_local=Nu_local,

        Nu_average=Nu_average,

        x_cell=x_cell,

        y_cell=y_cell,

        Pr=Pr,

        alpha=alpha,

        dt_T=dt_T

    )


    # ========================================================
    # PRINT RESULT
    # ========================================================

    print()
    print(
        f"Pr = {Pr:.2f}"
    )

    print(
        f"Average Nu             : {Nu_average:.6f}"
    )

    print(
        f"Minimum Nu             : {Nu_min:.6f}"
    )

    print(
        f"Maximum Nu             : {Nu_max:.6f}"
    )

    print(
        f"Steps                  : {steps_executed}"
    )

    print(
        f"Pseudo time            : {pseudo_time:.6f} s"
    )

    print(
        f"Execution time         : {elapsed_time:.2f} s"
    )

    print(
        f"Status                 : "
        f"{'CONVERGED' if converged else 'MAX STEPS'}"
    )


    # ========================================================
    # RETURN RESULT
    # ========================================================

    return {

        "Pr":
            Pr,

        "alpha":
            alpha,

        "dt_T":
            dt_T,

        "steps":
            steps_executed,

        "pseudo_time":
            pseudo_time,

        "final_max_dT":
            temperature_change,

        "thermal_residual":
            thermal_residual,

        "Nu_average":
            Nu_average,

        "Nu_min":
            Nu_min,

        "Nu_max":
            Nu_max,

        "T":
            T,

        "Nu_local":
            Nu_local,

        "centreline_y":
            centreline_y,

        "theta_centreline":
            theta_centreline,

        "temperature_history":
            temperature_change_history,

        "execution_time":
            elapsed_time,

        "status":
            (
                "CONVERGED"

                if converged

                else "MAX STEPS"
            )

    }


# ============================================================
# 8. RUN ALL PRANDTL NUMBERS
# ============================================================

results = []


total_start = time.perf_counter()


for Pr in Pr_values:


    result = solve_temperature_for_Pr(

        Pr

    )


    results.append(

        result

    )


total_elapsed = (

    time.perf_counter()

    -

    total_start

)


# ============================================================
# 9. CREATE SUMMARY TABLE
# ============================================================

summary_rows = []


for result in results:


    summary_rows.append({

        "Pr":
            result[
                "Pr"
            ],

        "alpha_m2_s":
            result[
                "alpha"
            ],

        "dt_T_s":
            result[
                "dt_T"
            ],

        "steps":
            result[
                "steps"
            ],

        "pseudo_time_s":
            result[
                "pseudo_time"
            ],

        "final_max_dT_K":
            result[
                "final_max_dT"
            ],

        "thermal_residual_K_s":
            result[
                "thermal_residual"
            ],

        "Nu_average":
            result[
                "Nu_average"
            ],

        "Nu_min":
            result[
                "Nu_min"
            ],

        "Nu_max":
            result[
                "Nu_max"
            ],

        "execution_time_s":
            result[
                "execution_time"
            ],

        "status":
            result[
                "status"
            ]

    })


summary_table = pd.DataFrame(

    summary_rows

)


summary_table.to_csv(

    "Objective2_Prandtl_Study_Re400_129x129.csv",

    index=False

)


print()
print()
print(
    "==================================================="
)

print(
    "FINAL PRANDTL NUMBER RESULTS"
)

print(
    "==================================================="
)


print(

    summary_table.to_string(

        index=False

    )

)


print()
print(

    f"Total execution time = "
    f"{total_elapsed:.2f} s"

)


print(
    "==================================================="
)


# ============================================================
# 10. AVERAGE NUSSELT NUMBER VERSUS PR
# ============================================================

Pr_plot = np.array(

    [

        result[
            "Pr"
        ]

        for result in results

    ]

)


Nu_average_plot = np.array(

    [

        result[
            "Nu_average"
        ]

        for result in results

    ]

)


plt.figure(

    figsize=(8, 5)

)


plt.plot(

    Pr_plot,

    Nu_average_plot,

    "o-",

    linewidth=2.5,

    markersize=7

)


plt.xlabel(

    r"Prandtl number, $Pr$"

)


plt.ylabel(

    r"Average Nusselt number, $\overline{Nu}$"

)


plt.title(

    r"Influence of Prandtl Number, $Re=400$"

)


plt.grid()


plt.tight_layout()


plt.savefig(

    "Objective2_Average_Nusselt_vs_Pr_Re400.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 11. LOCAL NUSSELT NUMBER COMPARISON
# ============================================================

plt.figure(

    figsize=(8, 5)

)


for result in results:


    plt.plot(

        x_cell / L,

        result[
            "Nu_local"
        ],

        linewidth=1.8,

        label=(

            f"Pr = "
            f"{result['Pr']:.2f}"

        )

    )


plt.xlabel(

    r"$x/L$"

)


plt.ylabel(

    r"$Nu_x$"

)


plt.title(

    r"Local Bottom-Wall Nusselt Number, $Re=400$"

)


plt.grid()


plt.legend()


plt.tight_layout()


plt.savefig(

    "Objective2_Local_Nusselt_All_Pr_Re400.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 12. CENTRELINE TEMPERATURE COMPARISON
# ============================================================

plt.figure(

    figsize=(7, 6)

)


for result in results:


    plt.plot(

        result[
            "theta_centreline"
        ],

        result[
            "centreline_y"
        ],

        linewidth=1.8,

        label=(

            f"Pr = "
            f"{result['Pr']:.2f}"

        )

    )


plt.xlabel(

    r"$\theta=(T-T_c)/(T_h-T_c)$"

)


plt.ylabel(

    r"$y/L$"

)


plt.title(

    r"Vertical Centreline Temperature, $Re=400$"

)


plt.grid()


plt.legend()


plt.tight_layout()


plt.savefig(

    "Objective2_Centreline_Temperature_All_Pr_Re400.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 13. SELECTED TEMPERATURE FIELDS
#
# Pr = 0.10
# Pr = 0.71
# Pr = 7.00
# ============================================================

selected_Pr = [

    0.10,

    0.71,

    7.00

]


X, Y = np.meshgrid(

    x_cell / L,

    y_cell / L

)


for selected in selected_Pr:


    result = min(

        results,

        key=lambda item:

        abs(

            item[
                "Pr"
            ]

            -

            selected

        )

    )


    Pr_name = (

        str(
            selected
        )

        .replace(
            ".",
            "p"
        )

    )


    plt.figure(

        figsize=(7, 6)

    )


    temperature_plot = plt.contourf(

        X,

        Y,

        result[
            "T"
        ],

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

        rf"Temperature Field, $Re=400$, $Pr={selected}$"

    )


    plt.axis(

        "equal"

    )


    plt.tight_layout()


    plt.savefig(

        f"Objective2_Temperature_Field_Pr_{Pr_name}_Re400.png",

        dpi=300,

        bbox_inches="tight"

    )


    plt.show()


# ============================================================
# 14. THERMAL DIFFUSIVITY VERSUS PR
# ============================================================

alpha_plot = np.array(

    [

        result[
            "alpha"
        ]

        for result in results

    ]

)


plt.figure(

    figsize=(8, 5)

)


plt.plot(

    Pr_plot,

    alpha_plot,

    "o-",

    linewidth=2.5,

    markersize=7

)


plt.xlabel(

    r"Prandtl number, $Pr$"

)


plt.ylabel(

    r"Thermal diffusivity, $\alpha$ [$m^2/s$]"

)


plt.title(

    r"Thermal Diffusivity versus Prandtl Number"

)


plt.grid()


plt.tight_layout()


plt.savefig(

    "Objective2_Thermal_Diffusivity_vs_Pr.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 15. FINAL MESSAGE
# ============================================================

print()
print(
    "==================================================="
)

print(
    "OBJECTIVE 2 PYTHON STUDY COMPLETE"
)

print(
    "==================================================="
)


print(
    "Saved:"
)


print(
    "Objective2_Prandtl_Study_Re400_129x129.csv"
)


print(
    "Objective2_Average_Nusselt_vs_Pr_Re400.png"
)


print(
    "Objective2_Local_Nusselt_All_Pr_Re400.png"
)


print(
    "Objective2_Centreline_Temperature_All_Pr_Re400.png"
)


print(
    "Objective2_Temperature_Field_Pr_0p1_Re400.png"
)


print(
    "Objective2_Temperature_Field_Pr_0p71_Re400.png"
)


print(
    "Objective2_Temperature_Field_Pr_7p0_Re400.png"
)


print(
    "Objective2_Thermal_Diffusivity_vs_Pr.png"
)


print(
    "==================================================="
)