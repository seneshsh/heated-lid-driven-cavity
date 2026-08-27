# -*- coding: utf-8 -*-
"""
Created on Sun Aug 23 01:58:21 2026

@author: HP
"""

# -*- coding: utf-8 -*-

"""
Study Project
Objective 1(a): Momentum Transport Validation

GRID SENSITIVITY STUDY
2D Lid-Driven Cavity Flow
Re = 400

Python CFD method:
- 2D incompressible Navier-Stokes equations
- Staggered MAC grid
- Projection / fractional-step method
- Conservative second-order central convection
- Second-order central diffusion
- Explicit Euler time integration
- Pressure Poisson equation solved using DCT

Grid study:
    41 x 41
    81 x 81
    129 x 129

Validation:
1. Ghia et al. (1982), Re = 400
2. OpenFOAM, Re = 400

Outputs:
- Vertical centreline grid comparison
- Horizontal centreline grid comparison
- L2 error versus grid resolution
- CSV grid-sensitivity table
- Separate flow field for each grid
"""

# ============================================================
# 1. IMPORT LIBRARIES
# ============================================================

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import time

from scipy.fft import dctn, idctn


# ============================================================
# 2. PHYSICAL PARAMETERS
# ============================================================

Re = 400

U_lid = 1.0          # Lid velocity [m/s]

L = 0.1              # Cavity length [m]

rho = 1.0            # Density [kg/m^3]


# Reynolds number:
#
# Re = U_lid * L / nu
#
# Therefore:

nu = U_lid * L / Re


# ============================================================
# 3. GRID SENSITIVITY CASES
# ============================================================

grid_sizes = [

    41,

    81,

    129

]


# ============================================================
# 4. TIME PARAMETERS
# ============================================================

# Same time step for fair comparison.

dt = 2.0e-4


# Maximum number of time steps

nt = 30000


# ============================================================
# 5. CONVERGENCE PARAMETERS
# ============================================================

velocity_tol = 1.0e-7

continuity_tol = 1.0e-10

print_interval = 2000


# ============================================================
# 6. GHIA et al. (1982) DATA
# ============================================================

# ------------------------------------------------------------
# Vertical centreline:
#
# u/U_lid along x/L = 0.5
# ------------------------------------------------------------

ghia_y = np.array([

    1.0000,
    0.9766,
    0.9688,
    0.9609,
    0.9531,
    0.8516,
    0.7344,
    0.6172,
    0.5000,
    0.4531,
    0.2813,
    0.1719,
    0.1016,
    0.0703,
    0.0625,
    0.0547,
    0.0000

])


ghia_u = np.array([

     1.00000,
     0.75837,
     0.68439,
     0.61756,
     0.55892,
     0.29093,
     0.16256,
     0.02135,
    -0.11477,
    -0.17119,
    -0.32726,
    -0.24299,
    -0.14612,
    -0.10338,
    -0.09266,
    -0.08186,
     0.00000

])


# ------------------------------------------------------------
# Horizontal centreline:
#
# v/U_lid along y/L = 0.5
# ------------------------------------------------------------

ghia_x = np.array([

    1.0000,
    0.9688,
    0.9609,
    0.9531,
    0.9453,
    0.9063,
    0.8594,
    0.8047,
    0.5000,
    0.2344,
    0.2266,
    0.1563,
    0.0938,
    0.0781,
    0.0703,
    0.0625,
    0.0000

])


ghia_v = np.array([

     0.00000,
    -0.12146,
    -0.15663,
    -0.19254,
    -0.22847,
    -0.23827,
    -0.44993,
    -0.38598,
     0.05186,
     0.30174,
     0.30203,
     0.28124,
     0.22965,
     0.20920,
     0.19713,
     0.18360,
     0.00000

])


# ============================================================
# 7. SORT GHIA DATA
# ============================================================

sort_u = np.argsort(
    ghia_y
)


ghia_y_sorted = ghia_y[
    sort_u
]


ghia_u_sorted = ghia_u[
    sort_u
]


sort_v = np.argsort(
    ghia_x
)


ghia_x_sorted = ghia_x[
    sort_v
]


ghia_v_sorted = ghia_v[
    sort_v
]


# ------------------------------------------------------------
# Exclude the suspicious Ghia v-value at x/L = 0.9063
# from numerical error norms.
#
# It remains visible in the plots.
# ------------------------------------------------------------

valid_v = ~np.isclose(

    ghia_x_sorted,

    0.9063,

    atol=1.0e-5

)


# ============================================================
# 8. OPENFOAM DATA
# ============================================================

openfoam_available = False


try:

    foam_vertical = pd.read_csv(

        "OpenFOAM_Re400_vertical.csv"

    )


    foam_horizontal = pd.read_csv(

        "OpenFOAM_Re400_horizontal.csv"

    )


    # --------------------------------------------------------
    # Vertical centreline
    # --------------------------------------------------------

    foam_y = (

        foam_vertical[
            "Points:1"
        ].to_numpy()

        /

        L

    )


    foam_u = (

        foam_vertical[
            "U:0"
        ].to_numpy()

        /

        U_lid

    )


    # --------------------------------------------------------
    # Horizontal centreline
    # --------------------------------------------------------

    foam_x = (

        foam_horizontal[
            "Points:0"
        ].to_numpy()

        /

        L

    )


    foam_v = (

        foam_horizontal[
            "U:1"
        ].to_numpy()

        /

        U_lid

    )


    # --------------------------------------------------------
    # Sort OpenFOAM data
    # --------------------------------------------------------

    order_y = np.argsort(
        foam_y
    )


    foam_y = foam_y[
        order_y
    ]


    foam_u = foam_u[
        order_y
    ]


    order_x = np.argsort(
        foam_x
    )


    foam_x = foam_x[
        order_x
    ]


    foam_v = foam_v[
        order_x
    ]


    openfoam_available = True


    print(
        "OpenFOAM centreline files loaded successfully.\n"
    )


except FileNotFoundError:

    print(
        "WARNING: OpenFOAM CSV files were not found."
    )

    print(
        "Grid study will continue without OpenFOAM.\n"
    )


except KeyError as error:

    print(
        "WARNING: OpenFOAM CSV column not found:"
    )

    print(error)

    print()


# ============================================================
# 9. VELOCITY BOUNDARY CONDITIONS
# ============================================================

def apply_velocity_bc(
        u,
        v,
        nx,
        ny):


    # --------------------------------------------------------
    # Normal u velocity at left and right walls
    # --------------------------------------------------------

    u[1:ny + 1, 0] = 0.0

    u[1:ny + 1, nx] = 0.0


    # --------------------------------------------------------
    # Normal v velocity at bottom and top walls
    # --------------------------------------------------------

    v[0, 1:nx + 1] = 0.0

    v[ny, 1:nx + 1] = 0.0


    # --------------------------------------------------------
    # Bottom wall:
    # stationary wall
    # --------------------------------------------------------

    u[0, :] = (

        -u[1, :]

    )


    # --------------------------------------------------------
    # Top moving lid:
    #
    # u_wall = U_lid
    #
    # ghost value =
    #
    # 2 U_lid - u_inside
    # --------------------------------------------------------

    u[ny + 1, :] = (

        2.0 * U_lid

        -

        u[ny, :]

    )


    # --------------------------------------------------------
    # Left stationary wall
    # --------------------------------------------------------

    v[:, 0] = (

        -v[:, 1]

    )


    # --------------------------------------------------------
    # Right stationary wall
    # --------------------------------------------------------

    v[:, nx + 1] = (

        -v[:, nx]

    )


    # --------------------------------------------------------
    # Reapply normal wall velocities
    # --------------------------------------------------------

    u[1:ny + 1, 0] = 0.0

    u[1:ny + 1, nx] = 0.0


    v[0, 1:nx + 1] = 0.0

    v[ny, 1:nx + 1] = 0.0


    return u, v


# ============================================================
# 10. PRESSURE POISSON SETUP
# ============================================================

def prepare_poisson_solver(
        nx,
        ny,
        dx,
        dy):


    kx = np.arange(
        nx
    )


    ky = np.arange(
        ny
    )


    lambda_x = (

        2.0

        *

        (

            np.cos(

                np.pi
                *
                kx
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
                ky
                /
                ny

            )

            -

            1.0

        )

        /

        dy**2

    )


    poisson_lambda = (

        lambda_y[:, None]

        +

        lambda_x[None, :]

    )


    nonzero_modes = (

        np.abs(
            poisson_lambda
        )

        >

        1.0e-14

    )


    return (

        poisson_lambda,

        nonzero_modes

    )


# ============================================================
# 11. PRESSURE POISSON SOLVER
# ============================================================

def solve_pressure_poisson(
        rhs,
        poisson_lambda,
        nonzero_modes):


    # --------------------------------------------------------
    # Neumann pressure BC requires compatible RHS:
    #
    # mean(rhs) = 0
    # --------------------------------------------------------

    rhs_compatible = (

        rhs

        -

        np.mean(
            rhs
        )

    )


    # --------------------------------------------------------
    # DCT
    # --------------------------------------------------------

    rhs_hat = dctn(

        rhs_compatible,

        type=2,

        norm="ortho"

    )


    p_hat = np.zeros_like(

        rhs_hat

    )


    p_hat[
        nonzero_modes
    ] = (

        rhs_hat[
            nonzero_modes
        ]

        /

        poisson_lambda[
            nonzero_modes
        ]

    )


    # Pressure reference:
    # mean pressure = 0

    p_hat[0, 0] = 0.0


    # --------------------------------------------------------
    # Inverse transform
    # --------------------------------------------------------

    p = idctn(

        p_hat,

        type=2,

        norm="ortho"

    )


    p = (

        p

        -

        np.mean(
            p
        )

    )


    return (

        p,

        rhs_compatible

    )


# ============================================================
# 12. PRESSURE LAPLACIAN
# ============================================================

def pressure_laplacian_neumann(
        p,
        dx,
        dy):


    pg = np.pad(

        p,

        pad_width=1,

        mode="edge"

    )


    laplacian = (

        (

            pg[1:-1, 2:]

            -

            2.0 * p

            +

            pg[1:-1, :-2]

        )

        /

        dx**2


        +

        (

            pg[2:, 1:-1]

            -

            2.0 * p

            +

            pg[:-2, 1:-1]

        )

        /

        dy**2

    )


    return laplacian


# ============================================================
# 13. SINGLE GRID CFD SOLVER
# ============================================================

def run_cavity(
        grid_size):


    nx = grid_size

    ny = grid_size


    dx = L / nx

    dy = L / ny


    CFL = (

        U_lid

        *

        dt

        /

        min(
            dx,
            dy
        )

    )


    diffusion_number = (

        nu

        *

        dt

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
        f"RUNNING GRID: {nx} x {ny}"
    )

    print(
        "==================================================="
    )

    print(
        f"dx                   : {dx:.6e}"
    )

    print(
        f"CFL                  : {CFL:.6e}"
    )

    print(
        f"Diffusion number     : {diffusion_number:.6e}"
    )


    # ========================================================
    # INITIAL FIELDS
    # ========================================================

    p = np.zeros(

        (
            ny,
            nx
        )

    )


    u = np.zeros(

        (
            ny + 2,
            nx + 1
        )

    )


    v = np.zeros(

        (
            ny + 1,
            nx + 2
        )

    )


    u, v = apply_velocity_bc(

        u,

        v,

        nx,

        ny

    )


    # ========================================================
    # CELL CENTRE COORDINATES
    # ========================================================

    x_cell = (

        np.arange(nx)

        +

        0.5

    ) * dx


    y_cell = (

        np.arange(ny)

        +

        0.5

    ) * dy


    # ========================================================
    # PRESSURE SOLVER SETUP
    # ========================================================

    (

        poisson_lambda,

        nonzero_modes

    ) = prepare_poisson_solver(

        nx,

        ny,

        dx,

        dy

    )


    # ========================================================
    # CONVERGENCE STORAGE
    # ========================================================

    velocity_history = []

    continuity_history = []


    solution_converged = False

    solution_failed = False


    start_time = time.perf_counter()


    # ========================================================
    # MAIN TIME LOOP
    # ========================================================

    for n in range(nt):


        # ----------------------------------------------------
        # Previous time step
        # ----------------------------------------------------

        un = u.copy()

        vn = v.copy()


        # ====================================================
        # PREDICT u
        # ====================================================

        u_c = (

            un[
                1:ny + 1,
                1:nx
            ]

        )


        # ----------------------------------------------------
        # d(u^2)/dx
        # ----------------------------------------------------

        du2_dx = (

            (

                (

                    0.5

                    *

                    (

                        un[
                            1:ny + 1,
                            1:nx
                        ]

                        +

                        un[
                            1:ny + 1,
                            2:nx + 1
                        ]

                    )

                )**2


                -

                (

                    0.5

                    *

                    (

                        un[
                            1:ny + 1,
                            0:nx - 1
                        ]

                        +

                        un[
                            1:ny + 1,
                            1:nx
                        ]

                    )

                )**2

            )

            /

            dx

        )


        # ----------------------------------------------------
        # uv north
        # ----------------------------------------------------

        uv_north = (

            0.25

            *

            (

                un[
                    1:ny + 1,
                    1:nx
                ]

                +

                un[
                    2:ny + 2,
                    1:nx
                ]

            )

            *

            (

                vn[
                    1:ny + 1,
                    1:nx
                ]

                +

                vn[
                    1:ny + 1,
                    2:nx + 1
                ]

            )

        )


        # ----------------------------------------------------
        # uv south
        # ----------------------------------------------------

        uv_south = (

            0.25

            *

            (

                un[
                    0:ny,
                    1:nx
                ]

                +

                un[
                    1:ny + 1,
                    1:nx
                ]

            )

            *

            (

                vn[
                    0:ny,
                    1:nx
                ]

                +

                vn[
                    0:ny,
                    2:nx + 1
                ]

            )

        )


        duv_dy = (

            uv_north

            -

            uv_south

        ) / dy


        # ----------------------------------------------------
        # u diffusion
        # ----------------------------------------------------

        laplacian_u = (

            (

                un[
                    1:ny + 1,
                    2:nx + 1
                ]

                -

                2.0 * u_c

                +

                un[
                    1:ny + 1,
                    0:nx - 1
                ]

            )

            /

            dx**2


            +

            (

                un[
                    2:ny + 2,
                    1:nx
                ]

                -

                2.0 * u_c

                +

                un[
                    0:ny,
                    1:nx
                ]

            )

            /

            dy**2

        )


        # ----------------------------------------------------
        # u-star
        # ----------------------------------------------------

        u_star = un.copy()


        u_star[
            1:ny + 1,
            1:nx
        ] = (

            u_c

            +

            dt

            *

            (

                -du2_dx

                -

                duv_dy

                +

                nu
                *
                laplacian_u

            )

        )


        # ====================================================
        # PREDICT v
        # ====================================================

        v_c = (

            vn[
                1:ny,
                1:nx + 1
            ]

        )


        # ----------------------------------------------------
        # uv east
        # ----------------------------------------------------

        uv_east = (

            0.25

            *

            (

                un[
                    1:ny,
                    1:nx + 1
                ]

                +

                un[
                    2:ny + 1,
                    1:nx + 1
                ]

            )

            *

            (

                vn[
                    1:ny,
                    1:nx + 1
                ]

                +

                vn[
                    1:ny,
                    2:nx + 2
                ]

            )

        )


        # ----------------------------------------------------
        # uv west
        # ----------------------------------------------------

        uv_west = (

            0.25

            *

            (

                un[
                    1:ny,
                    0:nx
                ]

                +

                un[
                    2:ny + 1,
                    0:nx
                ]

            )

            *

            (

                vn[
                    1:ny,
                    0:nx
                ]

                +

                vn[
                    1:ny,
                    1:nx + 1
                ]

            )

        )


        duv_dx = (

            uv_east

            -

            uv_west

        ) / dx


        # ----------------------------------------------------
        # d(v^2)/dy
        # ----------------------------------------------------

        dv2_dy = (

            (

                (

                    0.5

                    *

                    (

                        vn[
                            1:ny,
                            1:nx + 1
                        ]

                        +

                        vn[
                            2:ny + 1,
                            1:nx + 1
                        ]

                    )

                )**2


                -

                (

                    0.5

                    *

                    (

                        vn[
                            0:ny - 1,
                            1:nx + 1
                        ]

                        +

                        vn[
                            1:ny,
                            1:nx + 1
                        ]

                    )

                )**2

            )

            /

            dy

        )


        # ----------------------------------------------------
        # v diffusion
        # ----------------------------------------------------

        laplacian_v = (

            (

                vn[
                    1:ny,
                    2:nx + 2
                ]

                -

                2.0 * v_c

                +

                vn[
                    1:ny,
                    0:nx
                ]

            )

            /

            dx**2


            +

            (

                vn[
                    2:ny + 1,
                    1:nx + 1
                ]

                -

                2.0 * v_c

                +

                vn[
                    0:ny - 1,
                    1:nx + 1
                ]

            )

            /

            dy**2

        )


        # ----------------------------------------------------
        # v-star
        # ----------------------------------------------------

        v_star = vn.copy()


        v_star[
            1:ny,
            1:nx + 1
        ] = (

            v_c

            +

            dt

            *

            (

                -duv_dx

                -

                dv2_dy

                +

                nu
                *
                laplacian_v

            )

        )


        # ====================================================
        # APPLY BOUNDARY CONDITIONS TO PREDICTED VELOCITY
        # ====================================================

        u_star, v_star = apply_velocity_bc(

            u_star,

            v_star,

            nx,

            ny

        )


        # ====================================================
        # DIVERGENCE OF PREDICTED VELOCITY
        # ====================================================

        divergence_star = (

            (

                u_star[
                    1:ny + 1,
                    1:nx + 1
                ]

                -

                u_star[
                    1:ny + 1,
                    0:nx
                ]

            )

            /

            dx


            +

            (

                v_star[
                    1:ny + 1,
                    1:nx + 1
                ]

                -

                v_star[
                    0:ny,
                    1:nx + 1
                ]

            )

            /

            dy

        )


        # ====================================================
        # PRESSURE POISSON EQUATION
        # ====================================================

        pressure_rhs = (

            rho

            /

            dt

            *

            divergence_star

        )


        (

            p,

            pressure_rhs_compatible

        ) = solve_pressure_poisson(

            pressure_rhs,

            poisson_lambda,

            nonzero_modes

        )


        # ====================================================
        # PRESSURE RESIDUAL
        # ====================================================

        lap_p = pressure_laplacian_neumann(

            p,

            dx,

            dy

        )


        pressure_error = (

            lap_p

            -

            pressure_rhs_compatible

        )


        pressure_numerator = np.sqrt(

            np.mean(

                pressure_error**2

            )

        )


        pressure_denominator = np.sqrt(

            np.mean(

                pressure_rhs_compatible**2

            )

        )


        pressure_residual = (

            pressure_numerator

            /

            max(

                pressure_denominator,

                1.0e-14

            )

        )


        # ====================================================
        # CORRECT u
        # ====================================================

        u = u_star.copy()


        u[
            1:ny + 1,
            1:nx
        ] = (

            u_star[
                1:ny + 1,
                1:nx
            ]

            -

            dt
            /
            rho

            *

            (

                p[
                    :,
                    1:nx
                ]

                -

                p[
                    :,
                    0:nx - 1
                ]

            )

            /

            dx

        )


        # ====================================================
        # CORRECT v
        # ====================================================

        v = v_star.copy()


        v[
            1:ny,
            1:nx + 1
        ] = (

            v_star[
                1:ny,
                1:nx + 1
            ]

            -

            dt
            /
            rho

            *

            (

                p[
                    1:ny,
                    :
                ]

                -

                p[
                    0:ny - 1,
                    :
                ]

            )

            /

            dy

        )


        # ====================================================
        # REAPPLY VELOCITY BCs
        # ====================================================

        u, v = apply_velocity_bc(

            u,

            v,

            nx,

            ny

        )


        # ====================================================
        # CONTINUITY CHECK
        # ====================================================

        divergence = (

            (

                u[
                    1:ny + 1,
                    1:nx + 1
                ]

                -

                u[
                    1:ny + 1,
                    0:nx
                ]

            )

            /

            dx


            +

            (

                v[
                    1:ny + 1,
                    1:nx + 1
                ]

                -

                v[
                    0:ny,
                    1:nx + 1
                ]

            )

            /

            dy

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


        # ====================================================
        # VELOCITY CHANGE
        # ====================================================

        u_change = np.max(

            np.abs(

                u[
                    1:ny + 1,
                    1:nx
                ]

                -

                un[
                    1:ny + 1,
                    1:nx
                ]

            )

        )


        v_change = np.max(

            np.abs(

                v[
                    1:ny,
                    1:nx + 1
                ]

                -

                vn[
                    1:ny,
                    1:nx + 1
                ]

            )

        )


        velocity_error = max(

            u_change,

            v_change

        )


        velocity_history.append(

            velocity_error

        )


        continuity_history.append(

            continuity_Linf

        )


        # ====================================================
        # NUMERICAL FAILURE CHECK
        # ====================================================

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
                np.isfinite(p)
            )

        ):

            print(
                "\nNumerical instability detected."
            )

            solution_failed = True

            break


        # ====================================================
        # PRINT
        # ====================================================

        if n % print_interval == 0:

            print(

                f"Step {n:6d} | "

                f"Vel = {velocity_error:.3e} | "

                f"P = {pressure_residual:.3e} | "

                f"Div L2 = {continuity_L2:.3e} | "

                f"Div Linf = {continuity_Linf:.3e}"

            )


        # ====================================================
        # CONVERGENCE
        # ====================================================

        if (

            velocity_error < velocity_tol

            and

            continuity_Linf < continuity_tol

            and

            n > 100

        ):

            solution_converged = True

            break


    # ========================================================
    # END CFD RUN
    # ========================================================

    elapsed_time = (

        time.perf_counter()

        -

        start_time

    )


    if solution_converged:

        status = "CONVERGED"

    elif solution_failed:

        status = "FAILED"

    else:

        status = "MAX STEPS"


    print()
    print(
        f"Grid {nx} x {ny} finished."
    )

    print(
        f"Status               : {status}"
    )

    print(
        f"Steps                : {n + 1}"
    )

    print(
        f"Velocity residual    : {velocity_error:.6e}"
    )

    print(
        f"Continuity L2        : {continuity_L2:.6e}"
    )

    print(
        f"Continuity L-inf     : {continuity_Linf:.6e}"
    )

    print(
        f"Execution time       : {elapsed_time:.2f} s"
    )


    # ========================================================
    # INTERPOLATE TO CELL CENTRES
    # ========================================================

    u_cell = (

        0.5

        *

        (

            u[
                1:ny + 1,
                0:nx
            ]

            +

            u[
                1:ny + 1,
                1:nx + 1
            ]

        )

    )


    v_cell = (

        0.5

        *

        (

            v[
                0:ny,
                1:nx + 1
            ]

            +

            v[
                1:ny + 1,
                1:nx + 1
            ]

        )

    )


    # ========================================================
    # CENTRELINE VALUES
    # ========================================================

    mid_x = np.argmin(

        np.abs(

            x_cell

            -

            0.5 * L

        )

    )


    mid_y = np.argmin(

        np.abs(

            y_cell

            -

            0.5 * L

        )

    )


    # --------------------------------------------------------
    # Vertical centreline
    # --------------------------------------------------------

    python_y = np.concatenate(

        (

            [0.0],

            y_cell / L,

            [1.0]

        )

    )


    python_u = np.concatenate(

        (

            [0.0],

            u_cell[
                :,
                mid_x
            ] / U_lid,

            [1.0]

        )

    )


    # --------------------------------------------------------
    # Horizontal centreline
    # --------------------------------------------------------

    python_x = np.concatenate(

        (

            [0.0],

            x_cell / L,

            [1.0]

        )

    )


    python_v = np.concatenate(

        (

            [0.0],

            v_cell[
                mid_y,
                :
            ] / U_lid,

            [0.0]

        )

    )


    # ========================================================
    # INTERPOLATE TO GHIA LOCATIONS
    # ========================================================

    python_u_at_ghia = np.interp(

        ghia_y_sorted,

        python_y,

        python_u

    )


    python_v_at_ghia = np.interp(

        ghia_x_sorted,

        python_x,

        python_v

    )


    # ========================================================
    # ERROR NORMS
    # ========================================================

    u_difference = (

        python_u_at_ghia

        -

        ghia_u_sorted

    )


    v_difference = (

        python_v_at_ghia[
            valid_v
        ]

        -

        ghia_v_sorted[
            valid_v
        ]

    )


    u_L2 = np.sqrt(

        np.mean(

            u_difference**2

        )

    )


    u_Linf = np.max(

        np.abs(

            u_difference

        )

    )


    v_L2 = np.sqrt(

        np.mean(

            v_difference**2

        )

    )


    v_Linf = np.max(

        np.abs(

            v_difference

        )

    )


    print()
    print(
        "Validation against Ghia:"
    )

    print(
        f"u-profile L2         : {u_L2:.6e}"
    )

    print(
        f"u-profile L-inf      : {u_Linf:.6e}"
    )

    print(
        f"v-profile L2         : {v_L2:.6e}"
    )

    print(
        f"v-profile L-inf      : {v_Linf:.6e}"
    )


    # ========================================================
    # SAVE FLOW FIELD
    # ========================================================

    flow_filename = (

        f"Re400_staggered_"
        f"{nx}x{ny}_flow.npz"

    )


    np.savez(

        flow_filename,

        u_staggered=u,

        v_staggered=v,

        u_cell=u_cell,

        v_cell=v_cell,

        p=p,

        x_cell=x_cell,

        y_cell=y_cell,

        Re=Re,

        nu=nu,

        U_lid=U_lid,

        L=L,

        dx=dx,

        dy=dy,

        dt=dt

    )


    print(
        f"Saved: {flow_filename}"
    )


    # ========================================================
    # RETURN RESULTS
    # ========================================================

    return {

        "grid": nx,

        "dx": dx,

        "dx_over_L": dx / L,

        "python_y": python_y,

        "python_u": python_u,

        "python_x": python_x,

        "python_v": python_v,

        "u_L2": u_L2,

        "u_Linf": u_Linf,

        "v_L2": v_L2,

        "v_Linf": v_Linf,

        "steps": n + 1,

        "velocity_residual": velocity_error,

        "continuity_L2": continuity_L2,

        "continuity_Linf": continuity_Linf,

        "execution_time": elapsed_time,

        "status": status

    }


# ============================================================
# 14. RUN ALL THREE GRIDS
# ============================================================

all_results = []


total_start = time.perf_counter()


for grid in grid_sizes:


    result = run_cavity(

        grid

    )


    all_results.append(

        result

    )


total_elapsed = (

    time.perf_counter()

    -

    total_start

)


# ============================================================
# 15. GRID SENSITIVITY TABLE
# ============================================================

table_rows = []


for result in all_results:


    table_rows.append({

        "Grid": (
            f"{result['grid']}x"
            f"{result['grid']}"
        ),

        "N": result[
            "grid"
        ],

        "dx_over_L": result[
            "dx_over_L"
        ],

        "u_L2": result[
            "u_L2"
        ],

        "u_Linf": result[
            "u_Linf"
        ],

        "v_L2": result[
            "v_L2"
        ],

        "v_Linf": result[
            "v_Linf"
        ],

        "Continuity_L2": result[
            "continuity_L2"
        ],

        "Continuity_Linf": result[
            "continuity_Linf"
        ],

        "Steps": result[
            "steps"
        ],

        "Execution_time_s": result[
            "execution_time"
        ],

        "Status": result[
            "status"
        ]

    })


grid_table = pd.DataFrame(

    table_rows

)


# ============================================================
# 16. ERROR REDUCTION BETWEEN GRIDS
# ============================================================

grid_table[
    "u_L2_reduction_percent"
] = np.nan


grid_table[
    "v_L2_reduction_percent"
] = np.nan


for i in range(
        1,
        len(grid_table)
):


    previous_u = grid_table.loc[
        i - 1,
        "u_L2"
    ]


    current_u = grid_table.loc[
        i,
        "u_L2"
    ]


    previous_v = grid_table.loc[
        i - 1,
        "v_L2"
    ]


    current_v = grid_table.loc[
        i,
        "v_L2"
    ]


    grid_table.loc[

        i,

        "u_L2_reduction_percent"

    ] = (

        100.0

        *

        (

            previous_u

            -

            current_u

        )

        /

        previous_u

    )


    grid_table.loc[

        i,

        "v_L2_reduction_percent"

    ] = (

        100.0

        *

        (

            previous_v

            -

            current_v

        )

        /

        previous_v

    )


# ============================================================
# 17. SAVE TABLE
# ============================================================

grid_table.to_csv(

    "Grid_Sensitivity_Re400.csv",

    index=False

)


print()
print()
print(
    "==================================================="
)

print(
    "GRID SENSITIVITY RESULTS"
)

print(
    "==================================================="
)


print(

    grid_table.to_string(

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
# 18. OPENFOAM ERROR CALCULATION
# ============================================================

if openfoam_available:


    foam_u_at_ghia = np.interp(

        ghia_y_sorted,

        foam_y,

        foam_u

    )


    foam_v_at_ghia = np.interp(

        ghia_x_sorted,

        foam_x,

        foam_v

    )


    foam_u_difference = (

        foam_u_at_ghia

        -

        ghia_u_sorted

    )


    foam_v_difference = (

        foam_v_at_ghia[
            valid_v
        ]

        -

        ghia_v_sorted[
            valid_v
        ]

    )


    foam_u_L2 = np.sqrt(

        np.mean(

            foam_u_difference**2

        )

    )


    foam_v_L2 = np.sqrt(

        np.mean(

            foam_v_difference**2

        )

    )


    print()
    print(
        "OPENFOAM REFERENCE ERRORS"
    )

    print(
        f"u-profile L2 = "
        f"{foam_u_L2:.6e}"
    )

    print(
        f"v-profile L2 = "
        f"{foam_v_L2:.6e}"
    )


# ============================================================
# 19. VERTICAL CENTRELINE GRID COMPARISON
# ============================================================

plt.figure(

    figsize=(7, 7)

)


for result in all_results:


    plt.plot(

        result[
            "python_u"
        ],

        result[
            "python_y"
        ],

        linewidth=2.0,

        label=(

            f"Python "
            f"{result['grid']}x"
            f"{result['grid']}"

        )

    )


# ------------------------------------------------------------
# OpenFOAM
# ------------------------------------------------------------

if openfoam_available:


    plt.plot(

        foam_u,

        foam_y,

        "--",

        linewidth=2.5,

        label="OpenFOAM"

    )


# ------------------------------------------------------------
# Ghia
# ------------------------------------------------------------

plt.scatter(

    ghia_u,

    ghia_y,

    s=65,

    facecolors="none",

    edgecolors="black",

    linewidths=1.5,

    label="Ghia et al. (1982)",

    zorder=10

)


plt.xlabel(

    r"$u/U_{lid}$"

)


plt.ylabel(

    r"$y/L$"

)


plt.title(

    r"Vertical Centreline Grid Sensitivity, $Re=400$"

)


plt.grid()


plt.legend()


plt.tight_layout()


plt.savefig(

    "Grid_Sensitivity_u_Re400.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 20. HORIZONTAL CENTRELINE GRID COMPARISON
# ============================================================

plt.figure(

    figsize=(7, 7)

)


for result in all_results:


    plt.plot(

        result[
            "python_x"
        ],

        result[
            "python_v"
        ],

        linewidth=2.0,

        label=(

            f"Python "
            f"{result['grid']}x"
            f"{result['grid']}"

        )

    )


# ------------------------------------------------------------
# OpenFOAM
# ------------------------------------------------------------

if openfoam_available:


    plt.plot(

        foam_x,

        foam_v,

        "--",

        linewidth=2.5,

        label="OpenFOAM"

    )


# ------------------------------------------------------------
# Ghia
# ------------------------------------------------------------

plt.scatter(

    ghia_x,

    ghia_v,

    s=65,

    facecolors="none",

    edgecolors="black",

    linewidths=1.5,

    label="Ghia et al. (1982)",

    zorder=10

)


plt.xlabel(

    r"$x/L$"

)


plt.ylabel(

    r"$v/U_{lid}$"

)


plt.title(

    r"Horizontal Centreline Grid Sensitivity, $Re=400$"

)


plt.grid()


plt.legend()


plt.tight_layout()


plt.savefig(

    "Grid_Sensitivity_v_Re400.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 21. L2 ERROR VERSUS GRID SIZE
# ============================================================

N_values = np.array(

    [

        result[
            "grid"
        ]

        for result in all_results

    ]

)


u_L2_values = np.array(

    [

        result[
            "u_L2"
        ]

        for result in all_results

    ]

)


v_L2_values = np.array(

    [

        result[
            "v_L2"
        ]

        for result in all_results

    ]

)


plt.figure(

    figsize=(8, 5)

)


plt.semilogy(

    N_values,

    u_L2_values,

    "o-",

    linewidth=2,

    markersize=7,

    label=r"$u$ profile $L_2$ error"

)


plt.semilogy(

    N_values,

    v_L2_values,

    "s-",

    linewidth=2,

    markersize=7,

    label=r"$v$ profile $L_2$ error"

)


plt.xticks(

    N_values,

    [

        "41x41",

        "81x81",

        "129x129"

    ]

)


plt.xlabel(

    "Grid resolution"

)


plt.ylabel(

    r"$L_2$ error"

)


plt.title(

    r"Grid Sensitivity of Centreline Velocity Errors, $Re=400$"

)


plt.grid()


plt.legend()


plt.tight_layout()


plt.savefig(

    "Grid_Sensitivity_L2_Error_Re400.png",

    dpi=300,

    bbox_inches="tight"

)


plt.show()


# ============================================================
# 22. FINAL RECOMMENDATION
# ============================================================

best_result = min(

    all_results,

    key=lambda r: (

        r[
            "u_L2"
        ]

        +

        r[
            "v_L2"
        ]

    )

)


print()
print(
    "==================================================="
)

print(
    "GRID STUDY SUMMARY"
)

print(
    "==================================================="
)


print(

    f"Lowest combined benchmark error: "
    f"{best_result['grid']} x "
    f"{best_result['grid']}"

)


print(

    f"u-profile L2 error: "
    f"{best_result['u_L2']:.6e}"

)


print(

    f"v-profile L2 error: "
    f"{best_result['v_L2']:.6e}"

)


print()
print(
    "Saved output files:"
)

print(
    "1. Grid_Sensitivity_Re400.csv"
)

print(
    "2. Grid_Sensitivity_u_Re400.png"
)

print(
    "3. Grid_Sensitivity_v_Re400.png"
)

print(
    "4. Grid_Sensitivity_L2_Error_Re400.png"
)

print(
    "5. Re400_staggered_41x41_flow.npz"
)

print(
    "6. Re400_staggered_81x81_flow.npz"
)

print(
    "7. Re400_staggered_129x129_flow.npz"
)

print(
    "==================================================="
)