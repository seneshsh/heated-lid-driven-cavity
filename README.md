# Heated Lid-Driven Cavity Flow

This repository contains a Python finite difference solver for a two-dimensional heated lid-driven cavity flow.

## Current features

- 2D incompressible Navier-Stokes equations
- Pressure Poisson equation
- Heat transfer equation
- Forward Euler time stepping
- Finite difference discretization
- Convergence residuals

## Current limitations

- First-order convection scheme
- Simple Jacobi pressure solver
- Constant material properties
- No Boussinesq buoyancy term yet
- No conjugate heat transfer yet

## Next steps

- Add Boussinesq approximation
- Add grid convergence study
- Compare with OpenFOAM
- Improve documentation
