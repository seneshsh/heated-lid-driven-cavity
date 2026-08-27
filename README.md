# Heated Lid-Driven Cavity Flow

This repository contains the numerical models developed for the study project:

**Numerical Investigation of Forced Convection in a Heated Lid-Driven Cavity Flow Using Python and OpenFOAM**

## Main features

- 2D incompressible lid-driven cavity flow
- Staggered MAC grid
- Projection pressure-velocity coupling
- DCT-based pressure Poisson solution
- Validation against Ghia et al. benchmark data
- Comparison with OpenFOAM
- Passive temperature transport
- Prandtl-number study
- Temperature-dependent thermal conductivity k(T)
- Temperature-dependent specific heat capacity cp(T)
- Temperature-dependent viscosity mu(T)
- Local and average Nusselt-number analysis

## Main study conditions

- Reynolds number: Re = 400
- Final grid: 129 x 129
- Lid velocity: 1.0 m/s
- Cavity length: 0.1 m
- Bottom-wall temperature: 350 K
- Top-wall temperature: 300 K

## Variable-property working fluid

50 vol.% ethylene glycol / water mixture over 300–350 K.

## Software

- Python
- NumPy
- SciPy
- Matplotlib
- OpenFOAM v2412

## Author

Senesh Shehan Wijerathna
