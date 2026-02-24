# Physics-Informed Neural Networks for Lagaris Q4 ODEs

This repository contains a Python implementation of **Physics-Informed Neural Networks (PINNs)** applied to a classic system of coupled ordinary differential equations (ODEs) from Lagaris et al. (1998), commonly referred to as **Problem 4**. The code demonstrates the use of neural networks to approximate solutions of differential equations while enforcing initial conditions, and showcases techniques to improve convergence.

---

## Overview

Physics-Informed Neural Networks (PINNs) leverage the structure of differential equations directly in the loss function during training. This allows neural networks to approximate solutions without requiring traditional discretization methods like finite differences or Runge-Kutta. 

In this project:

- Two coupled ODEs are solved:

dΨ1/dx = cos(x) + Ψ1^2 + Ψ2 - (1 + x^2 + sin(x)^2)
dΨ2/dx = 2*x - (1 + x^2)sin(x) + Ψ1Ψ2

with initial conditions \(\Psi_1(0)=0, \Psi_2(0)=1\).

- Neural networks approximate the solution:

Ψ_hat1(x) = x * N1(x; w)
Ψ_hat2(x) = 1 + x * N2(x; w)

automatically satisfying initial conditions.

- Curriculum learning is implemented to improve convergence:
  - Train first on the simpler domain x in [0,1]
  - Then extend to the full domain (x \in [0,3]

- Automatic differentiation (via PyTorch) is used to compute derivatives for the loss function and perform gradient descent.

---

## Repository Structure

- `pinn_lagaris_q4.ipynb` (or `.py`): Main code implementing the PINN solver.
- Classes:
  - `DataSet`: Generates training points in the domain.
  - `Fitter`: Defines the neural network architecture (one hidden layer, 10 nodes by default).
  - `PinnSolver`: Handles training, evaluation, and diagnostics of the PINN.
- Key functionalities:
  - Training loop with optional live plotting of network output.
  - Residual calculation and plotting.
  - True solution error visualization.
  - Loss monitoring and visualization.
  - Animation of residuals over epochs.

---

## Usage

1. Clone the repository:

```bash
git clone <repo-url>
cd <repo-directory>
