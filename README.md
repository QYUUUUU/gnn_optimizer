# GNN-OFFO: Multilevel & Bound-Constrained Optimization

This repository contains a PyTorch-based implementation of the optimization frameworks proposed by Serge Gratton, Alena Kopaničáková, and Philippe L. Toint. The project explores **Objective-Function-Free Optimization (OFFO)**, **Multilevel methods**, and **Domain Decomposition** applied to Graph Neural Networks (GNNs) and non-convex landscapes.

## 🔬 Research Context

This implementation is based on the following research:

1. **Multilevel OFFO (2023):** Introduces a "blind" optimization strategy that ignores exact objective function values, utilizing a multilevel hierarchy to escape local minima in noisy environments. 
   - [SIAM Journal on Optimization, 33(4)](https://epubs.siam.org/doi/10.1137/22M1514339)
2. **Recursive Bound-Constrained AdaGrad (2025):** Extends the framework to include bound constraints and Domain Decomposition, allowing for scalable, parallel optimization in large-scale scientific computing.
   - [arXiv:2507.11513](https://arxiv.org/abs/2507.11513)

---

## 🚀 Key Features

* **Objective-Function-Free (OFFO):** Optimization relies purely on gradient history, significantly reducing the computational cost per step by skipping function evaluations.
* **Multilevel Smoothing:** Implements a two-phase training loop (Macro and Micro) to navigate complex, noisy landscapes.
* **Dynamic Domain Decomposition:** Slices massive optimization problems into a variable $N \times N$ grid of subdomains, each handled by a localized parallel hiker.
* **Bound Constraints:** Explicit "Electric Fences" that keep parameters within a physically valid domain via projection.

---

## 🛠 Project Structure

The repository is organized into two primary experiments:

### 1. `gnn_comparison.py`
A high-scale benchmark comparing a **Custom OFFO Optimizer** against **Standard Adam** on a GNN with 8,000 nodes. 
* **Scenario:** Simulates a weather sensor network with heterogeneous density and "hurricane-style" sensor noise.
* **Result:** Demonstrates superior noise resilience and a ~70% reduction in optimization step latency.

### 2. `landscape_optimization.py`
A visualization of **Dynamic Domain Decomposition** on a non-convex trigonometric landscape.
* **Scenario:** Slices a continuous map into a user-defined `grid_size` and deploys parallel hikers.
* **Logic:** Hikers use bound constraints to stay within their assigned quadrants while navigating a multilevel (smoothed to noisy) surface.

---

## 📈 Performance & Update Rules

The custom optimizer implements the recursive update rule for AdaGrad without momentum, restricted by the feasible set $\Omega$:

$$G_t = G_{t-1} + g_t \odot g_t$$
$$x_{t+1} = \text{Proj}_{\Omega} \left( x_t - \frac{\eta}{\sqrt{G_t} + \epsilon} \cdot g_t \right)$$

By removing the need for objective evaluations $f(x)$, the implementation achieves significantly higher throughput in High-Performance Computing (HPC) environments.

---

## 💻 Requirements

* Python 3.8+
* PyTorch
* NumPy
* Matplotlib
* SciPy

## 🔗 References

* [1] Gratton, S., Kopaničáková, A., & Toint, P. L. (2023). *Multilevel objective-function-free optimization with an application to neural networks training*. [DOI: 10.1137/22M1514339](https://epubs.siam.org/doi/10.1137/22M1514339)
* [2] Gratton, S., Kopaničáková, A., & Toint, P. L. (2025). *Recursive bound-constrained adagrad with applications to multilevel and domain decomposition minimization*. [arXiv:2507.11513](https://arxiv.org/abs/2507.11513)