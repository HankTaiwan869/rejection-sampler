# rejection-sampler
A lightweight Python package for validating rejection sampling setups and computing the optimal rejection constant (`M`).
The package supports both callable Python functions and symbolic SymPy expressions for target and proposal probability density functions (PDF).

In rejection sampling, optimal `M` is the smallest constant such that, for all x in the target support:

target_pdf(x) <= `M` * proposal_pdf(x)

# Installation
```bash
pip install rejection-sampler
```
or
```bash
uv add rejection-sampler
```

For optional Matplotlib support, use `pip install "rejection-sampler[plot]"` or `uv add "rejection-sampler[plot]"`.

# Usage
Import the function:
```python
from rejection_sampler import find_optimal_M
```
The function supports two ways of PDF definition: *callable input* and *symbolic input* (with SymPy). Sumbolic input is generally preferred. When calling the function, 4 arguments must be provided: target_pdf, target_support, proposal_pdf, proposal_support.
## Example 1: Callable input
```python
def target_pdf(x):
    return 2 * x if 0 <= x <= 1 else 0.0


def proposal_pdf(x):
    return 1.0 if 0 <= x <= 1 else 0.0


M = find_optimal_M(
    target_pdf=target_pdf,
    target_support=(0.0, 1.0),
    proposal_pdf=proposal_pdf,
    proposal_support=(0.0, 1.0),
)

print(M)
```
## Example 2: SymPy input
```python
import sympy as sp

x = sp.Symbol("x", real=True)

target_pdf = 2 * x
proposal_pdf = sp.Integer(1)

M = find_optimal_M(
    target_pdf=target_pdf,
    target_support=(0, 1),
    proposal_pdf=proposal_pdf,
    proposal_support=(0, 1),
)

print(M)
```

# Infinite support
Use `np.inf` or `-np.inf` for infinite endpoints. The numerical search starts near the target’s main mass and expands each infinite tail independently.

```python
import numpy as np
from rejection_sampler import find_optimal_M


def target_pdf(x):
    return np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)


def proposal_pdf(x):
    return 1.0 / (np.pi * (1 + x * x))


M = find_optimal_M(
    target_pdf=target_pdf,
    target_support=(-np.inf, np.inf),
    proposal_pdf=proposal_pdf,
    proposal_support=(-np.inf, np.inf),
)

print(M)
```


# Visual check
For sanity checks, plot the target and the scaled proposal with `plot_check()`.

```python
import matplotlib.pyplot as plt
from rejection_sampler import plot_check

support = (-np.inf, np.inf)
ax = plot_check(target_pdf, support, proposal_pdf, support, M, xlim=(-5, 5))
plt.show()
```

`plot_check()` returns a Matplotlib `Axes`. It defaults to the target support. For unbounded targets, supply a finite `xlim`.

![Illustrations](https://raw.githubusercontent.com/HankTaiwan869/rejection-sampler/main/plots/demonstration.png)

*Check if the scaled proposal density envelops the target density.*


# Parameters
- `target_pdf`: target probability density function, either callable or SymPy expression
- `target_support`: support of the target PDF
- `proposal_pdf`: proposal probability density function, either callable or SymPy expression
- `proposal_support`: support of the proposal PDF
- `error`: numerical tolerance for validation and tail stabilization (default `1e-6`)

# What works and what may not

The [test results](tests/README.md) cover smooth, piecewise and mixed densities on finite and infinite intervals. SymPy can establish the exact supremum when it resolves the extrema and limits.

Finding the supremum numerically is inherently difficult, especially over infinite support. A `RuntimeWarning` is issued whenever the algorithm returns a numerical estimate, since it cannot guarantee that the global supremum has been found. **Check that the envelope holds before sampling.** An underestimated `M` can bias the sample.

`ScipyFailedError` means the numerical search was inconclusive. `PDFValidationError` indicates an invalid PDF, incompatible support or a proven failure of the envelope condition.

Use stable formulas because the PDFs may be evaluated far into the tails. For example, compute the standard logistic density as `z / (1 + z)**2` with `z = np.exp(-abs(x))` to avoid overflow.

# Release 1.0.0

- **Breaking change** — `bounds` is deprecated and no longer needed. Simply remove it from existing calls. (Fixed search windows could miss tail maxima, so the search now expands each infinite tail automatically.)
- Improved PDF validation and checks at endpoints, shared zeros and piecewise joins.
- Added warnings for numerical estimates and explicit errors for unresolved tail growth.

# Source code
- GitHub: https://github.com/HankTaiwan869/rejection-sampler
- Issues are welcome.

# License
This project is licensed under the MIT License.