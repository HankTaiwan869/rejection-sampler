# Tests Overview

Below is the complete list of all tests used to evaluate the correctness of the package. The **160 tests** cover callable and symbolic PDFs across bounded and infinite supports, common distributions, mixtures, piecewise densities, challenging tail behavior, invalid inputs, and impossible rejection-sampling proposals.

Each numeric result is the expected rejection constant $M$. Normal and lognormal parameters give the mean and standard deviation on the normal scale. Exponential and gamma parameters use rates. Cauchy and Laplace take a scale and default to location zero. $U(a,b)$ is uniform on $[a,b]$, and $T(a,b)$ is a symmetric triangular density on that interval. $\phi$ and $\Phi$ are the standard normal PDF and CDF.


## [Original tests](test_find_optimal_M.py)

- Tests before version 1.0.0 for basic testing

| Input | Proposal PDF | Target PDF | Expected result | Pass/fail |
|---|---|---|---|:---:|
| SymPy | $U(0,1)$ | $2x$ | $2$ | ✅ |
| SymPy | Beta(2, 2) | Beta(3, 2) | $2$ | ✅ |
| SymPy | $U(0,1)$ | Beta(3, 3) | $15/8$ | ✅ |
| SymPy | Beta(2, 2) | Beta(4, 2) | $10/3$ | ✅ |
| Callable | $U(0,1)$ | $T(0,1)$ | $2$ | ✅ |
| Callable | Cauchy(1) | Normal(0, 1) | $\sqrt{2\pi/e}$ | ✅ |
| Callable | Laplace(1) | Exponential(1) | $2$ | ✅ |
| Callable | Beta(2, 2) | $T(0,1)$ | $4/3$ | ✅ |
| Callable | $U(0,1)$ | $2x$ | $2$ at $x=1$ | ✅ |
| Callable | $U(0,1)$ | $1+\sin(20\pi x)/2$ | $3/2$ | ✅ |
| SymPy | $U(0,1)$ | $3x-1/2$ | `PDFValidationError` (negative target) | ✅ |
| SymPy | $U(0,1)$ | $2$ | `PDFValidationError` (target mass) | ✅ |
| SymPy | $U(0,1)$ | $-1$ for $x<1/4$, then $5/3$ | `PDFValidationError` (negative target) | ✅ |
| Callable | $2$ | $3x^2$ | `PDFValidationError` (proposal mass) | ✅ |
| Callable | $3x-1/2$ | $U(0,1)$ | `PDFValidationError` (negative proposal) | ✅ |
| SymPy | $2x$ on $[0,1/2]$ | $U(0,1)$ | `PDFValidationError` (support) | ✅ |
| SymPy | $2x$ | $U(0,1)$ | `PDFValidationError` (proposal zero) | ✅ |
| SymPy | Cauchy(1) | Skew-normal, $2\phi(x)\Phi(x)$ on $\mathbb R$ | Positive, finite $M$ | ✅ |
| SymPy | Exponential(1/2) | Inverse Gaussian, $\mu=\lambda=1$ | Positive, finite $M$ | ✅ |
| Callable | Cauchy(1) | Generalized normal, shape $3/2$, scale 1 | Positive, finite $M$ | ✅ |

## [Reference tests](test_reference_cases.py)

- Added in version 1.0.0 for more comprehensive testing.

- Each of the 61 pairs runs with both input types at seed 0. P07 and P10 also run with callable inputs at seeds 1–9, giving 140 checks. The relative tolerance for finite results is $10^{-6}$.

### Worked examples

| ID | Proposal PDF | Target PDF | Expected result | Callable | SymPy |
|---|---|---|---|:---:|:---:|
| W01 | $U(0,1)$ | Beta(2, 2) | $3/2$ | ✅ | ✅ |
| W02 | Exponential(1) | $U(0,1)$ | $e$ | ✅ | ✅ |
| W03 | Exponential(1/2) | Gamma(2, 1) | $4/e$ | ✅ | ✅ |
| W04 | Exponential(1) | Half-normal, scale 1 | $\sqrt{2e/\pi}$ | ✅ | ✅ |
| W05 | Laplace(1) | Normal(0, 1) | $\sqrt{2e/\pi}$ | ✅ | ✅ |
| W06 | Cauchy(1) | Normal(0, 1) | $\sqrt{2\pi/e}$ | ✅ | ✅ |
| W07 | Student $t_2$ | Normal(0, 1) | $3\sqrt{3}\,\phi(1)$ | ✅ | ✅ |
| W08 | $3e^{-3(x-3)}$ on $[3,\infty)$ | Normal(0, 1) truncated to $[3,\infty)$ | $\phi(3)/(3\Phi(-3))$ | ✅ | ✅ |

### Bounded intervals

| ID | Proposal PDF | Target PDF | Expected result | Callable | SymPy |
|---|---|---|---|:---:|:---:|
| B01 | $U(0,1)$ | $U(0,1)$ | $1$ | ✅ | ✅ |
| B02 | $U(-2,4)$ | $U(-1,2)$ | $2$ | ✅ | ✅ |
| B03 | $U(0,1)$ | Beta(2, 1) | $2$ | ✅ | ✅ |
| B04 | $U(0,1)$ | Beta(1, 3) | $3$ | ✅ | ✅ |
| B05 | $U(0,1)$ | Beta(2, 5) | $1536/625$ | ✅ | ✅ |
| B06 | Beta(2, 2) | Beta(4, 3) | $40/27$ | ✅ | ✅ |
| B07 | Beta(1/2, 1/2) | $U(0,1)$ | $\pi/2$ | ✅ | ✅ |
| B08 | $U(-1,1)$ | Semicircle of radius 1 at zero | $4/\pi$ | ✅ | ✅ |
| B09 | Normal(0, 1) | Normal(0, 1) truncated to $[-1,1]$ | $1/(2\Phi(1)-1)$ | ✅ | ✅ |
| B10 | $U(-\pi,\pi)$ | Von Mises, location 0 and concentration 2 | $e^2/I_0(2)$ | ✅ | ✅ |

### Positive variables

| ID | Proposal PDF | Target PDF | Expected result | Callable | SymPy |
|---|---|---|---|:---:|:---:|
| P01 | Exponential(1) | Exponential(2) | $2$ | ✅ | ✅ |
| P02 | Exponential(1/2) | Gamma(3/2, 1) | $4/\sqrt{\pi e}$ | ✅ | ✅ |
| P03 | Gamma(2, 1) | Gamma(3, 2) | $4/e$ | ✅ | ✅ |
| P04 | Gamma(2, 1/4) | Gamma(2, 1/2) | $4$ | ✅ | ✅ |
| P05 | Exponential(1) | Weibull, shape 2 and scale 1 | $2$ | ✅ | ✅ |
| P06 | Half-normal, scale $\sqrt{2}$ | Rayleigh, scale 1 | $\sqrt{2\pi/e}$ | ✅ | ✅ |
| P07 | $1/x^2$ on $[1,\infty)$ | $3/x^4$ on $[1,\infty)$ | $3$ | ✅ × 10 | ✅ |
| P08 | Lognormal(0, 2) | Lognormal(0, 1) | $2$ | ✅ | ✅ |
| P09 | Exponential(1/2) | Inverse Gaussian, $\mu=\lambda=1$ | $\sqrt{54/(\pi e)}$ | ✅ | ✅ |
| P10 | Half-Cauchy, scale 1 | $F(2,2)$ | $\pi/2$ | ✅ × 10 | ✅ |

### Real line

| ID | Proposal PDF | Target PDF | Expected result | Callable | SymPy |
|---|---|---|---|:---:|:---:|
| R01 | Normal(0, 2) | Normal(0, 1) | $2$ | ✅ | ✅ |
| R02 | Normal(0, 2) | Normal(1, 1) | $2e^{1/6}$ | ✅ | ✅ |
| R03 | Cauchy(2) | Cauchy(1) | $2$ | ✅ | ✅ |
| R04 | Cauchy(1) | Cauchy(2) | $2$ | ✅ | ✅ |
| R05 | Laplace(1) | Standard logistic | $2$ | ✅ | ✅ |
| R06 | Standard logistic | Standard Gumbel for maxima | $4/e$ | ✅ | ✅ |
| R07 | Normal(0, 1) | Skew-normal, $2\phi(x)\Phi(2x)$ | $2$ | ✅ | ✅ |
| R08 | Laplace(1) | Generalized normal, shape $3/2$, scale 1 | $3e^{4/27}/(2\Gamma(2/3))$ | ✅ | ✅ |
| R09 | Laplace(1) | Laplace(1) shifted right by 1 | $e$ | ✅ | ✅ |
| R10 | Cauchy(1) | Student $t_2$ | $2\pi/(3\sqrt{3})$ | ✅ | ✅ |

### Suprema approached in the tails

| ID | Proposal PDF | Target PDF | Expected result | Callable | SymPy |
|---|---|---|---|:---:|:---:|
| T01 | $(1+x)^{-2}$ on $[0,\infty)$ | $3x^2/(1+x)^4$ on $[0,\infty)$ | $3$ | ✅ | ✅ |
| T02 | $e^x$ on $(-\infty,0]$ | $2e^x(1-e^x)$ on $(-\infty,0]$ | $2$ | ✅ | ✅ |
| T03 | Student $t_2$, scale 1 | Student $t_2$, scale 3 | $9$ | ✅ | ✅ |
| T04 | Standard logistic | Standard logistic shifted right by $\log 3$ | $3$ | ✅ | ✅ |

### Mixtures and piecewise densities

| ID | Proposal PDF | Target PDF | Expected result | Callable | SymPy |
|---|---|---|---|:---:|:---:|
| M01 | $U(0,1)$ | $T(0,1)$ | $2$ | ✅ | ✅ |
| M02 | Beta(2, 2) | $T(0,1)$ | $4/3$ | ✅ | ✅ |
| M03 | $U(0,1)$ | Heights $1/2,2,1$ on $[0,1/2),[1/2,3/4),[3/4,1]$ | $2$ | ✅ | ✅ |
| M04 | $U(0,2)$ | $\frac13 T(0,1)+\frac23 T(1,2)$ | $8/3$ | ✅ | ✅ |
| M05 | $U(0,1)$ | Equal mixture of Beta(2, 5) and Beta(5, 2) | $5/4$ | ✅ | ✅ |
| M06 | Equal mixture of Normal(−2, 1) and Normal(2, 1) | Same components with weights $1/4,3/4$ | $3/2$ | ✅ | ✅ |

### Proposals with no finite envelope

For N04–N08, SymPy establishes an unbounded ratio and raises `PDFValidationError`. The callable search raises `ScipyFailedError` because the ratio fails to stabilize at zero (N04) or keeps growing in the tails (N05–N08).

| ID | Proposal PDF | Target PDF | Expected result | Callable | SymPy |
|---|---|---|---|:---:|:---:|
| N01 | $U(0,1/2)$ | $U(0,1)$ | `PDFValidationError` (support) | ✅ | ✅ |
| N02 | Exponential(1) | Normal(0, 1) | `PDFValidationError` (support) | ✅ | ✅ |
| N03 | $U(0,1)$ | Beta(1/2, 1/2) | `PDFValidationError` (ratio) | ✅ | ✅ |
| N04 | Beta(3, 2) | Beta(2, 2) | Unbounded at zero | ✅ | ✅ |
| N05 | Exponential(1) | Gamma(2, 1) | Unbounded right tail | ✅ | ✅ |
| N06 | Exponential(2) | Exponential(1) | Unbounded right tail | ✅ | ✅ |
| N07 | Normal(0, 1) | Normal(1, 1) | Unbounded right tail | ✅ | ✅ |
| N08 | Normal(0, 1) | Cauchy(1) | Unbounded in both tails | ✅ | ✅ |
| N09 | Equal mixture of $T(0,1)$ and $T(1,2)$ | $U(0,2)$ | `PDFValidationError` (ratio) | ✅ | ✅ |

### Invalid densities on the unit interval

| ID | Proposal PDF | Target PDF | Expected result | Callable | SymPy |
|---|---|---|---|:---:|:---:|
| V01 | $U(0,1)$ | $x$ | `PDFValidationError` (target mass) | ✅ | ✅ |
| V02 | $6x$ | $U(0,1)$ | `PDFValidationError` (proposal mass) | ✅ | ✅ |
| V03 | $U(0,1)$ | $4x-1$ | `PDFValidationError` (negative target) | ✅ | ✅ |
| V04 | $3-4x$ | $U(0,1)$ | `PDFValidationError` (negative proposal) | ✅ | ✅ |


## Sources
- Seefeld & Linder – Statistics Using R with Biological Examples
- Peng – Advanced Statistical Computing, §6.3 Rejection Sampling
- University of Illinois Chicago – STAT 451, Exam 2 Solutions, Spring 2015
- Goodman – Lecture Notes on Monte Carlo Methods – Simple Sampling
- Norwegian University of Science and Technology – Lecture 5 – Rejection Sampling
- University of Crete – Chapter 3 – Sampling Methods
- McCulloch – Truncated Normals Using Rejection Sampling
- Other tests were independently developed.