# General Dynamical Systems Engine

Agent AI is being extended from a DKT-centred research assistant into a
system-independent dynamical-systems research environment. DKT remains a
first-class, fully supported specialist system.

## Accepted mathematical input

The declarative interface accepts discrete maps and continuous-time ODE
vector fields. Supply one expression for each state coordinate. Expressions
are evaluated by a restricted mathematical expression interpreter; arbitrary
Python source code is never executed by this interface.

For example, the standard map can be entered as

```text
kind: map
state variables: theta, p
parameters: K = 0.9
theta' = (theta + p + K*sin(theta)) % (2*pi)
p' = p + K*sin(theta)
```

A continuous-time system can be entered as

```text
kind: flow
state variables: x, y, z
parameters: sigma = 10, rho = 28, beta = 2.6666666667
x' = sigma*(y-x)
y' = x*(rho-z)-y
z' = x*y-beta*z
```

The Streamlit workspace provides editable model templates for the standard
map, Arnold cat map, logistic map, tent map, circle map, harmonic oscillator,
Lorenz flow, Rössler flow, and driven Duffing oscillator. Templates prefill
equations, parameters, initial conditions, and contextual state-space notes;
they remain editable and do not imply that the stated invariant-measure note
is sufficient for every ergodic diagnostic. Users can select a custom model
and define another discrete map or ODE using the same restricted expression
language.

The expression engine supports arithmetic, powers, parentheses, the constants
`pi` and `e`, and a documented allow-list of elementary mathematical
functions. It rejects attribute access, indexing, imports, arbitrary calls,
and other Python syntax.

## Six independent finite-data investigation groups

1. **Birkhoff averages:** observable-wise time averages, running-average
   checkpoints, and block-average variation.
2. **Dense trajectory exploration:** finite-resolution partition coverage
   relative to explicit state-space bounds or, when unavailable, observed
   extrema. Observed-extrema bounds are descriptive and cannot establish
   global phase-space coverage.
3. **Weak-mixing indicators:** finite-record autocorrelation and Cesàro
   diagnostics for tested coordinate observables.
4. **Strong-mixing indicators:** finite-partition dependence diagnostics.
   A true alpha-mixing coefficient involves past/future sigma-algebras and a
   supremum over measurable events; the current one-time finite-partition
   dependence proxy is not that full coefficient.
5. **K-system indicators:** finite-partition entropy and block diagnostics.
   Positive entropy for one partition is not a proof of the K-property.
6. **Bernoulli indicators:** finite symbolic block/dependence diagnostics.
   These do not prove Bernoulli isomorphism.

These categories are separate analyses, not a numerical classifier. A finite
trajectory cannot prove dense-orbit existence, Birkhoff almost-everywhere
convergence, weak or strong mixing, the K-property, or Bernoulli behaviour.

## Input provenance and execution policy

Every system definition should retain its equations, parameters, coordinate
conventions, time step, initial conditions, source URL or uploaded-file
reference, and numerical settings. A paper link is a source to inspect, not
permission to infer missing equations or execute arbitrary code. Equations
extracted from papers must be shown to the user for confirmation when
interpretation, notation, or conventions are ambiguous.

Uploaded source code is treated as untrusted. The declarative equation
interface does not execute it. A future adapter for external code must be
explicitly reviewed, isolated, resource-limited, and separately authorized.

## Scientific status labels

Use **Mathematically established**, **Numerically supported**, **Inconclusive**,
**Not applicable**, and **Not implemented** precisely. The current generic
trajectory diagnostics are finite-data evidence only; they must not produce a
mathematical certification label.
