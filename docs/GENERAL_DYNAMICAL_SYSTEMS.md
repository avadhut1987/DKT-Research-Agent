# General dynamical-systems research architecture

The application is evolving from a DKT-focused research assistant into a general
dynamical-systems research environment. DKT remains a first-class, fully supported
model and retains its Julia engine, quantum workflows, existing research records,
and model-specific diagnostics.

## System inputs

A system may be described by:
- mathematical equations and a parameter dictionary;
- an implementation supplied by the user or an explicitly trusted adapter;
- trajectory or observable data;
- a scholarly source URL (for example, an arXiv or DOI record).

Equation strings and uploaded source files are treated as research material, not
automatically executed. The agent must never use `eval`, dynamically import
untrusted code, or silently execute a downloaded repository. Executable analysis
requires a reviewed adapter with a declared state schema and numerical contract.

## Six investigation categories

1. **Birkhoff ergodicity diagnostics** — compare time averages and invariant-measure
   averages for specified observables and sampling protocols.
2. **Dense trajectory exploration** — quantify finite-resolution coverage of an
   explicitly defined state-space region.
3. **Weak mixing diagnostics** — investigate finite-record Cesàro correlation
   behaviour for specified observables.
4. **Strong mixing diagnostics** — investigate finite-partition mixing coefficients
   over specified lags and ensembles.
5. **K-system diagnostics** — estimate entropy only with a justified partition or
   entropy method; positive finite-resolution estimates do not establish the K property.
6. **Bernoulli diagnostics** — examine symbolic block statistics and independence
   indicators relative to a declared generating representation.

The measure-theoretic implication chain is
`Bernoulli => K => strong mixing => weak mixing => ergodicity`.
Dense exploration is a separate topological/geometric question, not a rung in this
hierarchy.

## Evidence labels

Every result must be marked as mathematically established, numerically supported,
inconclusive, not applicable, or not implemented. Finite data cannot prove
topological density, ergodicity, weak/strong mixing, the K property, or Bernoulli
isomorphism.

## Trusted simulation adapters

The adapter registry is the execution boundary. Built-in, reviewed examples currently
include the standard map, Arnold cat map, logistic map, tent map, circle map,
harmonic oscillator, Lorenz flow, Rössler flow, and driven Duffing oscillator.
The continuous-time examples use a fixed-step fourth-order Runge–Kutta integrator;
step-size sensitivity should be checked for each application.
A trusted project developer can register another adapter against the documented
call contract. User-pasted code and code retrieved from a URL are stored and
reviewed as text; they are never dynamically imported or executed.

A trajectory adapter must return exactly $N+1$ finite state vectors for $N$ steps,
including the supplied initial state at index zero. The registry validates the
shape, dimension and finite values before saving a CSV record.

## Generic finite-data diagnostics

For an ensemble CSV with a trajectory identifier column, the general engine
supports coordinate-resolved Birkhoff-average comparisons and generic weak-mixing
correlation screens, given justified invariant-measure coordinate means. A
user-declared bounded partition supports finite-partition strong-mixing alpha
screens (currently limited to at most 16 cells for exact finite-algebra
maximization). Symbolic partition screens report block entropies and lagged
mutual information for K-system and Bernoulli investigations.

These diagnostics do not silently assume spherical geometry or uniform area
measure. Every state-space bound, periodic coordinate, invariant mean, partition,
trajectory grouping and sampling convention must be supplied or justified.

## Generality boundary

The shared interface defines system metadata, validates input, and reports which
tests are applicable. Each numerical method must declare its assumptions, required
invariant measure, state-space metric, partition, observables, and sampling protocol.
A model-specific adapter is required when the dynamics cannot be safely and
reliably reconstructed from supplied data. No generic test may silently assume
the unit sphere, uniform area measure, or DKT parameter conventions.
