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

## Generality boundary

The shared interface defines system metadata, validates input, and reports which
tests are applicable. Each numerical method must declare its assumptions, required
invariant measure, state-space metric, partition, observables, and sampling protocol.
A model-specific adapter is required when the dynamics cannot be safely and
reliably reconstructed from supplied data. No generic test may silently assume
the unit sphere, uniform area measure, or DKT parameter conventions.
