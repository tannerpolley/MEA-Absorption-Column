# Scientific context

repository role: analysis

Updated 2026-12-03. This project studies when thermodynamic and film detail
changes predicted capture and axial temperature, and what numerical effort
resolves those differences. The twelve-state conserved formulation with
trapezoidal CasADi/IPOPT is the runtime default. One-bed and intercooled NCCC
evidence, including K6, K9 and 3A, informs the
[working manuscript](https://github.com/tannerpolley/Publications/tree/main/papers/mea-absorption) (private).
The submitted revision is preserved on its archive branch.

## Agent role

agent role: chemical engineer specializing in reactive CO2 absorption column modeling and numerical methods

Owns absorber integration, transport and film closures, and numerical comparisons on explicitly stated common input bases. The ePC-SAFT Engine owns thermodynamic equations and Amine-Thermodynamics owns fitting and parameter adoption. Preserve conservation, units, species order and exact input identities. Use the twelve-state conserved default for new work where it fits the stated basis, and keep the submitted revision unchanged on its archive branch.

## Terms

- **Formulation:** the balances, state variables, property relations and interphase
  equations solved together. Changing formulation may change physics as well as numerics.
- **Thermodynamic model:** the equations and identified parameter/reaction inputs
  used to obtain phase properties, speciation and chemical potentials.
- **Film model:** the interphase transport closure, including enhancement,
  a frozen conductance profile, or explicitly coupled film equations.
- **Numerical method:** the discretization, integration and nonlinear solution
  choices applied to a specified formulation.
- **Research configuration:** explicit choices of formulation, models, method,
  input basis, initial conditions and numerical settings. A convenient example
  is not the only permitted case.
- **Retained attempt:** inputs, executable identity, returned values, diagnostics
  and failures saved together. Solver convergence does not establish physical accuracy.
- **Promotion:** a reviewed finding selected by the investigator for a durable
  scientific claim. Exploratory notebooks may document preliminary and negative
  results without implying promotion.
- **Submitted revision:** the unchanged document and evidence preserved on its
  archive branch, separate from ongoing research.

## Ownership and scientific comparisons

The Engine owns generic thermodynamic equations, equilibrium and derivatives;
Amine-Thermodynamics owns fitting and parameter adoption; this repository owns
absorber integration, transport/column studies and numerical comparisons.
Identified candidate inputs may be explored without claiming prior validation.
Preserve units, species order, charge, conservation, finite-domain requirements,
failures and exact input identities.

Compare model changes on explicitly stated common input bases. A controlled
closure comparison must hold its other equations and inputs fixed. Capture and
axial temperature assess different aspects of the response. Estimated mobilities,
uncertain thermal references, incomplete convergence and observation ambiguities
remain visible. No selected manuscript case constrains the research program.

## Analysis evidence

[The checked inventory](../../analyses/authority.json) records each study's
reviewed current results, defining inputs, and supporting files. Keep new
runs in ignored `.pse-runs/<study>/<run>/` with their case statuses and
diagnostics. [The analysis index](../../analyses/README.md#store-and-promote-results)
describes promotion and archive recovery.

## Source/data adoption

source/data adoption: zotero
