# HRRH ; Asymptotic Growth Engine

A combinatorial engine for asymptotic growth analysis based on
string rewriting and Hardy fields.  
The system decides asymptotic dominance of elementary functions
(polynomials, exponentials, weak exponentials, factorials,
iterated logarithms, …) in **microseconds** - roughly **140× faster**
than SymPy’s Gruntz algorithm.

## Reference

https://osf.io/2wtz9

This implementation accompanies the following papers:

- **CRSG** : *A Convergent String Rewriting System for Asymptotic Growth Classes* (the original framework, first code base).  
- **ECSR** : *Extending a Convergent String Rewriting System … to Weak Exponentials, Quasi‑Polynomials, and Sums* (extended tiers, α(n), log*, convergent functions).  
- **SMCE** : *Supplementary Material: Comprehensive Evaluation of HRRH on a 1000‑Function Asymptotic Benchmark* (empirical validation on 1000 pairs; 100 % accuracy on 767 valid comparisons).

## Installation

```bash
pip install git+https://github.com/HesamAhadi/HRRH-asymptotic-engine.git
