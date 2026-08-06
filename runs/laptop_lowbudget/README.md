# Laptop low-budget reference run

Apple M5, MPS, 120,000 training shots and 8 epochs. Kept as the lower-budget arm of the
budget comparison, not as the headline result.

Regime B is partial (66 of 72 rows); the run was stopped once the GPU run superseded it.

The headline numbers come from the Colab run at 400,000 shots and 12 epochs on a T4. The
difference between the two is the training-budget effect, measured across runs rather than
argued. `src/budget_probe.py` measures the same thing within a single run.

Do not mix rows from here with the GPU results in one table. CUDA and MPS differ in
floating-point reduction order, so the two are internally consistent but not directly
comparable at the last digit.
