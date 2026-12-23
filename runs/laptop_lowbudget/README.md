# Results with less training data

These results were obtained on a laptop (Apple M5, MPS) with 120,000 training shots and 8 epochs. They are kept to compare the effect of the amount of training data. The main results
of the project use 400,000 shots and 12 epochs, and were obtained on a T4 GPU in Colab.

The experiment with different noise structures is not complete here. It has 66 of 72 rows, because it was stopped when the results of the GPU were available.

The two groups of results should not be combined in one table. CUDA and MPS add floating-point numbers in a different order, and the last digits can be different. The script
`src/budget_probe.py` measures the effect of the training data on a single device.
