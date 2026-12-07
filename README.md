# Mean size of an extremal cluster of the two-dimensional discrete Gaussian free field

Yitzchak Shmalo

`main.tex` and `main.pdf` are the paper. `code/` holds the programs behind Section 6 and `expected/` their outputs:

- `OPENBLAS_NUM_THREADS=1 python code/tilt_mc.py 24 40000 2` evaluates the potential kernel by quadrature, forms the covariance of the field on the box of radius 24, and checks the score tilt with 40,000 Gaussian draws (seed 2). Output: `expected/tilt_mc_R24.txt`.
- `OPENBLAS_NUM_THREADS=1 python code/rerooting_mc.py ident 7 120` tests the rerooting identity at R = 6 with 6,000,000 draws (seed 7), giving Table 1. Output: `expected/rerooting_mc_R6.txt`.

Both runs reproduce the Monte Carlo lines of the expected files exactly; the floating-point diagnostic lines agree to about 1e-14 across NumPy builds, and the timing fields differ. The scripts need Python 3 with NumPy and SciPy.
