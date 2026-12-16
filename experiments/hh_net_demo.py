import argparse
import matplotlib.pyplot as plt
import itertools as it
import numpy as np
import jax.numpy as jnp
import diffrax as dfx
from diffrax import SaveAt
import sys
import os
cwd = os.getcwd()
sys.path.append(cwd)

from dyna.flows import hodgkin_huxley

# Steps to work with diffrax:
# 0: no type back and forth bewteen numpy/others, all in jax

hhpars = {}

# 1: Function (args argument will be passed via diffeqsolve "args")
rhs = lambda t, z, args: hodgkin_huxley(x=z)

# 2: Initial condition
z0 = jnp.array([-74, 0.2, 0.5, 0.8])

# 3: solver
solver = dfx.Kvaerno5()

# optional (but not for all solvers): stepsize controller
stepsc = dfx.PIDController(rtol=1e-8, atol=1e-8)

# 4: vector field term
term = dfx.ODETerm(rhs)

# 5: savepoints (Important: this are the instants at which the solution is recorded)
saveat = SaveAt(ts=jnp.linspace(0, 0.1, 30000))

sol = dfx.diffeqsolve(
    term,
    solver,
    t0=0,
    t1=10,
    dt0=1e-2,
    y0=z0,
    saveat=saveat,
    args=hhpars,
    max_steps=12000000,
    stepsize_controller=stepsc
)
print(sol.ys)

y = sol.ys.transpose()[0]
x = sol.ts
print(sol.ys.shape, x[0], y[0])

plt.figure()
plt.plot(x, y)
plt.show()
#trajectory_plot()
