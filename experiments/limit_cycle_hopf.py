from dyna.analysis.limit_cycle_collocation import LimitCycleCollocation
from dyna.flows import hopf
import os
import jax.numpy as jnp
import numpy as np
import matplotlib.pyplot as plt

cwd = os.getcwd() + "/results"

def logfit_and_graph(deltas, errors):
    # Data
    delta = np.array(deltas)
    error_N = np.array(errors)

    # Log-log linear fit with covariance matrix
    coeff, cov = np.polyfit(np.log(delta), np.log(error_N), 1, cov=True)

    p, log_A = coeff

    # Parameter uncertainties
    p_err, log_A_err = np.sqrt(np.diag(cov))

    A = np.exp(log_A)
    A_err = A * log_A_err

    print(f"A = ({A:.3e} ± {A_err:.3e})")
    print(f"Scaling exponent p = {p:.4f} ± {p_err:.4f}")

    # Fitted curve
    delta_fit = np.logspace(np.log10(delta.min()),
                            np.log10(delta.max()), 200)
    error_fit = A * delta_fit**p

    # Plot
    fig, ax = plt.subplots(figsize=(7, 6))

    ax.loglog(delta, error_N, 'o', markersize=8,
            label='Numerical data')

    ax.loglog(delta_fit, error_fit, '--',
            label=fr'Fit: $A(\delta/\delta_0)^{{{p:.2f}}}$')

    ax.set_xlabel(r"$\Delta t$", fontsize=32)
    ax.set_ylabel(r'$|\Delta T|/T_0$', fontsize=32)
    ax.tick_params(axis='both', which='both', labelsize=24)

    ax.legend(fontsize=32)
    ax.grid(True, which='both', alpha=0.3)

    plt.tight_layout()
    plt.show()


# Hopf normal form: r' = r(1 - r^2), theta' = 1  -> circle r=1, T = 2 pi
hopf_ms = [2, 3, 4]
hopf_Ns = [4, 8, 16, 32]
periods = np.zeros((len(hopf_ms), len(hopf_Ns)))

# Runs at fixed N
guess_r = 2
guess_t = 3
guess_omega = guess_t
with open(cwd + "/hopf_periods.txt", "w") as out_file:
    for i, m in enumerate(hopf_ms):
        for j, N in enumerate(hopf_Ns):
            lc = LimitCycleCollocation(hopf, n=2, N=N, m=m)

            hopf_guess = lambda tau: jnp.stack([guess_r * jnp.cos(guess_omega * tau),
                                        guess_r * jnp.sin(guess_omega * tau)], axis=-1)
            
            z0 = lc.guess_from_function(hopf_guess, T=guess_t)
            print("Hopf normal form, m =", m, ", N =", N, "\n")
            z = lc.solve(z0, tol=0.1*((1/N)**(2.0*m)))
            U, T = lc.solution(z)
            if (N == 32):
                _, u = lc.evaluate(z, 30)
                plt.plot(u[:, 0], u[:, 1])
                plt.scatter(U[:, :, 0].flatten(), U[:, :, 1].flatten(), c='red', marker='o')
                plt.xlabel("x", fontsize=32); plt.ylabel("y", fontsize=32)
                plt.title("Limit cycle", fontsize=32)
                plt.tick_params(axis='both', which='both', labelsize=24)
                plt.show()

            print(f"T = {T:.12f}  (exact 2*pi = {2*np.pi:.12f})")
            print("max | |u|-1 | =", np.abs(np.linalg.norm(U, axis=-1) - 1).max())
            periods[i, j] = T
            value = T / (2 * np.pi) - 1
            mantissa, exponent = f"{value:.4e}".split("e")
            out_file.write(rf"${mantissa} \cdot 10^{{{int(exponent)}}}$" + "\n")
            
for i in range(len(hopf_ms)):
    logfit_and_graph(1/np.array(hopf_Ns)[::-1], np.abs(periods[i, :]/(2*np.pi) - 1)[::-1])
