"""
Limit cycle computation by orthogonal collocation (Gauss points) using JAX.

Solves   du/dt = f(u),  u(t+T) = u(t)   by rescaling time, tau = t/T in [0,1]:

    du/dtau = T f(u),   u(0) = u(1),   integral phase condition.

Discretisation (Kuznetsov, "Elements of Applied Bifurcation Theory", 10.2):
  * mesh 0 = tau_0 < ... < tau_N = 1
  * on each subinterval, u^(j) is a degree-m vector polynomial represented by
    its values u_{j,k} at the equidistant points tau_{j,k} = tau_j + (k/m) h_j
  * collocation (10.22) at the m Gauss points of each subinterval
  * continuity  u_{j-1,m} = u_{j,0},  periodicity (10.24)  u_{0,0} = u_{N-1,m}
  * discrete phase condition (10.25)
        sum_{j,i} h_j w_i <u_{j,i}, vdot_{j,i}> = 0
    with Lagrange quadrature weights w_i and vdot the derivative of a
    reference (previous / initial) periodic solution.

Unknowns: u_{j,i} (N*(m+1)*n numbers) and T.
Equations: N*m*n (collocation) + (N-1)*n (continuity) + n (periodicity) + 1
(phase) = N*(m+1)*n + 1.  Solved by Newton's method; the Jacobian is obtained
with JAX forward-mode autodiff (dense solve; the block structure could be
exploited for large problems).
"""
import numpy as np
import jax
import jax.numpy as jnp
from numpy.polynomial import polynomial as P
from numpy.polynomial.legendre import leggauss
from typing import Callable

jax.config.update("jax_enable_x64", True)


# --------------------------------------------------------------------------
# Reference-interval quantities (independent of f and of the mesh)
# --------------------------------------------------------------------------
def collocation_matrices(m):
    """
    On the reference interval [0,1] with equidistant nodes s_k = k/m:
      gauss : (m,)     Gauss points zeta_i (roots of Legendre P_m mapped to [0,1])
      D     : (m,m+1)  D[i,k] = l_k'(zeta_i)   (derivative of Lagrange basis)
      w     : (m+1,)   w[k]   = int_0^1 l_k(s) ds  (quadrature weights)
    """
    nodes = np.arange(m + 1) / m
    # Gauss points (roots of legendre poly)
    x, _ = leggauss(m)
    gauss = 0.5 * (x + 1.0)     # Interval [0, 1]
    D = np.zeros((m, m + 1))
    w = np.zeros(m + 1)
    for k in range(m + 1):
        # k != other index
        others = np.delete(nodes, k)
        # Lagrange polynomial (product of roots)/(product of the differences) 
        coef = P.polyfromroots(others)
        coef = coef / np.prod(nodes[k] - others)
        # Matrix of the coefficients of the derivatives of the Lagrange poly
        D[:, k] = P.polyval(gauss, P.polyder(coef))
        # Quadratures coefficients for the mesh (equispaced)
        # TODO: use the barycentric formulas for l_k and l_k′, which are stable for any node set
        # For now this is good because we are in [0, 1]
        w[k] = P.polyval(1.0, P.polyint(coef)) - P.polyval(0.0, P.polyint(coef))
    return gauss, D, w, nodes


# --------------------------------------------------------------------------
# Solver
# --------------------------------------------------------------------------
class LimitCycleCollocation:
    def __init__(self, f, n, N=20, m=4, mesh=None):
        """
        f    : callable f(u) -> (n,) JAX-traceable vector field (parameters
               can be closed over, e.g. with functools.partial / lambda)
        n    : state dimension
        N    : number of mesh intervals
        m    : degree of polynomial on each interval (= number of Gauss points)
        mesh : optional increasing array of N+1 points with mesh[0]=0, mesh[-1]=1
        """
        self.f, self.n, self.N, self.m = f, n, N, m
        self.mesh = jnp.linspace(0, 1, N + 1) if mesh is None else jnp.asarray(mesh)
        assert len(self.mesh) == N + 1
        gauss, D, w, nodes = collocation_matrices(m)
        h = jnp.diff(self.mesh)
        self.h = jnp.asarray(h)
        self.D = jnp.asarray(D)
        self.w = jnp.asarray(w)
        # all points tau_{j,k}, shape (N, m+1)
        self.tau = self.mesh[:-1, None] + h[:, None] * nodes[None, :]
        self.zeta = self.mesh[:-1, None] + h[:, None] * gauss[None, :]
        self._fv = jax.vmap(jax.vmap(f))                # (N,m+1,n)->(N,m+1,n)
        self._newton_pieces = jax.jit(self._residual_and_jac)

    # ----- packing -------------------------------------------------------
    def pack(self, U, T):
        return jnp.concatenate([jnp.ravel(U), jnp.atleast_1d(T)])

    def unpack(self, z):
        N, m, n = self.N, self.m, self.n
        return z[:-1].reshape(N, m + 1, n), z[-1]

    # ----- residual ------------------------------------------------------
    def residual(self, z, vdot):
        # System of equations 10.22, 24, 25 and continuity
        # To be fed to the newton solver
        U, T = self.unpack(z)
        # u^(j)(zeta_{j,i}) and derivative wrt tau:  (1/h_j) sum_k D[i,k] u_{j,k}
        # U has shape (N, m+1, n), for the expansion we sum over the second index (the subinterval)
        Uz = jnp.einsum("ik,jkn->jin", self.W_interp, U)      # values at Gauss pts
        # Same here, but for the side with the derivative
        dU = jnp.einsum("ik,jkn->jin", self.D, U) / self.h[:, None, None]
        F = jax.vmap(jax.vmap(self.f))(Uz)
        coll = (dU - T * F).ravel()                           # (22) System equation
        # TODO: Bad!! To remove!!
        cont = (U[:-1, -1, :] - U[1:, 0, :]).ravel()          # continuity
        per = U[-1, -1, :] - U[0, 0, :]                       # (24) Periodicity
        # (25): sum_j h_j sum_i w_i <u_ji, vdot_ji>
        phase = jnp.einsum("j,i,jin,jin->", self.h, self.w, U, vdot)
        return jnp.concatenate([coll, cont, per, jnp.atleast_1d(phase)])

    @property
    def W_interp(self):
        # interpolation matrix: values of l_k at Gauss points
        if not hasattr(self, "_W"):
            m = self.m
            nodes = np.arange(m + 1) / m
            gauss = 0.5 * (leggauss(m)[0] + 1.0)
            W = np.ones((m, m + 1))
            for k in range(m + 1):
                for q in range(m + 1):
                    if q != k:
                        W[:, k] *= (gauss - nodes[q]) / (nodes[k] - nodes[q])
            self._W = jnp.asarray(W)
        return self._W

    def _residual_and_jac(self, z, vdot):
        # TODO: optimize with jax.linearize
        r = self.residual(z, vdot)
        J = jax.jacfwd(self.residual)(z, vdot)
        return r, J

    # ----- initial guess helpers ----------------------------------------
    def guess_from_function(self, u: Callable, T):
        """u: callable tau-array(N,m+1) -> states (N,m+1,n)."""
        U = jnp.asarray(u(self.tau))
        return self.pack(U, T)

    # TODO: should use integrator step from integrators
    def guess_from_integration(self, u0, T, steps_per_interval=200):
        """Integrate du/dt=f(u) from u0 over time T (RK4), estimate the period
        from the first return to u0, and sample the trajectory at the mesh points.
        T should cover (a bit more than) one period."""
        f = self.f
        n_steps = steps_per_interval * self.N      # uniform time grid, independent of the mesh
        dt = T / n_steps

        def step(u, _):
            k1 = f(u); k2 = f(u + 0.5 * dt * k1)
            k3 = f(u + 0.5 * dt * k2); k4 = f(u + dt * k3)
            u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            return u, u

        u0 = jnp.asarray(u0, dtype=float)
        _, traj = jax.lax.scan(step, u0, None, length=n_steps)
        traj = jnp.concatenate([u0[None], traj])   # (n_steps+1, n)
        ts = jnp.linspace(0.0, T, n_steps + 1)

        # period estimate: return to the start point = deepest local minimum of
        # |u(t)-u0| after the trajectory has left it
        d = np.asarray(jnp.linalg.norm(traj - u0, axis=1))
        left = np.argmax(d > 0.5 * d.max())
        minima = np.where((d[1:-1] < d[:-2]) & (d[1:-1] <= d[2:]))[0] + 1
        minima = minima[minima > left]
        if len(minima):
            k = minima[np.argmin(d[minima])]
            if d[k] > 0.3 * d.max():
                print("Warning: weak return to u0; the period estimate may be wrong")
            den = d[k - 1] - 2 * d[k] + d[k + 1]
            shift = 0.5 * (d[k - 1] - d[k + 1]) / den if den != 0 else 0.0
            T_est = float((k + shift) * dt)        # parabolic refinement of the minimum
        else:
            print("Warning: no return to u0 within T; using T as the period")
            T_est = float(T)

        # sample the trajectory at the mesh points tau * T_est
        times = jnp.asarray(self.tau) * T_est
        U = jnp.stack([jnp.interp(times, ts, traj[:, i])
                       for i in range(traj.shape[1])], axis=-1)
        # force exact periodic closure of the guess
        U = U.at[-1, -1].set(U[0, 0])
        return self.pack(U, T_est)
    
    # ----- Newton --------------------------------------------------------
    # TODO: should be function from analysis/other module
    def solve(self, z0, tol=1e-6, maxit=50, verbose=True, update_phase_ref=False):
        z = jnp.asarray(z0)
        U, T = self.unpack(z)
        vdot = jax.vmap(jax.vmap(self.f))(U)       # reference derivative
        for it in range(maxit):
            r, J = self._newton_pieces(z, vdot)
            nr = float(jnp.linalg.norm(r, jnp.inf))
            if verbose:
                print(f"  Newton {it:2d}: |res|_inf = {nr:.3e}   T = {float(z[-1]):.10f}")
            if nr < tol:
                break
            # Solving method
            dz = jnp.linalg.solve(J, -r)
            z = z + dz
            if update_phase_ref:
                U, T = self.unpack(z)
                vdot = jax.vmap(jax.vmap(self.f))(U)
        else:
            print("Warning: Newton did not converge")
        return z

    # ----- post-processing ----------------------------------------------
    def solution(self, z):
        U, T = self.unpack(z)
        return np.asarray(U), float(T)

    def evaluate(self, z, n_per_interval=20):
        """Evaluate the piecewise polynomial on a fine grid -> (tau, u)."""
        U, T = self.solution(z)
        m = self.m
        nodes = np.arange(m + 1) / m
        s = np.linspace(0, 1, n_per_interval, endpoint=False)
        L = np.ones((len(s), m + 1))
        for k in range(m + 1):
            for q in range(m + 1):
                if q != k:
                    L[:, k] *= (s - nodes[q]) / (nodes[k] - nodes[q])
        taus, us = [], []
        for j in range(self.N):
            taus.append(self.mesh[j] + self.h[j] * s)
            us.append(L @ U[j])
        taus.append([1.0]); us.append(U[-1, -1][None, :])
        return np.concatenate(taus), np.vstack(us)

    # TODO: should be function from lyapunov module
    def floquet_multipliers(self, z):
        """Monodromy matrix via variational equation (RK4)."""
        U, T = self.unpack(z)
        f = self.f
        u0 = U[0, 0]
        n = self.n

        def rhs(x):
            u, Phi = x[:n], x[n:].reshape(n, n)
            return jnp.concatenate([T * f(u), (T * jax.jacfwd(f)(u) @ Phi).ravel()])

        x = jnp.concatenate([u0, jnp.eye(n).ravel()])
        K = 2000
        dt = 3.0 / K

        def step(x, _):
            k1 = rhs(x); k2 = rhs(x + 0.5 * dt * k1)
            k3 = rhs(x + 0.5 * dt * k2); k4 = rhs(x + dt * k3)
            return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4), None

        x, _ = jax.lax.scan(step, x, None, length=K)
        return np.linalg.eigvals(np.asarray(x[n:].reshape(n, n)))


# --------------------------------------------------------------------------
# Demo
# --------------------------------------------------------------------------
if __name__ == "__main__":
    import os
    import matplotlib.pyplot as plt
    from dyna.flows import hodgkin_huxley

    savedir = os.getcwd() + "/results"

    N = 250
    m = 3

    steps = 200
    lc = LimitCycleCollocation(lambda u: hodgkin_huxley(u, I_ext=25), n=4, N=N, m=m)

    z0_hh = lc.guess_from_integration(u0=jnp.stack([-74, 0, 0.5, 0.8]), T=0.5, steps_per_interval=steps)
    U_guess, _ = lc.solution(z0_hh)
    
    plt.plot(U_guess[:, :, 0].flatten())
    plt.xlabel("x"); plt.ylabel("y")
    plt.show()

    tolext = (1/N)**(2.0*m)
    z = lc.solve(z0_hh, tol=1e-10)
    U, T = lc.solution(z)

    print(f"\nPeriod T = {T:.12f} +- {tolext:.10e}")
    print("Floquet multipliers:", lc.floquet_multipliers(z),
          " (one multiplier = 1, the other inside unit circle -> stable)")

    #z = lc.solve(z0=z0_hh, tol=1e-8, verbose=False)
    _, u = lc.evaluate(z)
    x = np.linspace(0, T, u.shape[0])
    plt.plot(x, u[:, 0]); plt.xlabel("time [s]", fontsize=32); plt.ylabel("Membrane potential [mV]", fontsize=32)
    plt.tick_params(axis='both', which='both', labelsize=24)
    plt.title("Limit cycle", fontsize=32); plt.show() #plt.savefig(savedir + "limit_cycle.png", dpi=720)
    print("saved limit_cycle.png")
