from dyna.dynsys import VarSpec, DynamicalSystem, connect
from dyna.integrators import make_threshold_condition


def izhikevich_neuron(name="", suffix="", a=None, b=None, t_1=None, I_1=None, pars=None, ext_current_fn=None):
    name = name or "izhikevich_neuron"
    name += suffix

    if ext_current_fn is not None:
        def Iext(x, u, p: dict, t):
            return ext_current_fn(x, u, p, t)
    else:
        def Iext(x, u, p, t):
            return 0

    def func(x, u, p: dict, t):
        V, U  = x[0], x[1]
        dV = 0.04*(V**2) + 5*V - U + 140 + jnp.sum(u, axis=0) + Iext(x, u, p, t)
        dU = p["a"]*(p["b"]*V - U)
        return jnp.stack([dV, dU])

    pars = pars or {"a": a, "b": b, "t_1": t_1, "I_1": I_1}
    return DynamicalSystem(name=name, state_vars=[VarSpec("V"), VarSpec("U")],
                           fn=func,
                           input_vars=[VarSpec("I_app"), VarSpec("I_syn")], outputs=["V"],
                           params=pars, domain="continuous")

def izhikevich_threshold(voltage_indices, threshold=30.0):
    fn = make_threshold_condition(voltage_indices, threshold)
    return fn

def izhikevich_synapse(name="", suffix="", ):
    def fn(x, u, p, t):
        return jnp.atleast_1d(x[0] + p["dw"])
    pass

def izhikevich_spike(voltage_indices, aux_indices, v_reset, aux_inc, threshold=30.0, synapse_step_fn=None):
    voltage_indices_arr = jnp.asarray(voltage_indices)
    aux_indices_arr = jnp.asarray(aux_indices)
    threshold_arr = jnp.broadcast_to(jnp.asarray(threshold, dtype=jnp.float64), voltage_indices_arr.shape)
    v_reset_arr = jnp.broadcast_to(jnp.asarray(v_reset, dtype=jnp.float64), voltage_indices_arr.shape)
    aux_inc_arr = jnp.broadcast_to(jnp.asarray(aux_inc, dtype=jnp.float64), aux_indices_arr.shape)

    def jump_fn(ts, y, args):
        v = y[voltage_indices_arr]
        u = y[aux_indices_arr]
        margins = threshold_arr - v
        spiked = jnp.logical_or(
            margins <= jnp.asarray(1e-5, dtype=v.dtype),
            margins == jnp.min(margins),
        )
        y = y.at[voltage_indices_arr].set(jnp.where(spiked, v_reset_arr, v))
        du = jnp.zeros_like(y)
        du = du.at[aux_indices_arr].set(aux_inc_arr)
        # NOTE: increment of u before or after the synapse update?
        y = y + du
        if synapse_step_fn is not None:
            y = synapse_step_fn(ts, y, args)
        return y
    return jump_fn

if __name__ == "__main__":
    import jax
    import jax.numpy as jnp
    import diffrax as dfx
    import matplotlib.pyplot as plt
    from dyna.integrators import integrate_traj_hybrid_jit
    
    def Iext(x, u, p: dict, t):
        Iout = jnp.where(t > p["t_1"], p["I_1"], 0.0)
        return Iout

    iz_neu = izhikevich_neuron(a=0.02, b=0.2, t_1=5.0, I_1=10.0, ext_current_fn=Iext)

    print("State variables: ", iz_neu.state_vars)
    print("Input variables: ", iz_neu.input_vars)
    print("Outputs: ", iz_neu.outputs)

    volt_idx = [0]
    aux_idx = [1]

    cond_fn = izhikevich_threshold(volt_idx,)
    jump_fn = izhikevich_spike(volt_idx, aux_idx, -50.0, 2.0)

    ys, ts, n_events, event_times, _, _ = integrate_traj_hybrid_jit(iz_neu, cond_fn, jump_fn,
    y0=jnp.array([-80, -10.0]),
    args=None,
    t0=0,
    t1=355,
    n_intervals=150000)

    plt.plot(ts, ys.transpose()[0])
    plt.plot(ts, ys.transpose()[1])
    plt.show()
