from dyna.dynsys import VarSpec, DynamicalSystem, connect
from dyna.integrators import make_threshold_condition


def izhikevich_neuron(name="", suffix="", ext_current_fn=None, synapse_fn=None, pars=None):
    name = name or "izhikevich_neuron"
    name += suffix

    if ext_current_fn is not None:
        def Iext(x, u, p: dict, t):
            return ext_current_fn(x, u, p, t)
    else:
        def Iext(x, u, p, t):
            return 0

    if synapse_fn is not None:
        def syn_fn(x, u, p: dict, t):
            return synapse_fn(x, u, p, t)
    else:
        def syn_fn(x, u, p: dict, t):
            return 0
            
    def func(x, u, p: dict, t):
        V, U  = x[0], x[1]
        dV = 0.04*(V**2) + 5*V - U + 140 + syn_fn(x, u, p, t) + Iext(x, u, p, t)
        dU = p["a"]*(p["b"]*V - U)
        return jnp.stack([dV, dU])

    return DynamicalSystem(name=name, state_vars=[VarSpec("V"), VarSpec("U")],
                           fn=func,
                           input_vars=[VarSpec("V_pre")], outputs=["V"],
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
        y = y.at[aux_indices_arr].add(jnp.where(spiked, aux_inc_arr, 0.0))
        # NOTE: increment of u before or after the synapse update?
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


    BASE_NAME = "izh_neu"

    # TEST 1: Single izhikevich neuron
    def Iext(x, u, p: dict, t):
        Iout = jnp.where(t > p["t_1"], p["I_1"], 0.0)
        return Iout

    # TODO: for a big network I need big dict
    # Not ideal
    # Better solution (until proven otherwise): dictionary has a weight array (check ordering of the connections)
    def synapse(x, u, p, t):
        V = x[0]
        V_pre = u[0]
        Isyn = p["w"]*(-V) / (1 + jnp.exp(-V_pre/p["k_pre"]))
        return Isyn

    pars = {"a": 0.02, "b": 0.2, "t_1": 5.0, "I_1": 10.0, "w": 1, "k_pre": 1}
    iz_neu = izhikevich_neuron(name=BASE_NAME, suffix="_1", pars=pars, ext_current_fn=Iext)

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
    t1=1255,
    n_intervals=150000)

    plt.plot(ts, ys.transpose()[0])
    plt.plot(ts, ys.transpose()[1])
    plt.show()

    # TEST 2: network of izhikevich
    # BE CAREFUL! A NEW SET OF PARAMS IS NECESSARY

    pars2 = {"a": 0.02, "b": 0.2, "t_1": 0.0, "I_1": 0.0, "w": 1, "k_pre": 1}
    iz_neu2 = izhikevich_neuron(name=BASE_NAME, suffix="_2", ext_current_fn=None, synapse_fn=synapse, pars=pars2)

    connectome = [(iz_neu.name, iz_neu.outputs[0], iz_neu2.name, iz_neu2.input_vars[0].name),
                  (iz_neu2.name, iz_neu2.outputs[0], iz_neu.name, iz_neu.input_vars[0].name)]

    network = connect([iz_neu, iz_neu2], connectome, "izh_network")
    print(network.state_vars, network.input_vars or "\nNone",
          network.default_params)

    # Threshold and jump conditions for the newtork
    net_cond_fn = izhikevich_threshold([0, 2])
    net_jump_fn = izhikevich_spike([0, 2], [1, 3], -50.0, 2.0)

    ys, ts, n_events, event_times, _, _ = integrate_traj_hybrid_jit(network, net_cond_fn, net_jump_fn,
    y0=jnp.array([-80, -10.0, -80, -10.0]),
    args=None,
    t0=0,
    t1=655,
    n_intervals=150000)

    plt.plot(ts, ys.transpose()[0])
    plt.plot(ts, ys.transpose()[1])
    plt.plot(ts, ys.transpose()[2])
    plt.plot(ts, ys.transpose()[3])
    plt.show()
