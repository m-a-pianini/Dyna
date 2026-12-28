from dyna.dynsys import VarSpec, DynamicalSystem, CompositeSystem, connect, merge, wire_omogeneous_systems
from dyna.integrators import make_threshold_condition


def izhikevich_neuron(name="", suffix="", ext_current_fn=None, synapse_fn=None, pars=None, inputs=1):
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

    ins = [VarSpec(f"V_pre_{i}") for i in range(inputs)]
    inj_current = VarSpec("Iext")

    return DynamicalSystem(name=name, state_vars=[VarSpec("V"), VarSpec("U")],
                           fn=func,
                           input_vars=ins, outputs=["V"],
                           params=pars, domain="continuous")

def glutammate_synapse(name="", suffix="", pars=None):
    name = name or "glutammate_synapse"

    def func(x, u, p, t):
        G = x[0]
        dG = -p["alpha_glu"]*G
        return jnp.stack([dG])
    
    return DynamicalSystem(name=name + suffix, state_vars=[VarSpec("G")],
                           fn=func, outputs=["G"],
                           params=pars, domain="continuous")

def izhikevich_threshold(voltage_indices, threshold=30.0):
    fn = make_threshold_condition(voltage_indices, threshold)
    return fn

def izhikevich_spike(voltage_indices, aux_indices, v_reset, aux_inc, threshold=30.0, 
                     syn_indices=None, syn_inc=0.0, synapse_step_fn=None):
    
    voltage_indices_arr = jnp.asarray(voltage_indices)
    aux_indices_arr = jnp.asarray(aux_indices)

    threshold_arr = jnp.broadcast_to(jnp.asarray(threshold, dtype=jnp.float64), voltage_indices_arr.shape)
    v_reset_arr = jnp.broadcast_to(jnp.asarray(v_reset, dtype=jnp.float64), voltage_indices_arr.shape)
    aux_inc_arr = jnp.broadcast_to(jnp.asarray(aux_inc, dtype=jnp.float64), aux_indices_arr.shape)

    if syn_indices is not None:
        syn_indices_arr = jnp.asarray(syn_indices)
        syn_inc_arr = jnp.broadcast_to(jnp.asarray(syn_inc, dtype=jnp.float64), syn_indices_arr.shape)

    def jump_fn(ts, y, args, event_mask):
        v = y[voltage_indices_arr]
        margins = threshold_arr - v
        # This prevents in principle simultaneous events
        # One can enable them by eliminating the second condition
        spiked = margins == jnp.min(margins)

        # NOTE: this works only until voltage, aux and synapse variables are aligned
        y = y.at[voltage_indices_arr].set(jnp.where(spiked, v_reset_arr, v))
        y = y.at[aux_indices_arr].add(jnp.where(spiked, aux_inc_arr, 0.0))
        if syn_indices is not None:
            # syn_indices[i] is the synapse driven by neuron i
            y = y.at[syn_indices_arr].add(jnp.where(spiked, syn_inc_arr, 0.0))
        # NOTE: increment of u before or after the synapse update?
        if synapse_step_fn is not None:
            y, args = synapse_step_fn(ts, y, args)
        return y, args
    return jump_fn


if __name__ == "__main__":
    import jax
    import graph_tool as gt
    import jax.numpy as jnp
    import diffrax as dfx
    import matplotlib.pyplot as plt
    from dyna.integrators import integrate_traj_hybrid_jit

    ROOT_FINDER = dfx.VeryChord(rtol=3e-2, atol=1e-1)
    SOLVER = dfx.Kvaerno4(root_finder=ROOT_FINDER, root_find_max_steps=10)
    STEPS = 450000
    BASE_NAME = "izh_neu"

    # TEST 1: Single izhikevich neuron
    def Iext(x, u, p: dict, t):
        Iout = jnp.where(t > p["t_1"], p["I_1"], 0.0)
        return Iout

    # TODO: for a big network I need big dict
    # Not ideal
    # Better solution (until proven otherwise): dictionary has a last event time array (check ordering of the connections)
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
    t1=655,
    n_intervals=STEPS,
    solver=SOLVER)

    plt.plot(ts, ys.transpose()[0])
    plt.plot(ts, ys.transpose()[1])
    plt.show()

    # TEST 2: network of izhikevich
    # BE CAREFUL! A NEW SET OF PARAMS IS NECESSARY

    iz_neu = izhikevich_neuron(name=BASE_NAME, suffix="_1", pars=pars, ext_current_fn=Iext, synapse_fn=synapse)

    pars2 = {"a": 0.02, "b": 0.2, "t_1": 0.0, "I_1": 0.0, "w": 1, "k_pre": 1}
    iz_neu2 = izhikevich_neuron(name=BASE_NAME, suffix="_2", ext_current_fn=None, synapse_fn=synapse, pars=pars2)

    connectome = [(iz_neu.name, iz_neu.outputs[0], iz_neu2.name, iz_neu2.input_vars[0].name),
                  (iz_neu2.name, iz_neu2.outputs[0], iz_neu.name, iz_neu.input_vars[0].name)]

    network = connect([iz_neu, iz_neu2], connectome, "izh_network")
    print(network.state_vars, network.input_vars or "\nNone\n",
          network.default_params)
    print(network._G)

    # Threshold and jump conditions for the newtork
    net_cond_fn = izhikevich_threshold([0, 2])
    net_jump_fn = izhikevich_spike([0, 2], [1, 3], -50.0, 2.0)

    ys, ts, n_events, event_times, _, _ = integrate_traj_hybrid_jit(network, net_cond_fn, net_jump_fn,
    y0=jnp.array([-80, -10.0, -80, -10.0]),
    args=None,
    t0=0,
    t1=655,
    n_intervals=STEPS,
    solver=SOLVER)

    plt.plot(ts, ys.transpose()[0])
    plt.plot(ts, ys.transpose()[1])
    plt.plot(ts, ys.transpose()[2])
    plt.plot(ts, ys.transpose()[3])
    plt.show()

    # TEST 3: izhikevich + glutammate synapse

    iz_neu = izhikevich_neuron(name=BASE_NAME, suffix="_1", pars=pars, ext_current_fn=Iext)

    pars_syn = {"alpha_glu": 0.001}
    izh_syn = glutammate_synapse(pars=pars_syn)

    izh_neu_syn = merge([iz_neu, izh_syn], "izh_neu_syn")

    # Threshold and jump conditions for the newtork
    syn_cond_fn = izhikevich_threshold([0])
    syn_jump_fn = izhikevich_spike([0], [1], -50.0, 2.0,
                                   syn_indices=[2], syn_inc=1.0)

    ys, ts, n_events, event_times, _, _ = integrate_traj_hybrid_jit(izh_neu_syn, syn_cond_fn, syn_jump_fn,
    y0=jnp.array([-80, -10.0, 10]),
    args=None,
    t0=0,
    t1=455,
    n_intervals=STEPS,
    solver=SOLVER)


    plt.plot(ts, ys.transpose()[0])
    plt.plot(ts, ys.transpose()[1])
    plt.plot(ts, ys.transpose()[2])
    plt.show()

    # TEST 4: parameters update on event

    def syn_update(ts, y, args: dict):
        s = args[izh_syn.name]
        new_args = {**args, izh_syn.name: {**s, "alpha_glu": s["alpha_glu"] + 0.002}}
        return y, new_args

    syn_cond_fn = izhikevich_threshold([0])
    syn_jump_fn = izhikevich_spike([0], [1], -50.0, 2.0,
                                   syn_indices=[2], syn_inc=1.0, synapse_step_fn=syn_update)

    ys, ts, n_events, event_times, _, _ = integrate_traj_hybrid_jit(izh_neu_syn, syn_cond_fn, syn_jump_fn,
    y0=jnp.array([-80, -10.0, 10]),
    args=izh_neu_syn.default_params,
    t0=0,
    t1=455,
    n_intervals=STEPS,
    solver=SOLVER)

    plt.plot(ts, ys.transpose()[0])
    plt.plot(ts, ys.transpose()[1])
    plt.plot(ts, ys.transpose()[2])
    plt.show()


    # TEST 5: network

    def network_synapse(x, u, p, t):
        V = x[0]
        V_pre = u
        V_shaped = jnp.broadcast_to(V, V_pre.shape)
        # Assumptions: p["lst_mod_t"].shape = V_pre.shape
        # p["t_mod"].shape = (1,)
        # t.shape = (1,)
        # p["astr_mod"].shape = (1,)
        time_conditions = jnp.broadcast_to(jnp.asarray(p["last_mod_t"] + p["astro_t_mod"] >= t), V_pre.shape)
        modulation = jnp.where(time_conditions, p["astro_mod"], jnp.zeros(V_shaped.shape, dtype=V.dtype))
        weights = jnp.asarray(p["w"]) + modulation
        Isyn = jnp.sum(weights*(-V_shaped) / (1 + jnp.exp(-V_pre/p["k_pre"])), axis=0)

        return Isyn

    net_g = gt.Graph(directed=True) # Graph of connections

    def make_izh(v, n):
        pars = {
            "w": jnp.full(n, 0.025),
            "k_pre": 0.2,
            "last_mod_t": jnp.full(n, -jnp.inf),
            "astro_t_mod": 250.0,
            "astro_mod": 2.0,
        }
        return izhikevich_neuron(suffix=f"_{int(v)}", synapse_fn=network_synapse, pars=pars, inputs=n)
    
    net_g = wire_omogeneous_systems(net_g, make_izh)

    print(net_g.vp["system"])
    izh_net = CompositeSystem("izh_ecc_net", list(net_g.properties.system))
        
    # Neurons network (pre_neuron, post_neuron)
    # Need to wire the specific variables (easy for output, need explicit index for input)
    # Astrocyte network (astrocyte, synapse (edge of precedent graph))

    # Output: {astro_ca_idx: [(post_neuron, input_idx), ...], ...}


    # Requirements: the current Jglu is activated only if
    # More than F% of the neurons connected to the astrocyte fired
    # In the past tau

    # Condition: #mean(G > Gth) - F% (time independent)
    # Jump: modify the parameter T_in of Jglu in the astrocyte To condition_t

    # But then the network is "free" so long as we 
    # do the wiring in a reasonable manner 

    def syn_update(ts, y, args: dict):
        s = args[izh_syn.name]
        new_args = {**args, izh_syn.name: {**s, "alpha_glu": s["alpha_glu"] + 0.002}}
        return y, new_args



    # 0: build the connectome
    # 1: lookup state_index-astrocyte map
    # 2: lookup astrocyte-synapse map
    # 3: create the  
    # DynamicalSystem interface has self._state_slices
    # We can crawl back from the variable indexes to system names

    # We just need to address the single synapse linking
    # in CompSys._G: G[dest_slice] = source_slice

    # CONNETTOMA: 


    # Ca a soglia ad indice X -> 
    # via self._state_slices -> nome astrocita che ha sparato ->
    # via connettoma -> nome sinapsi alle quali è attaccato ->
    # Per ogni neurone postsinaptico:
        # via self._G[slice_post] -> 


    # Idea: graph of astrocyte+synapses (synapse nodes as edges of the neurons graph)

    # TEST 5: astrocyte and neuron network
