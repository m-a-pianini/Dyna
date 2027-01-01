from dyna.dynsys import VarSpec, DynamicalSystem, CompositeSystem, merge, merge_graphs, wire_omogeneous_systems
from dyna.integrators import make_threshold_condition

VOLTAGE_VAR = "V"
AUX_VAR = "U"
GLUTAMMATE_VAR = "G"
CA_VAR = "Ca"


MS_TO_S = 1e-3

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

    return DynamicalSystem(name=name, state_vars=[VarSpec(VOLTAGE_VAR), VarSpec(AUX_VAR)],
                           fn=func,
                           input_vars=ins, outputs=[VOLTAGE_VAR],
                           params=pars, domain="continuous")

def ullah_astrocyte(name="", suffix="", pars=None, Jglu_fn=None, glu_inputs=1):
    name = name or "ullah_astrocyte"
    name += suffix

    if Jglu_fn is not None:
        def Jglu(x, u, p: dict, t):
            return Jglu_fn(x, u, p, t)
    else:
        def Jglu(x, u, p, t):
            return 0

    def func(x, u, p: dict, t):
        Ca, h, IP3 = x[0], x[1], x[2]
        # inputs: glutamate-induced IP3 flux and gap junction currents
        J_Gca, J_Gip3 = u[1], u[2]

        # Eq. (9) fluxes
        driving = p["c0"] / p["c1"] - (1 + 1 / p["c1"]) * Ca
        J_ER = p["c1"] * p["v1"] * (Ca**3) * (h**3) * (IP3**3) \
            / (((IP3 + p["d1"])**3) * ((Ca + p["d5"])**3)) * driving
        J_pump = p["v3"] * Ca**2 / (p["k3"]**2 + Ca**2)
        J_leak = p["c1"] * p["v2"] * driving
        J_in = p["v6"] * IP3**2 / (p["k2"]**2 + IP3**2)
        J_out = p["k1"] * Ca
        J_PLC = p["v4"] * (Ca + (1 - p["alpha"]) * p["k4"]) / (Ca + p["k4"])

        # Eq. (8)
        dCa = J_ER - J_pump + J_leak + J_in - J_out + J_Gca
        dh = p["a2"] * (p["d2"] * (IP3 + p["d1"]) / (IP3 + p["d3"]) * (1 - h) - Ca * h)
        dIP3 = (p["IP3_star"] - IP3) / p["tau_ip3"] + J_PLC + Jglu(x, u, p, t) + J_Gip3
        return MS_TO_S * jnp.stack([dCa, dh, dIP3])

    glu_vars = [VarSpec(GLUTAMMATE_VAR + f"_{i}") for i in range(glu_inputs)]

    return DynamicalSystem(name=name, state_vars=[VarSpec(CA_VAR), VarSpec("h"), VarSpec("IP3")],
                           fn=func,
                           input_vars=glu_vars + [VarSpec("J_Gca"), VarSpec("J_Gip3")],
                           outputs=[CA_VAR, "IP3"],
                           params=pars, domain="continuous")


def glutammate_synapse(name="", suffix="", pars=None):
    name = name or "glutammate_synapse"

    def func(x, u, p, t):
        G = x[0]
        dG = -p["alpha_glu"]*G
        return jnp.stack([dG])
    
    return DynamicalSystem(name=name + suffix, state_vars=[VarSpec(GLUTAMMATE_VAR)],
                           fn=func, outputs=[GLUTAMMATE_VAR],
                           params=pars, domain="continuous")


def astro_network_spike(voltage_indices, aux_indices, syn_glut_indices, ca_indices, astro_dict,
                        v_reset, aux_inc, syn_inc, v_threshold=30.0, ca_threshold=0.15):

    # Voltage spike conditions
    voltage_indices_arr = jnp.asarray(voltage_indices, dtype=int)
    aux_indices_arr = jnp.asarray(aux_indices, dtype=int)
    glut_indices_arr = jnp.asarray(syn_glut_indices, dtype=int)

    v_threshold_arr = jnp.broadcast_to(jnp.asarray(v_threshold, dtype=jnp.float64), voltage_indices_arr.shape)

    v_reset_arr = jnp.broadcast_to(jnp.asarray(v_reset, dtype=jnp.float64), voltage_indices_arr.shape)
    aux_inc_arr = jnp.broadcast_to(jnp.asarray(aux_inc, dtype=jnp.float64), aux_indices_arr.shape)
    syn_inc_arr = jnp.broadcast_to(jnp.asarray(syn_inc, dtype=jnp.float64), glut_indices_arr.shape)

    # Astrocyte condition
    ca_indices_arr = jnp.asarray(ca_indices, dtype=int)
    ca_threshold_arr = jnp.broadcast_to(jnp.asarray(ca_threshold, dtype=jnp.float64), ca_indices_arr.shape)

    def jump_fn(ts, y, args, event_mask):
        v = y[voltage_indices_arr]
        v_margins = v_threshold_arr - v

        v_cond, ca_cond = event_mask["voltage"], event_mask["calcium"]

        # NOTE: a better way to do this would be to just use an event mask entry
        # For every voltage index and use it directly as a mask
        v_spiked = jnp.logical_and(v_margins == jnp.min(v_margins), v_cond)

        # NOTE: this works only if voltage, aux and synapse variables are aligned
        # And also with compatible shape
        y = y.at[voltage_indices_arr].set(jnp.where(v_spiked, v_reset_arr, v))
        y = y.at[aux_indices_arr].add(jnp.where(v_spiked, aux_inc_arr, 0.0))
        y = y.at[glut_indices_arr].add(jnp.where(v_spiked, syn_inc_arr, 0.0))

        # Astrocyte parameters update
        params = dict(args)
        neruon_ensembles = astro_dict.values()
        for flag, neuron in zip(ca_cond, neruon_ensembles):
            for post, idx in neuron.items():
                p = params[post]["neuron"]
                old = p["last_mod_t"]
                new = old.at[idx].set(jnp.where(flag, ts[-1], old[idx]))
                params[post]["neuron"] = {**p, "last_mod_t": new}

        return y, params
    return jump_fn


if __name__ == "__main__":
    import jax
    import graph_tool as gt
    import jax.numpy as jnp
    import diffrax as dfx
    import optimistix as optx
    import matplotlib.pyplot as plt
    from dyna.integrators import integrate_traj_hybrid_jit

    # Numerical integration parameters

    ROOT_FINDER = optx.Newton(rtol=1e-4, atol=1e-5, norm=optx.rms_norm, cauchy_termination=False)
    SOLVER = dfx.Dopri5()
    STEPSIZE_CONTROLLER = dfx.PIDController(rtol=1e-3, atol=1e-5)
    STEPS = 450000

    # Namings
    NEUR_BASE_NAME = "neuron"
    SYNAPSE_BASE_NAME = "synapse"
    ASSEMBLED_NEURON_NAME = "izh_neu_syn"
    NETWORK_NAME = "izh_ecc_net"

    # Model parameters

    CA_THR = 0.15
    V_THR = 30

    # TEST 5: network

    def Iext(x, u, p: dict, t):
        Iout = jnp.where(t > p["t_1"], p["I_1"], 0.0)
        return Iout

    def gordleeva_synapse(x, u, p, t):
        V = x[0]
        V_pre = u
        V_shaped = jnp.broadcast_to(V, V_pre.shape)
        # Assumptions: p["lst_mod_t"].shape = V_pre.shape
        # p["t_mod"].shape = ()
        # p["astr_mod"].shape = ()
        time_conditions = jnp.broadcast_to(jnp.asarray(p["last_mod_t"] + p["astro_t_mod"] >= t), V_pre.shape)
        modulation = jnp.where(time_conditions, p["astro_mod"], jnp.zeros(V_shaped.shape, dtype=V.dtype))
        weights = jnp.asarray(p["w"]) + modulation
        Isyn = jnp.sum(weights*(-V_shaped) / (1 + jnp.exp(-V_pre/p["k_pre"])), axis=0)

        return Isyn

    # Create the neuronal network
    neur_g = gt.Graph(directed=True) # Graph of connections

    # Example motiff
    n0, n1 = neur_g.add_vertex(2)
    neur_g.add_edge(n0, n1)  # 0 -> 1
    neur_g.add_edge(n1, n0)  # 1 -> 0
    # TODO: add glutammate to the neurons

    NEURONS_WITH_INPUT = [0]

    def make_izh_neur(v, n):
        pars = {
            "a": 0.02,
            "b": 0.2,
            "t_1": 120 if v in NEURONS_WITH_INPUT else 0,
            "I_1": 10 if v in NEURONS_WITH_INPUT else 0,
            "w": jnp.full(n, 0.025),
            "k_pre": 0.2,
            "last_mod_t": jnp.full(n, -jnp.inf),
            "astro_t_mod": 250.0,
            "astro_mod": 2.0,
        }
        pars_syn = {"alpha_glu": 0.002}
        neuron = izhikevich_neuron(name=NEUR_BASE_NAME, ext_current_fn=Iext, synapse_fn=gordleeva_synapse, pars=pars, inputs=n)
        synapse = glutammate_synapse(name=SYNAPSE_BASE_NAME, pars=pars_syn)
        neu_syn = merge([neuron, synapse], ASSEMBLED_NEURON_NAME + f"_{int(v)}")
        return neu_syn
    
    neur_g = wire_omogeneous_systems(neur_g, make_izh_neur)
    neurons_sys = [neur_g.vp.system[v] for v in neur_g.vertices()]

    # Add the astrocyte network:
    astro_g = gt.Graph(directed=True)
    astro_g.add_vertex()

    # TODO: add intra astrocyte inputs
    # TODO: the astrocytes need to know in advance
    # How many neurons they will get glutammate from
    # One needs to modify the following function to look at the neural ensemble
    # Associated with the astrocyte, so that has to be composed before the 
    # astrocyte network

    def make_ullah_astro(v, n):
        pars = {
            "a2": 1.0,
            "c0": 2.0,
            "c1": 0.185,
            "v1": 6.0,
            "v2": 0.11,
            "v3": 2.2,
            "v4": 0.3,
            "v6": 0.2,
            "k1": 0.5,
            "k2": 1.0,
            "k3": 0.1,
            "k4": 1.1,
            "d1": 0.13,
            "d2": 1.049,
            "d3": 0.9434,
            "d5": 0.082,
            "alpha": 0.8,
            "IP3_star": 0.16,
            "tau_ip3": 1.0 / 0.14,
        }
        return ullah_astrocyte(suffix=f"_{int(v)}", pars=pars)

    astro_g = wire_omogeneous_systems(astro_g, make_ullah_astro)
    astrocytes_sys = [astro_g.vp.system[v] for v in astro_g.vertices()]

    neur_vertices = list(neur_g.vertices())

    # Associate an astrocyte to N neurons of net_g
    """
    astro_neur_ratio = 1

    if len(neur_vertices) != astro_neur_ratio * astro_g.num_vertices():
        raise ValueError(
            f"expected {astro_neur_ratio} neurons per astrocyte, got "
            f"{len(neur_vertices)} neurons for {astro_g.num_vertices()} astrocytes")
    """

    neurons_by_name = {neur_g.vp.system_name[v]: v for v in neur_vertices}

    # Build the ensemble
    astro_neur_ebsemble = {}
    for i, astro in enumerate(astro_g.vertices()):
        # Neurons in the astrocyte ensemble
        group = [neur_g.vertex(0)]
        astro_neur_ebsemble[astro_g.vp.system_name[astro]] = [
            neur_g.vp.system_name[v] for v in group]

    # TODO: add glutammate input to the astrocytes

    # Build the ensemble lookup (the neurons that feed it)
    # for every ensemble proper, look at the neurons' in_neighbors 
    # and wire their glutammate to the astrocyte if not already wired
    # Put the combination (in.name, glut, astro.name, glut) in a connectome list
    # TODO: remove duplicates
    astro_neur_connections = []
    for astro_name, post_names in astro_neur_ebsemble.items():
        # unique presynaptic neurons of this ensemble, in a stable order
        pre_names = list(dict.fromkeys(
            neur_g.vp.system_name[pre]
            for post in post_names
            for pre in neurons_by_name[post].in_neighbors()
        ))
        astro_neur_connections += [
            (pre, SYNAPSE_BASE_NAME + "." + GLUTAMMATE_VAR, astro_name, f"{GLUTAMMATE_VAR}_{k}")
            for k, pre in enumerate(pre_names)
        ]

    network = merge_graphs(neur_g, astro_g, astro_neur_connections)
    izh_net = CompositeSystem(NETWORK_NAME, neurons_sys + astrocytes_sys, network)
    print(izh_net)
    print(izh_net.default_params)

    # Build the update function

    # 1: Build the aligned indices and dictionary

    # Indices
    def flat(d: dict):
        return jnp.concatenate(list(d.values()))

    # Using the same pattern assures alignment (order given by .state_vars)
    # Only if every subsystem matching the pattern has all the below variables 
    subsystems_search_pattern = "*" + ASSEMBLED_NEURON_NAME + "*"

    v_indices = flat(izh_net.subsystem_state_idx(subsystems_search_pattern, VOLTAGE_VAR))
    aux_indices = flat(izh_net.subsystem_state_idx(subsystems_search_pattern, AUX_VAR))
    glut_indices = flat(izh_net.subsystem_state_idx(subsystems_search_pattern, GLUTAMMATE_VAR))

    print(v_indices)
    print(aux_indices)
    print(glut_indices)

    # Final structure {astro0: {neuron0: wired_slices, neuron1: wired_slices, ...}, ...}
    astro_update_dict = {}
    for (astro, neurons) in astro_neur_ebsemble.items():
        input_neur_idx = {}
        for neuron in neurons:
            presyn_neur_slices = izh_net._subsys_wired_inputs[neuron].values()
            input_neur_idx[neuron] = jnp.concatenate([jnp.arange(lo, hi, dtype=jnp.int32) for lo, hi in presyn_neur_slices])
        
        astro_update_dict.update({astro: input_neur_idx})

    ca_indices = jnp.array([izh_net.state_slice(f"{a}.{CA_VAR}")[0] for a in astro_update_dict], dtype=int)
    print(ca_indices)

    # 2: build the condition functions
    # This one needs to differentiate between all of calcium indexes
    # I'm starting to hate my life
    def make_ca_cond(index, threshold):
        def cond(t, y, args, **kwargs):
            return threshold - y[index]
        return cond

    def voltage_cond(voltage_indices, threshold):
        voltage_indices_arr = jnp.asarray(voltage_indices)
        threshold_arr = jnp.broadcast_to(jnp.asarray(threshold, dtype=jnp.float64), voltage_indices_arr.shape)

        def cond_fn(t, y, args, **kwargs):
            v = y[voltage_indices_arr]
            return jnp.min(threshold_arr - v)

        return cond_fn

    # Dictionaries are unhashable, so not jit compilable as static arguments
    cond_fn = {
        "voltage": voltage_cond(v_indices, V_THR),
        "calcium": [make_ca_cond(int(i), CA_THR) for i in ca_indices],
    }

    # Tuples are
    # conds = (voltage_cond(v_indices, V_THR), tuple([make_ca_cond(int(i), CA_THR) for i in ca_indices]))

    # We can now design and call the function that will make the jumps/updates
    net_jump_fn = astro_network_spike(v_indices, aux_indices, glut_indices, ca_indices, astro_update_dict,
                                      -50.0, 2.0, 0.1)

    # Requirements: the current Jglu is activated only if
    # More than F% of the neurons connected to the astrocyte fired
    # In the past tau

    # Condition: #mean(G > Gth) - F% (time independent)
    # Jump: modify the parameter T_in of Jglu in the astrocyte To condition_t

    # But then the network is "free" so long as we 
    # do the wiring in a reasonable manner
    # God was I wrong

    ys, ts, n_events, event_times, _, _ = integrate_traj_hybrid_jit(izh_net, cond_fn, net_jump_fn,
    y0=jnp.array([-80, -10.0, 0, -80, -10.0, 0, 0.1, 0.1, 0.1]),
    args=izh_net.default_params,
    t0=0,
    t1=355,
    n_intervals=STEPS,
    solver=SOLVER,
    root_finder=ROOT_FINDER,
    stepsize_controller=STEPSIZE_CONTROLLER)

    for y in ys.transpose():
        plt.plot(ts, y)
    plt.show()
