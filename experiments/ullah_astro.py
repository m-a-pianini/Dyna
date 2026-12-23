import jax.numpy as jnp
from dyna.dynsys import DynamicalSystem, VarSpec
# DynamicalSystem and VarSpec come from the same library as in example.py


def ullah_astrocyte(name="", suffix="", pars=None, Jglu_fn=None):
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
        return jnp.stack([dCa, dh, dIP3])

    return DynamicalSystem(name=name, state_vars=[VarSpec("Ca"), VarSpec("h"), VarSpec("IP3")],
                           fn=func,
                           input_vars=[VarSpec("Glu"), VarSpec("J_Gca"), VarSpec("J_Gip3")],
                           outputs=["Ca", "IP3"],
                           params=pars, domain="continuous")


def izh_astro_threshold(voltage_indices, ca_indices, v_threshold, ca_threshold):
    voltage_indices_arr = jnp.asarray(voltage_indices)
    v_threshold_arr = jnp.broadcast_to(jnp.asarray(v_threshold, dtype=jnp.float64), voltage_indices_arr.shape)

    def v_cond_fn(t, y, args, **kwargs):
            v = y[voltage_indices_arr]
            return jnp.min(v_threshold_arr - v)
    
    ca_indices_arr = jnp.asarray(ca_indices)
    ca_threshold_arr = jnp.broadcast_to(jnp.asarray(ca_threshold, dtype=jnp.float64), ca_indices_arr.shape)

    def ca_cond_fn(t, y, args, **kwargs):
            ca = y[ca_indices_arr]
            return jnp.min(ca_threshold_arr - ca)

    conditions = {"voltage_thr": v_cond_fn, "ca_thr": ca_cond_fn}
    return conditions


def izh_astro_spike(voltage_indices, aux_indices, ca_indices, v_reset, ca_thr, aux_inc, v_threshold=30.0,
                    synapse_step_fn=None):
    
    voltage_indices_arr = jnp.asarray(voltage_indices)
    aux_indices_arr = jnp.asarray(aux_indices)
    ca_indices_arr = jnp.asarray(ca_indices)

    threshold_arr = jnp.broadcast_to(jnp.asarray(v_threshold, dtype=jnp.float64), voltage_indices_arr.shape)
    ca_thr_arr = jnp.broadcast_to(jnp.asarray(ca_thr, dtype=jnp.float64), ca_indices_arr.shape)
    v_reset_arr = jnp.broadcast_to(jnp.asarray(v_reset, dtype=jnp.float64), voltage_indices_arr.shape)
    aux_inc_arr = jnp.broadcast_to(jnp.asarray(aux_inc, dtype=jnp.float64), aux_indices_arr.shape)

    def jump_fn(ts, y, args, event_mask):
        v = y[voltage_indices_arr]
        ca = y[ca_indices_arr]

        v_margins = threshold_arr - v
        ca_margins = ca_thr_arr - ca

        # TODO: check which of the two events happened: calcium crossing
        # or voltage crossing
        v_spiked = jnp.logical_and(
            v_margins <= jnp.asarray(1e-6, dtype=v.dtype),
            v_margins == jnp.min(v_margins),
            event_mask["voltage_thr"]
        )
        ca_spiked = jnp.logical_and(
            ca_margins <= jnp.asarray(1e-6, dtype=ca.dtype),
            ca_margins == jnp.min(jnp.abs(ca_margins)))

        y = y.at[voltage_indices_arr].set(jnp.where(v_spiked, v_reset_arr, v))
        y = y.at[aux_indices_arr].add(jnp.where(v_spiked, aux_inc_arr, 0.0))

        # NOTE: increment of u before or after the synapse update?

        spiked_ca_indices = ca_indices_arr[jnp.where(ca_spiked)[0]]

        """        thr_astro = ca_spiked
        influenced_neurons = thr_astro
        args[influenced_neurons] = None"""

        if synapse_step_fn is not None:
            y, args = synapse_step_fn(ts, y, args)
        return y, args
    return jump_fn


def gap_junction_fn(Ca, IP3, adj, p: dict):
    # Eq. (10): diffusion between connected astrocytes (adj is the 0/1 adjacency matrix)
    J_Gca = p["d_ca"] * (adj @ Ca - adj.sum(axis=1) * Ca)
    J_Gip3 = p["d_ip3"] * (adj @ IP3 - adj.sum(axis=1) * IP3)
    return J_Gca, J_Gip3


def glu_update_rule(t, G, t0, syn_to_astro, p: dict):
    # Eqs. (12)-(13): synapse -> astrocyte rule
    # syn_to_astro: (n_astro, n_neuron) 0/1 matrix of neurons associated with each astrocyte
    # t0: (n_astro,) time of the last trigger, initialised to -jnp.inf
    n_syn = syn_to_astro.sum(axis=1)
    fraction = (syn_to_astro @ (G >= p["G_thr"])) / n_syn
    active = (t >= t0) & (t <= t0 + p["t_glu"])
    triggered = (fraction >= p["F_act"]) & jnp.logical_not(active)
    t0 = jnp.where(triggered, t, t0)
    active = (t >= t0) & (t <= t0 + p["t_glu"])
    J_glu = jnp.where(active, p["A_glu"], 0.0)
    return J_glu, t0


def astro_jump_fn(ts, y, args):
    # Eq. (14): w = w_hebb * (1 + nu_Ca), nu_Ca = nu_star * H(Ca - Ca_thr)
    # args["n_sync"]: synchronously spiking neurons per astrocyte ensemble (window tau_syn = 5 ms)
    Ca = y[ca_indices_arr]
    t_end = y[t_end_indices_arr]

    # astrocyte is active if Ca is above threshold and enough neurons fire together
    triggered = (Ca >= Ca_thr) & (args["n_sync"] >= min_neurons_activity)
    t_end = jnp.where(triggered, ts + tau_astro, t_end)   # enhancement lasts tau_astro = 20 ms
    active = ts < t_end

    # every synapse takes the state of its astrocyte
    nu = nu_star * active[syn_astro_idx_arr]
    w = jnp.clip(w_hebb_arr * (1 + nu), 0.0, w_max)

    y = y.at[t_end_indices_arr].set(t_end)
    y = y.at[w_indices_arr].set(w)
    return y

if __name__ == "__main__":
         astro_pars = {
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