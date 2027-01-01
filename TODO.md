API tests:
- A graph of doubly connected systems
- 2- or 3-level nested composite system
- 

Use wrapping as in integrate_traj_hybrid_jit for the other jitted routines

Better design for jump functions:
same shape as condition functions, activated conditionally with event_mask
this could reduce generality for multiple condition

Better (?) design for "last event time" dependent systems:
just use an externally defined array that the jump function updates
currently using the parameters dictionary

Routing of params dictionary for change/update 

EVERYWHERE GLOBALLY: Dtypes as macro/option

In dyna/integrators/event.py, for the management of the dict array
Non-numeric leaves break jnp.asarray
If any leaf is a string, a callable, or None, the conversion fails or None silently disappears (it's an empty pytree, not a leaf). 
Keep those out of the dict.
