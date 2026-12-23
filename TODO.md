
EVERYWHERE GLOBALLY: Dtypes as macro/option

In dyna/integrators/event.py, for the management of the dict array
Non-numeric leaves break jnp.asarray
If any leaf is a string, a callable, or None, the conversion fails or None silently disappears (it's an empty pytree, not a leaf). 
Keep those out of the dict, or capture them in the closure as static values.
