API tests:
- A graph of doubly connected systems
- 2- or 3-level nested composite system
- 

prepare_graph: from a graph with edges, add on the vertexes
the systems name


EVERYWHERE GLOBALLY: Dtypes as macro/option

In dyna/integrators/event.py, for the management of the dict array
Non-numeric leaves break jnp.asarray
If any leaf is a string, a callable, or None, the conversion fails or None silently disappears (it's an empty pytree, not a leaf). 
Keep those out of the dict.
