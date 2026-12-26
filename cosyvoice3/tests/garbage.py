"""Finds reference cycles.  What is part of one, or held by one, stays in memory until the garbage collector runs."""

import contextlib
import gc


@contextlib.contextmanager
def cycles(relevant):
    """Yields a list; afterwards it has those of the objects left behind for which relevant(object) is true."""
    found = []
    gc.collect()
    gc.disable()
    try:
        yield found
        gc.set_debug(gc.DEBUG_SAVEALL)
        gc.collect()
        found += [o for o in gc.garbage if relevant(o)]
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.enable()
