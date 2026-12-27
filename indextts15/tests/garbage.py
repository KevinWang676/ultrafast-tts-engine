"""Finds reference cycles.  What is part of one, or held by one, stays in memory until the garbage collector runs."""

import asyncio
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


def python_makes_some() -> bool:
    """Whether every exception that leaves an asynchronous context manager is part of a cycle, by an error in this
    version of Python.  That holds for 3.11.0rc1, the python3.11 of Ubuntu 22.04"""

    class Passing(Exception):
        pass

    @contextlib.asynccontextmanager
    async def nothing():
        yield

    async def leave():
        with contextlib.suppress(Passing):
            async with nothing():
                raise Passing

    with cycles(lambda o: isinstance(o, Passing)) as found:
        asyncio.run(leave())
    return bool(found)
