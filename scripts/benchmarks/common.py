"""Registry shared by the model files. Which Mesa and mesa-frames are used follows from PYTHONPATH."""
import os

IMPLS = {}


def impl(name, activation):
    def register(cls):
        IMPLS[name] = cls
        cls.activation = activation
        if not hasattr(cls, "advance"):
            cls.advance = cls.step
        return cls

    return register


def step_mesa(self):
    """One time step through the public API: run_for(1) in Mesa 4, step() in Mesa 3."""
    run = getattr(self, "run_for", None)
    run(1) if run and MESA4 else self.step()


MESA4 = False


def mesa_impls(mesa_part, frames_part):
    """Import only the library that this run is about, so the other costs no memory or start-up time."""
    global MESA4
    lib = os.environ["BENCH_LIB"]
    if lib == "mesa":
        import mesa

        MESA4 = mesa.__version__.startswith("4")
        mesa_part()
    elif lib == "frames":
        frames_part()
