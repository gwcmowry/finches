import numpy as np


def trapz(y, x=None, dx=1.0, axis=-1):
    integrator = getattr(np, "trapz", None)
    if integrator is None:
        integrator = np.trapezoid
    return integrator(y, x=x, dx=dx, axis=axis)
