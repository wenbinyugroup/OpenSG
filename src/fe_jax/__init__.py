"""fe_jax -- element bases, quadrature rules and the global and element-node gather and scatter, jax in 64 bit."""
import jax

jax.config.update("jax_enable_x64", True)

from .basis_quadrature import *
from .setup import *
