import jax

jax.config.update("jax_enable_x64", True)

from .basis_quadrature import *
from .setup import *
