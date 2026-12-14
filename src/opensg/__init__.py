"""OpenSG: multiscale structural mechanics by the Mechanics of Structure Genome (MSG), in JAX.

JAX_COMPILATION_CACHE_DIR:  folder of the persistent compilation cache, default $XDG_CACHE_HOME/opensg_jax
                            (or ~/.cache/opensg_jax)
"""
import os

import jax

jax.config.update("jax_enable_x64", True)
# compiled kernels are kept on disk, so a new process reuses them instead of compiling again
jax.config.update("jax_compilation_cache_dir", os.environ.get("JAX_COMPILATION_CACHE_DIR") or os.path.join(
    os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "opensg_jax"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)
