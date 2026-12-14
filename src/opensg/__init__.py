"""OpenSG: multiscale structural mechanics by the Mechanics of Structure Genome (MSG), in JAX.

JAX_COMPILATION_CACHE_DIR:  folder of the persistent compilation cache, default $XDG_CACHE_HOME/opensg_jax
                            (or ~/.cache/opensg_jax), used only when jax has no cache folder set
"""
import os

import jax

__version__ = "2.3.0"

jax.config.update("jax_enable_x64", True)
# compiled kernels are kept on disk, so a new process reuses them instead of compiling again
if not (jax.config.jax_compilation_cache_dir or os.environ.get("JAX_COMPILATION_CACHE_DIR")):
    jax.config.update("jax_compilation_cache_dir", os.path.join(
        os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "opensg_jax"))
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0.0)
jax.config.update("jax_persistent_cache_min_entry_size_bytes", 0)

from opensg.sg_dehom import msg_dehom                                      # noqa: E402
from opensg.sg_failure import msg_failure                                  # noqa: E402
from opensg.sg_homo import msg_homo                                        # noqa: E402
from opensg.sg_main import run                                             # noqa: E402
from opensg.sg_utilities import msg_batch, read_sg                         # noqa: E402

# the stable interface across versions: every other function stays importable from its module
__all__ = ["run", "msg_homo", "msg_dehom", "msg_failure", "msg_batch", "read_sg", "__version__"]
