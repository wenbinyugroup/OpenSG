"""sg_errors.py -- the error types OpenSG raises."""


class OpenSGError(Exception):
    """Base of every error OpenSG raises on purpose.

    A host program catches this one type to handle any OpenSG failure.
    """


class InputError(OpenSGError, ValueError):
    """The yaml, the load file or a function argument is missing, of the wrong type or out of range."""


class MeshError(OpenSGError, ValueError):
    """The SG mesh cannot be used: a zero or negative Jacobian, faces that cannot be paired, a missing end section."""


class SolverError(OpenSGError, RuntimeError):
    """A linear solve failed: a singular system, a residual above the tolerance, not enough memory."""
