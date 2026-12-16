"""Exceptions raised by the tiny async GEMM model."""


class SimulationError(Exception):
    """Base class for errors caused by an invalid simulation or protocol."""


class ProtocolViolation(SimulationError):
    """Raised when a protocol breaks a synchronization or ownership rule."""


class DeadlockError(SimulationError):
    """Raised when every unfinished agent is blocked and no events remain."""
