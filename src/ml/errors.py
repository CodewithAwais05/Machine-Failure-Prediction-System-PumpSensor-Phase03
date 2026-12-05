"""Exception types for the ML backend (so callers can handle them precisely)."""


class DataValidationError(ValueError):
    """The training data is missing, malformed or unsuitable for modelling."""


class ModelArtifactError(RuntimeError):
    """The saved model artifact is missing, corrupt or incompatible."""


class PredictionInputError(ValueError):
    """Readings supplied for prediction do not match the trained feature schema."""
