class DataLensError(Exception):
    """Base DataLens exception."""


class ValidationError(DataLensError):
    """Input validation error."""


class AnalysisError(DataLensError):
    """Analytical execution error."""


class SecurityError(DataLensError):
    """Security or authorization error."""
