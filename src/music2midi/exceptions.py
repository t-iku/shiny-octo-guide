"""Custom exceptions for music2midi."""


class Music2MidiError(Exception):
    """Base exception for all music2midi errors."""


class AudioInputError(Music2MidiError):
    """Raised when an input audio file is missing, corrupt, unsupported, or empty."""


class LicensePolicyViolationError(Music2MidiError):
    """Raised when a disallowed model is requested under strict_commercial policy."""


class JobCancelledError(Music2MidiError):
    """Raised when a running job is cancelled via CancellationToken."""


class JobNotFoundError(Music2MidiError):
    """Raised when a referenced job ID or cached audio entry cannot be found."""


class ModelLoadError(Music2MidiError):
    """Raised when downloading, verifying, or loading a model fails."""


class ConfigurationError(Music2MidiError):
    """Raised when configuration or preset loading fails."""
