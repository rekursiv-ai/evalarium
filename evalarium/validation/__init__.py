"""Repository-level validation for Configgle packages and benchmark data."""

from typing import Any


def __getattr__(name: str) -> Any:
    """Load public helpers lazily so ``python -m ...repository`` stays clean."""
    if name in __all__:
        from evalarium.validation import repository

        return getattr(repository, name)
    raise AttributeError(name)


__all__ = ["PackageValidation", "validate_configgle_factories", "validate_repository"]
