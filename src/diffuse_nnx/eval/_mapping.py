"""Small dependency-free mapping helpers shared by evaluation modules."""


def get(mapping, key):
    """Return ``mapping[key]`` when present, otherwise ``None``."""

    return None if mapping is None or key not in mapping else mapping[key]
