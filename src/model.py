"""
Compatibility shim: older notebooks import from ``src.model``.
New code should import from ``src.models``.
"""

from src.models import *  # noqa: F401,F403
from src.models import __all__  # noqa: F401
