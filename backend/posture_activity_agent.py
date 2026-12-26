import sys
from backend.agents import posture_activity_agent as _implementation

sys.modules[__name__] = _implementation
