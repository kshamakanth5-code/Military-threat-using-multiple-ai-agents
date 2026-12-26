import sys
from backend.agents import activity_recognition_agent as _implementation

sys.modules[__name__] = _implementation
