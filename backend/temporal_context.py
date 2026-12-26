import sys
from backend.services import temporal_context as _implementation

sys.modules[__name__] = _implementation
