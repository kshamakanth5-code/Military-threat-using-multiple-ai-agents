import sys
from backend.services import threat_model as _implementation

sys.modules[__name__] = _implementation
