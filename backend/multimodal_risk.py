import sys
from backend.services import multimodal_risk as _implementation

sys.modules[__name__] = _implementation
