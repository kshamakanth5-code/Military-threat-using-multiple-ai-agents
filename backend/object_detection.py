import sys
from backend.services import object_detection as _implementation

sys.modules[__name__] = _implementation
