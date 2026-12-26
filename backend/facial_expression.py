import sys
from backend.services import facial_expression as _implementation

sys.modules[__name__] = _implementation
