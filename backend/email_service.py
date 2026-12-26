import sys
from backend.services import email_service as _implementation

sys.modules[__name__] = _implementation
