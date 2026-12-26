import sys
from backend.services import anomaly_risk as _implementation

sys.modules[__name__] = _implementation
