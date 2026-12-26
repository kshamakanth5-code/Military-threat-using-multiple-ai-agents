import runpy
import sys

if __name__ == '__main__':
    runpy.run_module('models.training.train_cmu_binary_activity', run_name='__main__')
else:
    from models.training import train_cmu_binary_activity as _implementation
    sys.modules[__name__] = _implementation
