import runpy
import sys

if __name__ == '__main__':
    runpy.run_module('models.training.train_har_starter', run_name='__main__')
else:
    from models.training import train_har_starter as _implementation
    sys.modules[__name__] = _implementation
