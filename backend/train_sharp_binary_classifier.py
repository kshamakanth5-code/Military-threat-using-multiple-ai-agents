import runpy
import sys

if __name__ == '__main__':
    runpy.run_module('models.training.train_sharp_binary_classifier', run_name='__main__')
else:
    from models.training import train_sharp_binary_classifier as _implementation
    sys.modules[__name__] = _implementation
