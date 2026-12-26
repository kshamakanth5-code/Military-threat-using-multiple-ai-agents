import runpy
import sys

if __name__ == '__main__':
    runpy.run_module('models.training.train_open_images_v7_objects', run_name='__main__')
else:
    from models.training import train_open_images_v7_objects as _implementation
    sys.modules[__name__] = _implementation
