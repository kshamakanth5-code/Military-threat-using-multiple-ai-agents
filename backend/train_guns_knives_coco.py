import runpy
import sys

if __name__ == '__main__':
    runpy.run_module('models.training.train_guns_knives_coco', run_name='__main__')
else:
    from models.training import train_guns_knives_coco as _implementation
    sys.modules[__name__] = _implementation
