import runpy
import sys

if __name__ == '__main__':
    runpy.run_module('scripts.organize_datasets', run_name='__main__')
else:
    from scripts import organize_datasets as _implementation
    sys.modules[__name__] = _implementation
