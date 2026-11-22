import os
import sys

env = os.environ.get('CONDA_DEFAULT_ENV', 'not-set')
print('conda_env=' + env)
print('python=' + sys.executable)
print('version=' + sys.version.split()[0])
