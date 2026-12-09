import os
import sys
from setuptools import setup, Extension

include_dirs = []
library_dirs = []

# Discover Conda / Pixi environment paths
conda_prefix = os.environ.get('CONDA_PREFIX')
if conda_prefix:
    if sys.platform == 'win32':
        include_dirs.append(os.path.join(conda_prefix, 'Library', 'include'))
        library_dirs.append(os.path.join(conda_prefix, 'Library', 'lib'))
    else:
        include_dirs.append(os.path.join(conda_prefix, 'include'))
        library_dirs.append(os.path.join(conda_prefix, 'lib'))

# Common macOS Homebrew paths
if sys.platform == 'darwin':
    # Apple Silicon Homebrew
    include_dirs.append('/opt/homebrew/include')
    library_dirs.append('/opt/homebrew/lib')
    # Intel Homebrew
    include_dirs.append('/usr/local/include')
    library_dirs.append('/usr/local/lib')

extra_compile_args = []
libraries = ['zstd']

if sys.platform != 'win32':
    extra_compile_args = ['-O3', '-fPIC']
    libraries.extend(['crypto', 'pthread'])
else:
    extra_compile_args = ['/O2']
    libraries.append('libcrypto')

wfdf_native_module = Extension(
    name='wfdf_native',
    sources=['src/wfdf_native.c'],
    include_dirs=include_dirs,
    library_dirs=library_dirs,
    libraries=libraries,
    extra_compile_args=extra_compile_args,
)

ext_modules = [wfdf_native_module]

setup(
    ext_modules=ext_modules,
)

