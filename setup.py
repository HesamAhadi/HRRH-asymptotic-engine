from setuptools import setup

setup(
    name='hrrh5',
    version='1.0.0',
    description='Convergent string rewriting system for asymptotic growth classes',
    author='Hesamodin Ahadi',
    py_modules=['hrrh5'],
    install_requires=['sympy>=1.12'],
    python_requires='>=3.9',
    classifiers=[
        'Programming Language :: Python :: 3',
        'License :: OSI Approved :: MIT License',
        'Operating System :: OS Independent',
        'Topic :: Scientific/Engineering :: Mathematics',
    ],
)
