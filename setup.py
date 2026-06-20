from setuptools import setup, find_packages

setup(
    name="shsbft",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "torch>=2.0",
        "numpy",
    ],
    extras_require={
        "real": ["tiktoken", "datasets"],
    },
    python_requires=">=3.9",
)
