from setuptools import setup

setup(
    name="shsbft",
    version="0.1.0",
    packages=[
        "shsbft",
        "shsbft.model",
        "shsbft.eval",
        "shsbft.train",
        "shsbft.data",
        "shsbft.scripts",
        "shsbft.tests",
    ],
    package_dir={"shsbft": "."},
    install_requires=[
        "torch>=2.0",
        "numpy",
    ],
    extras_require={
        "real": ["tiktoken", "datasets"],
    },
    python_requires=">=3.9",
)
