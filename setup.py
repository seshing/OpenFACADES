from setuptools import setup, find_packages

setup(
    name="openfacades",
    version="0.5.0",
    packages=find_packages(where="src"),
    package_dir={"openfacades": "src/openfacades"},
    py_modules=["run", "run_local", "run_building"],
    package_data={"openfacades": ["detection/data/*.txt"]},
    python_requires=">=3.11",
    install_requires=open("requirements.txt").read().splitlines(),
)