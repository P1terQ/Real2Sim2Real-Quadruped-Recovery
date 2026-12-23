from setuptools import find_namespace_packages, setup

setup(
    name="legged_gym",
    version="1.0.0",
    author="Tangyu Qian, Huayang Yin, Zhen Kan",
    license="BSD-3-Clause",
    packages=find_namespace_packages(include=["legged_gym", "legged_gym.*"]),
    description="Isaac Gym environments for real-to-sim-to-real quadruped recovery",
    install_requires=["isaacgym", "rsl-rl==1.0.2", "numpy"],
)
