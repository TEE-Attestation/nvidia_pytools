# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Setup configuration for nvidia_pytools package.

from setuptools import find_packages, setup

setup(
    name="nvidia_pytools",
    version="1.0.0",
    packages=find_packages(),
    install_requires=[
        "requests>=2.25.0",
        "cryptography>=39.0.0",
        "PyJWT[crypto]>=2.4.0",
        "lxml>=4.9.0",
        "signxml>=3.0.0",
        "asn1crypto>=1.5.0",
    ],
    entry_points={
        "console_scripts": [
            "nvidia-verify=nvidia_pytools.verify:main",
        ],
    },
    description="Python tools for NVIDIA GPU attestation",
    url="https://github.com/TEE-Attestation/nvidia_pytools",
    author="Isaac Matthews",
    author_email="isaac@hpe.com",
    license="MIT",
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Developers",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
    ],
)
