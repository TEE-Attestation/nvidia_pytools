# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Local GPU attestation verification.

"""
Local GPU attestation verification.

This subpackage performs GPU attestation verification locally without relying
on NVIDIA's Remote Attestation Service (NRAS). It parses the SPDM attestation
report, validates signatures and certificate chains, fetches RIMs, and compares
measurements against golden values.

"""

from ..options import LocalVerifyOptions
from .verifier import local_verify

__all__ = ["LocalVerifyOptions", "local_verify"]
