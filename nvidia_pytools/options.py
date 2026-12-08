# Copyright 2026 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Options for local GPU attestation verification.

"""
Options for local GPU attestation verification.

The defaults match NVIDIA's own verifier: a certificate chain whose
revocation status cannot be established as good, or that is outside its
validity period, fails verification. Each option moves one of those decisions
from the verifier's verdict into the claims, where a relying party's policy
can still require ``x-nvidia-cert-ocsp-status: good`` or
``x-nvidia-cert-status: valid``.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class LocalVerifyOptions:
    """
    Knobs for the local verifier's verdict. Claims are always complete.

    Attributes:
        ocsp_required: When True (default), every certificate in the device
            and RIM signing chains must have an authenticated OCSP ``good``;
            ``unknown``, an invalid response or an unreachable responder fail
            verification. When False, only ``revoked`` fails and the rest is
            recorded in the ``x-nvidia-*-cert-chain`` claims.
        allow_expired_certs: When False (default), a device or RIM signing
            chain outside its validity period fails verification. When True,
            it is recorded as ``x-nvidia-cert-status: expired`` instead.
    """

    ocsp_required: bool = True
    allow_expired_certs: bool = False
