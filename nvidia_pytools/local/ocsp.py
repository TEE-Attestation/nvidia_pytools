# Copyright 2025-2026 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# OCSP client for certificate revocation checking.

"""
OCSP client for GPU attestation certificate chains.

Asks NVIDIA's OCSP responder for the revocation status of each certificate in
a chain and validates every response before trusting its status (RFC 6960):

- the response is signed by the certificate's issuer, or by a responder
  certificate that issuer delegated to (``OCSPSigning`` EKU, within its
  validity period, signed by the issuer);
- it answers for the certificate that was asked about (CertID);
- it echoes the request nonce;
- it is within its ``thisUpdate``/``nextUpdate`` window.

A response that fails any of these is reported as ``status="unknown"`` with
``response_valid=False``; its stated certificate status is never used.
"""

import datetime
import os
from dataclasses import dataclass
from typing import List, Optional

import requests
from cryptography import x509
from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.hazmat.primitives.hashes import SHA1
from cryptography.x509 import ocsp
from cryptography.x509.oid import ExtendedKeyUsageOID

from .. import nvidia_logging
from .constants import OCSP_BASE_URL

logger = nvidia_logging.get_logger(__name__)

OCSP_TIMEOUT_SECONDS = 10
# Tolerance applied to thisUpdate/nextUpdate and the responder certificate's
# validity period.
OCSP_CLOCK_SKEW = datetime.timedelta(minutes=5)


class OcspError(Exception):
    """Raised when a trustworthy OCSP status cannot be established."""

    pass


@dataclass
class OcspResult:
    """Result of an OCSP check for a single certificate."""

    status: str  # "good", "revoked", "unknown"
    nonce_matches: bool
    response_valid: bool
    revocation_reason: Optional[str] = None


@dataclass
class OcspChainResult:
    """Aggregated OCSP results for an entire certificate chain."""

    all_good: bool  # every checked certificate has an authenticated "good"
    results: List[OcspResult]
    worst_status: str  # "good", "revoked", or "unknown"


def _now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


def _new_nonce() -> bytes:
    return os.urandom(16)


def _signature_valid(public_key, signature: bytes, data: bytes, algorithm) -> bool:
    try:
        if isinstance(public_key, ec.EllipticCurvePublicKey):
            public_key.verify(signature, data, ec.ECDSA(algorithm))
        elif isinstance(public_key, rsa.RSAPublicKey):
            public_key.verify(signature, data, padding.PKCS1v15(), algorithm)
        else:
            return False
    except (InvalidSignature, ValueError, TypeError, UnsupportedAlgorithm):
        return False
    return True


def _authorized_signers(
    response: ocsp.OCSPResponse, issuer: x509.Certificate, now: datetime.datetime
) -> List[x509.Certificate]:
    """The issuer itself and any embedded responder certificate it delegated to.

    RFC 6960 section 4.2.2.2: a delegated responder certificate must be issued
    directly by the CA that issued the certificate in question and carry the
    id-kp-OCSPSigning extended key usage.
    """
    signers = [issuer]
    for cert in response.certificates:
        if cert.issuer != issuer.subject:
            continue
        try:
            eku = cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
        except x509.ExtensionNotFound:
            continue
        if ExtendedKeyUsageOID.OCSP_SIGNING not in eku:
            continue
        if not (
            cert.not_valid_before_utc - OCSP_CLOCK_SKEW
            <= now
            <= cert.not_valid_after_utc + OCSP_CLOCK_SKEW
        ):
            continue
        if cert.signature_hash_algorithm is None or not _signature_valid(
            issuer.public_key(),
            cert.signature,
            cert.tbs_certificate_bytes,
            cert.signature_hash_algorithm,
        ):
            continue
        signers.append(cert)
    return signers


def check_cert_chain_ocsp(
    certs: List[x509.Certificate],
    ocsp_url: str = OCSP_BASE_URL,
    skip_leaf: bool = True,
    timeout: int = OCSP_TIMEOUT_SECONDS,
) -> OcspChainResult:
    """
    Perform OCSP checks on each certificate in the chain.

    Checks each cert (except the root) against its issuer.

    Args:
        certs: List of parsed certificates (leaf first, root last or excluded)
        ocsp_url: OCSP responder URL
        skip_leaf: Whether to skip the leaf certificate
        timeout: HTTP request timeout

    Returns:
        OcspChainResult with per-cert results and overall status. A certificate
        whose status could not be established (transport error, or a response
        that fails validation) is recorded as ``unknown`` with
        ``response_valid=False``.
    """
    results = []
    start_idx = 1 if skip_leaf else 0

    for i in range(start_idx, len(certs) - 1):
        subject = certs[i]
        issuer = certs[i + 1]

        try:
            result = check_single_cert_ocsp(subject, issuer, ocsp_url, timeout)
            results.append(result)
        except OcspError as e:
            logger.warning(f"OCSP check failed for cert {i}: {e}")
            results.append(
                OcspResult(
                    status="unknown",
                    nonce_matches=False,
                    response_valid=False,
                )
            )

    # No certificate checked means no evidence of good standing.
    all_good = bool(results) and all(
        r.status == "good" and r.response_valid for r in results
    )

    worst = "good"
    for r in results:
        if r.status == "revoked":
            worst = "revoked"
            break
        elif r.status == "unknown" and worst == "good":
            worst = "unknown"

    return OcspChainResult(all_good=all_good, results=results, worst_status=worst)


def check_single_cert_ocsp(
    subject: x509.Certificate,
    issuer: x509.Certificate,
    ocsp_url: str = OCSP_BASE_URL,
    timeout: int = OCSP_TIMEOUT_SECONDS,
) -> OcspResult:
    """
    Perform an OCSP check for a single certificate and validate the response.

    Args:
        subject: The certificate to check
        issuer: The issuer certificate
        ocsp_url: OCSP responder URL
        timeout: HTTP request timeout

    Returns:
        OcspResult carrying the responder's status. It is only returned when
        the response is authentic, fresh, about ``subject`` and echoes the
        request nonce, so ``response_valid`` and ``nonce_matches`` are True.

    Raises:
        OcspError: If the request fails or the response does not validate
    """
    # Build OCSP request
    nonce = _new_nonce()
    try:
        builder = ocsp.OCSPRequestBuilder()
        builder = builder.add_certificate(subject, issuer, SHA1())
        builder = builder.add_extension(x509.OCSPNonce(nonce), critical=False)
        ocsp_request = builder.build()
    except Exception as e:
        raise OcspError(f"Failed to build OCSP request: {e}")

    # Serialize to DER
    request_der = ocsp_request.public_bytes(serialization.Encoding.DER)

    # Send HTTP POST
    try:
        response = requests.post(
            ocsp_url,
            data=request_der,
            headers={
                "Content-Type": "application/ocsp-request",
                "Accept": "application/ocsp-response",
            },
            timeout=timeout,
        )
    except requests.exceptions.RequestException as e:
        raise OcspError(f"OCSP HTTP request failed: {e}")

    if response.status_code != 200:
        raise OcspError(f"OCSP responder returned HTTP {response.status_code}")

    # Everything below reads attacker-controlled DER through cryptography's
    # accessors, some of which raise on exotic or malformed content
    # (UnsupportedAlgorithm, ValueError, duplicate extensions). Any such
    # failure means the response cannot be trusted, not that we should crash.
    try:
        return _validate_response(response.content, ocsp_request, issuer, nonce)
    except OcspError:
        raise
    except Exception as e:
        raise OcspError(f"Malformed OCSP response: {type(e).__name__}: {e}")


def _validate_response(
    der: bytes, ocsp_request: ocsp.OCSPRequest, issuer: x509.Certificate, nonce: bytes
) -> OcspResult:
    """Authenticate a DER response to ``ocsp_request`` and extract its status."""
    # Parse OCSP response
    try:
        ocsp_response = ocsp.load_der_ocsp_response(der)
    except Exception as e:
        raise OcspError(f"Failed to parse OCSP response: {e}")

    # Check response status
    if ocsp_response.response_status != ocsp.OCSPResponseStatus.SUCCESSFUL:
        raise OcspError(f"OCSP response status: {ocsp_response.response_status.name}")

    now = _now()

    # Signature: by the issuer, or by a responder the issuer delegated to.
    algorithm = ocsp_response.signature_hash_algorithm
    if algorithm is None:
        raise OcspError("OCSP response uses an unsupported signature algorithm")
    if not any(
        _signature_valid(
            signer.public_key(),
            ocsp_response.signature,
            ocsp_response.tbs_response_bytes,
            algorithm,
        )
        for signer in _authorized_signers(ocsp_response, issuer, now)
    ):
        raise OcspError(
            "OCSP response is not signed by the issuer or a responder it delegated to"
        )

    # The response must answer for the certificate that was asked about.
    try:
        same_cert = (
            ocsp_response.serial_number == ocsp_request.serial_number
            and ocsp_response.issuer_key_hash == ocsp_request.issuer_key_hash
            and ocsp_response.issuer_name_hash == ocsp_request.issuer_name_hash
        )
    except ValueError as e:  # more than one SingleResponse
        raise OcspError(f"Unexpected OCSP response structure: {e}")
    if not same_cert:
        raise OcspError("OCSP response is for a different certificate")

    # Freshness: inside the thisUpdate/nextUpdate window.
    if ocsp_response.this_update_utc > now + OCSP_CLOCK_SKEW:
        raise OcspError(
            f"OCSP response is not yet valid (thisUpdate {ocsp_response.this_update_utc})"
        )
    next_update = ocsp_response.next_update_utc
    if next_update is not None and next_update < now - OCSP_CLOCK_SKEW:
        raise OcspError(f"OCSP response has expired (nextUpdate {next_update})")

    # Nonce: the response must echo ours (NVIDIA's responder always does).
    try:
        echoed = ocsp_response.extensions.get_extension_for_class(x509.OCSPNonce)
    except x509.ExtensionNotFound:
        raise OcspError("OCSP response does not echo the request nonce")
    if echoed.value.nonce != nonce:
        raise OcspError("OCSP response nonce does not match the request")

    # Extract certificate status
    cert_status = ocsp_response.certificate_status
    if cert_status == ocsp.OCSPCertStatus.GOOD:
        status = "good"
    elif cert_status == ocsp.OCSPCertStatus.REVOKED:
        status = "revoked"
    else:
        status = "unknown"

    # Revocation reason
    revocation_reason = None
    if status == "revoked" and ocsp_response.revocation_reason is not None:
        revocation_reason = ocsp_response.revocation_reason.name

    result = OcspResult(
        status=status,
        nonce_matches=True,
        response_valid=True,
        revocation_reason=revocation_reason,
    )

    logger.debug(f"OCSP check: status={status}")
    return result
