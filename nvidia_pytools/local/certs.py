# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Certificate chain validation and FWID extraction.

"""
Certificate chain validation for GPU attestation.

Validates the device certificate chain against the NVIDIA Device Identity CA
root, extracts HW model and FWID from certificate extensions.
"""

import datetime
from typing import List, Optional, Tuple

from cryptography import x509
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509 import load_pem_x509_certificate
from cryptography.x509.oid import ObjectIdentifier

from .. import nvidia_logging
from .constants import DEVICE_ROOT_CERT_PEM, FWID_OID_BLACKWELL, FWID_OID_HOPPER
from .signature import split_pem_chain

logger = nvidia_logging.get_logger(__name__)


class CertChainError(Exception):
    """Raised when certificate chain validation fails."""

    pass


def validate_cert_chain(
    cert_chain_pem: str,
    root_cert_pem: str = DEVICE_ROOT_CERT_PEM,
) -> List[x509.Certificate]:
    """
    Validate a certificate chain against a root CA.

    Verifies that each certificate is signed by the next in the chain,
    and the last certificate is signed by (or is) the root CA.

    Args:
        cert_chain_pem: PEM string of the full certificate chain
            (leaf first, intermediates in order)
        root_cert_pem: PEM string of the trusted root CA

    Returns:
        List of parsed x509.Certificate objects (leaf first)

    Raises:
        CertChainError: If validation fails
    """
    # Parse all certs in the chain
    pem_list = split_pem_chain(cert_chain_pem)
    if not pem_list:
        raise CertChainError("Empty certificate chain")

    certs = []
    for i, pem in enumerate(pem_list):
        try:
            cert = load_pem_x509_certificate(pem.encode("utf-8"))
            certs.append(cert)
        except Exception as e:
            raise CertChainError(f"Failed to parse certificate {i}: {e}")

    # Parse root CA
    try:
        root_cert = load_pem_x509_certificate(root_cert_pem.encode("utf-8"))
    except Exception as e:
        raise CertChainError(f"Failed to parse root CA certificate: {e}")

    # Verify chain: each cert[i] is signed by cert[i+1], last by root
    chain_with_root = certs + [root_cert]
    for i in range(len(chain_with_root) - 1):
        subject_cert = chain_with_root[i]
        issuer_cert = chain_with_root[i + 1]

        try:
            issuer_public_key = issuer_cert.public_key()
            # Verify signature on subject cert
            issuer_public_key.verify(
                subject_cert.signature,
                subject_cert.tbs_certificate_bytes,
                ec.ECDSA(subject_cert.signature_hash_algorithm),
            )
        except Exception as e:
            raise CertChainError(
                f"Certificate chain verification failed at position {i}: {e}"
            )

    logger.debug(f"Certificate chain validated ({len(certs)} certs)")
    return certs


def check_cert_expiration(
    certs: List[x509.Certificate],
) -> Tuple[bool, Optional[datetime.datetime]]:
    """
    Check that every certificate in the chain is within its validity period.

    Args:
        certs: List of parsed certificates

    Returns:
        Tuple of (is_valid, earliest_expiration):
            - is_valid: True if every cert's notBefore <= now < notAfter
            - earliest_expiration: The earliest notAfter in the chain
    """
    now = datetime.datetime.now(datetime.timezone.utc)
    min_expiry = None
    not_yet_valid = False

    for cert in certs:
        not_after = cert.not_valid_after_utc
        if min_expiry is None or not_after < min_expiry:
            min_expiry = not_after
        if cert.not_valid_before_utc > now:
            not_yet_valid = True

    is_valid = min_expiry is not None and min_expiry > now and not not_yet_valid
    return is_valid, min_expiry


def extract_hwmodel(certs: List[x509.Certificate]) -> Optional[str]:
    """
    Extract the hardware model from the certificate chain.

    Args:
        certs: List of parsed certificates (leaf first)

    Returns:
        Hardware model string, or None if not found
    """
    if len(certs) < 2:
        return None
    try:
        cn_attrs = certs[1].subject.get_attributes_for_oid(x509.oid.NameOID.COMMON_NAME)
        if cn_attrs:
            return cn_attrs[0].value
    except Exception:
        pass
    return None


def extract_ueid(certs: List[x509.Certificate]) -> Optional[str]:
    """
    Extract the UEID from the certificate chain.

    Args:
        certs: List of parsed certificates (leaf first)

    Returns:
        UEID decimal string, or None if not available
    """
    if not certs:
        return None
    try:
        return str(certs[0].serial_number)
    except Exception:
        return None


def extract_fwid(cert: x509.Certificate, arch: str) -> Optional[bytes]:
    """
    Extract FWID from the leaf certificate extension.

    For Hopper: OID 2.23.133.5.4.1, last 48 bytes of extension value
    For Blackwell: OID 2.23.133.5.4.1.1, parse ASN.1 sequence

    Args:
        cert: Leaf certificate
        arch: GPU architecture ("HOPPER" or "BLACKWELL")

    Returns:
        FWID bytes, or None if not found
    """
    if arch == "HOPPER":
        return _extract_fwid_hopper(cert)
    elif arch == "BLACKWELL":
        return _extract_fwid_blackwell(cert)
    return None


def _extract_fwid_hopper(cert: x509.Certificate) -> Optional[bytes]:
    """Extract FWID for Hopper architecture (last 48 bytes of extension)."""
    try:
        oid = ObjectIdentifier(FWID_OID_HOPPER)
        ext = cert.extensions.get_extension_for_oid(oid)
        ext_data = ext.value.value
        # Last 48 bytes (SHA-384 hash size)
        if len(ext_data) >= 48:
            return ext_data[-48:]
    except x509.ExtensionNotFound:
        pass
    except Exception as e:
        logger.debug(f"FWID extraction (Hopper) failed: {e}")
    return None


def _extract_fwid_blackwell(cert: x509.Certificate) -> Optional[bytes]:
    """
    Extract FWID for Blackwell architecture.

    Parse ASN.1 SEQUENCE to find FWID list; extract first FWID hash value.
    """
    try:
        oid = ObjectIdentifier(FWID_OID_BLACKWELL)
        ext = cert.extensions.get_extension_for_oid(oid)
        ext_data = ext.value.value

        from asn1crypto import core as asn1
        from cryptography.hazmat.primitives.serialization import Encoding

        seq = asn1.Sequence.load(ext_data)
        if len(seq) > 6:
            fwid_list = seq[6]
            if hasattr(fwid_list, "__iter__") and len(fwid_list) > 0:
                first_fwid = fwid_list[0]
                if len(first_fwid) > 1:
                    return bytes(first_fwid[1])
    except x509.ExtensionNotFound:
        pass
    except ImportError:
        logger.warning(
            "asn1crypto not installed — cannot extract Blackwell FWID. "
            "Install with: pip install asn1crypto"
        )
    except Exception as e:
        logger.debug(f"FWID extraction (Blackwell) failed: {e}")
    return None
