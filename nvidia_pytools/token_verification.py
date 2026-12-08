# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Token verification - Verify NRAS EAT token signatures, digests, and nonce.

"""
NRAS EAT token verification.

This module verifies the cryptographic integrity of NRAS attestation responses:
1. JWT signature verification (ES384) using NRAS JWKS public keys, and the
   issuer claim
2. Submodule digest verification (SHA-256 of per-GPU JWTs)
3. EAT nonce verification on the overall token and on every per-GPU token

"""

import hashlib
import re
from typing import Any, Dict, Optional

import jwt
from jwt import PyJWKClient

from . import nvidia_logging
from .fetch import NRAS_JWKS_URL, fetch_nras_jwks

logger = nvidia_logging.get_logger(__name__)

# Expected issuer for NRAS tokens
NRAS_ISSUER = "https://nras.attestation.nvidia.com"

# NRAS nonces are 32 bytes, submitted and echoed as hex.
_NONCE_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class TokenVerificationError(Exception):
    """Exception raised when token verification fails."""

    pass


def verify_token_signature(token: str, jwks_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Verify a JWT's ES384 signature against NRAS JWKS keys and its issuer.

    Args:
        token: Raw JWT string (header.payload.signature)
        jwks_data: JWKS dictionary from fetch_nras_jwks()

    Returns:
        Decoded payload dictionary

    Raises:
        TokenVerificationError: If signature or issuer verification fails
    """
    try:
        # Extract the header to get kid for key lookup
        unverified_header = jwt.get_unverified_header(token)
        kid = unverified_header.get("kid")
        if not kid:
            raise TokenVerificationError("JWT header missing 'kid' field")

        # Find the matching key in JWKS
        signing_key = None
        for key_data in jwks_data.get("keys", []):
            if key_data.get("kid") == kid:
                signing_key = jwt.algorithms.ECAlgorithm.from_jwk(key_data)
                break

        if signing_key is None:
            raise TokenVerificationError(f"No key with kid='{kid}' found in NRAS JWKS")

        # Verify signature and decode. The time claims (iat, nbf, exp) are
        # deliberately not enforced: freshness comes from the caller's nonce,
        # which a relying party issues once per attestation, so a response stays
        # verifiable after NRAS's one-hour token lifetime (recorded responses,
        # audits) and a verifier clock slightly behind NRAS's does not reject
        # a token as "not yet valid".
        payload = jwt.decode(
            token,
            signing_key,
            algorithms=["ES384"],
            options={
                "verify_iss": False,  # Checked exactly below
                "verify_aud": False,
                "verify_exp": False,
                "verify_iat": False,
                "verify_nbf": False,
            },
        )

        # Validate issuer: exact match, not a prefix, and always present on
        # NRAS tokens.
        iss = payload.get("iss")
        if iss != NRAS_ISSUER:
            raise TokenVerificationError(
                f"Unexpected token issuer: {iss!r} (expected {NRAS_ISSUER!r})"
            )

        logger.debug(f"JWT signature verified (kid={kid})")
        return payload

    except jwt.InvalidSignatureError:
        raise TokenVerificationError("JWT signature verification failed")
    except jwt.DecodeError as e:
        raise TokenVerificationError(f"JWT decode error: {e}")
    except TokenVerificationError:
        raise
    except Exception as e:
        raise TokenVerificationError(f"JWT verification error: {e}")


def verify_submod_digests(
    overall_payload: Dict[str, Any], gpu_tokens: Dict[str, str]
) -> None:
    """
    Verify that per-GPU JWT digests match the submods in the overall token.

    The overall EAT token contains:
        "submods": {"GPU-0": ["DIGEST", ["SHA-256", "<hex>"]], ...}

    Each digest is SHA-256 of the entire raw submodule JWT string.

    Args:
        overall_payload: Decoded overall JWT payload
        gpu_tokens: Dict of GPU key -> raw JWT string (e.g. {"GPU-0": "ey..."})

    Raises:
        TokenVerificationError: If any digest mismatches
    """
    submods = overall_payload.get("submods")
    if not submods:
        raise TokenVerificationError("Overall token missing 'submods' field")
    if not isinstance(submods, dict):
        raise TokenVerificationError("Overall token 'submods' is not an object")

    # Submod count must match device token count
    if len(submods) != len(gpu_tokens):
        raise TokenVerificationError(
            f"Submod count mismatch: overall token has {len(submods)} submods, "
            f"but response contains {len(gpu_tokens)} device tokens"
        )

    for gpu_key, raw_token in gpu_tokens.items():
        submod_entry = submods.get(gpu_key)
        if submod_entry is None:
            raise TokenVerificationError(
                f"No submod entry for '{gpu_key}' in overall token"
            )

        # Parse: ["DIGEST", ["SHA-256", "<hex_digest>"]] or ["DIGEST", ["SHA256", "<hex_digest>"]]
        if (
            not isinstance(submod_entry, list)
            or len(submod_entry) != 2
            or submod_entry[0] != "DIGEST"
            or not isinstance(submod_entry[1], list)
            or len(submod_entry[1]) != 2
            or submod_entry[1][0] not in ("SHA256", "SHA-256")
            or not isinstance(submod_entry[1][1], str)
        ):
            raise TokenVerificationError(
                f"Invalid submod format for '{gpu_key}': {submod_entry}"
            )
        if not isinstance(raw_token, str):
            raise TokenVerificationError(
                f"Device token for '{gpu_key}' is not a string"
            )

        expected_digest = submod_entry[1][1].lower()
        actual_digest = hashlib.sha256(raw_token.encode("ascii")).hexdigest()

        if actual_digest != expected_digest:
            raise TokenVerificationError(
                f"Submod digest mismatch for '{gpu_key}': "
                f"expected {expected_digest}, got {actual_digest}"
            )

        logger.debug(f"Submod digest verified for {gpu_key}")


def verify_eat_nonce(
    payload: Dict[str, Any], expected_nonce: str, token_name: str = "Overall token"
) -> None:
    """
    Verify that a token's EAT nonce matches the submitted nonce.

    Args:
        payload: Decoded JWT payload (overall or per-GPU)
        expected_nonce: The nonce originally submitted to NRAS (hex string)
        token_name: Used in error messages

    Raises:
        TokenVerificationError: If the nonce is missing, malformed or different
    """
    eat_nonce = payload.get("eat_nonce")
    if eat_nonce is None:
        raise TokenVerificationError(f"{token_name} missing 'eat_nonce' field")
    if not isinstance(eat_nonce, str):
        raise TokenVerificationError(f"{token_name} 'eat_nonce' is not a string")

    if eat_nonce.lower() != expected_nonce.lower():
        raise TokenVerificationError(
            f"{token_name} EAT nonce mismatch: expected {expected_nonce}, got {eat_nonce}"
        )

    logger.debug(f"{token_name} EAT nonce verified")


def verify_nras_response(
    nras_response: list,
    nonce: str,
    jwks: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Perform full cryptographic verification of an NRAS attestation response.

    1. Verify the overall JWT signature (ES384) against the NRAS JWKS and its
       issuer
    2. Verify each per-GPU JWT the same way, and that it carries the nonce
    3. Verify submod digests (SHA-256 of per-GPU JWTs)
    4. Verify the overall token's EAT nonce matches the submitted nonce

    Args:
        nras_response: Raw NRAS response [["JWT", "<overall>"], {"GPU-0": "<token>", ...}]
        nonce: The nonce originally submitted to NRAS (64 hex characters)
        jwks: Pre-fetched JWKS (if None, will be fetched from NRAS)

    Returns:
        Decoded overall payload dictionary

    Raises:
        TokenVerificationError: If any verification step fails
    """
    nvidia_logging.log_section_header("NRAS TOKEN VERIFICATION")

    if not isinstance(nonce, str) or not _NONCE_RE.match(nonce):
        raise TokenVerificationError("nonce must be a 64-character hexadecimal string")

    # Parse response structure
    if not isinstance(nras_response, list) or len(nras_response) < 2:
        raise TokenVerificationError("Invalid NRAS response format")

    first = nras_response[0]
    if not isinstance(first, list) or len(first) < 2 or not isinstance(first[1], str):
        raise TokenVerificationError("Invalid NRAS response: missing overall token")

    overall_token = first[1]
    gpu_tokens = nras_response[1] if isinstance(nras_response[1], dict) else {}
    if not gpu_tokens:
        raise TokenVerificationError("Invalid NRAS response: no device tokens")

    # Fetch JWKS if not provided
    if jwks is None:
        logger.info("Fetching NRAS JWKS for token verification")
        jwks = fetch_nras_jwks()

    # Step 1: Verify overall JWT signature
    overall_payload = verify_token_signature(overall_token, jwks)
    nvidia_logging.log_verification_step(
        "Overall JWT signature (ES384)", "PASS", log=logger
    )

    # Step 2: Verify each per-GPU JWT signature and nonce, and check for NRAS errors
    for gpu_key, gpu_token in gpu_tokens.items():
        if not isinstance(gpu_token, str):
            raise TokenVerificationError(
                f"Device token for '{gpu_key}' is not a string"
            )
        device_payload = verify_token_signature(gpu_token, jwks)
        nvidia_logging.log_verification_step(
            f"{gpu_key} JWT signature (ES384)", "PASS", log=logger
        )
        # Check for NRAS error details in device claims
        error_details = device_payload.get("x-nvidia-error-details")
        if error_details:
            raise TokenVerificationError(
                f"NRAS reported error for '{gpu_key}': {error_details}"
            )
        verify_eat_nonce(device_payload, nonce, f"{gpu_key} token")

    # Step 3: Verify submod digests
    verify_submod_digests(overall_payload, gpu_tokens)
    nvidia_logging.log_verification_step("Submod digests (SHA-256)", "PASS", log=logger)

    # Step 4: Verify nonce
    verify_eat_nonce(overall_payload, nonce)
    nvidia_logging.log_verification_step("EAT nonce", "PASS", log=logger)

    logger.info("NRAS token verification: all checks passed")
    return overall_payload
