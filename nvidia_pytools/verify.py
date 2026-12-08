# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# GPU attestation verification — shared entry points and envelope parsing.

"""
High-level GPU attestation verification.

This module provides the primary entry points for verifying NVIDIA GPU
attestation evidence. It handles envelope parsing and dispatches to either
remote (NRAS) or local verification based on the mode parameter.
"""

import argparse
import base64
import json
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

from . import nvidia_logging
from .claims import GpuClaims
from .collateral import GpuCollateral, GpuCollateralRefs
from .options import LocalVerifyOptions
from .policy import AttestationPolicy, PolicyValidationError
from .remote import remote_verify

logger = nvidia_logging.get_logger(__name__)

# Supported GPU architectures
SUPPORTED_GPU_ARCHITECTURES = ["HOPPER", "BLACKWELL"]

# Verification modes
MODE_REMOTE = "remote"
MODE_LOCAL = "local"

# The nonce issued to the agent: 32 bytes as hex.
_NONCE_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def verify_gpu_evidence(
    gpu_evidence_b64: str,
    device_index: int = 0,
    policy: Optional[AttestationPolicy] = None,
    expected_nonce: Optional[str] = None,
    mode: str = MODE_REMOTE,
    collateral: Optional[GpuCollateral] = None,
    options: Optional[LocalVerifyOptions] = None,
) -> Tuple[bool, Optional[GpuClaims], Optional[str]]:
    """
    Verify a single GPU's attestation evidence.

    This is the primary entry point for GPU attestation verification.
    Parses the evidence envelope and dispatches to remote (NRAS) or local
    verification based on the mode parameter.

    Args:
        gpu_evidence_b64: Base64-encoded GPU attestation evidence envelope
            (JSON containing arch, certificate, evidence, nonce)
        device_index: GPU device index (0-based)
        policy: Optional AttestationPolicy to validate claims against
        expected_nonce: Optional nonce that was issued to the GPU agent.
            If provided, the nonce in the evidence envelope must match.
        mode: Verification mode — "remote" (NRAS) or "local"
        collateral: Optional pre-fetched collateral (local mode only). RIMs
            present in ``collateral.rims`` are used as-is; any that are missing
            are fetched from the RIM service and stored back into the object so
            the caller can persist them. Ignored in remote mode.
        options: Local-mode verdict options (see
            :class:`~nvidia_pytools.options.LocalVerifyOptions`); the strict
            defaults apply when omitted. Ignored in remote mode.

    Returns:
        Tuple of (is_verified, claims, error_message):
            - is_verified: True only when the verification backend accepted
              the evidence and the policy, if one is given, is satisfied. A
              policy can only tighten the verdict, never override a failed
              verification.
            - claims: GpuClaims whenever the backend produced them, also on
              failure so the caller can log or inspect them; None otherwise
            - error_message: Error string on failure, None on success
    """
    nvidia_logging.log_function_entry("verify_gpu_evidence", device_index=device_index)
    nvidia_logging.log_section_header("GPU ATTESTATION VERIFICATION")

    # Step 1: Parse the evidence envelope (shared for both modes)
    envelope, error = _parse_evidence_envelope(gpu_evidence_b64, device_index)
    if error:
        return False, None, error

    arch = envelope["arch"]
    certificate = envelope["certificate"]
    evidence = envelope["evidence"]
    nonce = envelope["nonce"]

    # Step 2: Verify nonce matches expected (if provided)
    if expected_nonce is not None:
        if nonce.lower() != expected_nonce.lower():
            return (
                False,
                None,
                f"GPU {device_index}: evidence nonce does not match expected nonce",
            )
        nvidia_logging.log_verification_step("Nonce freshness", "PASS", log=logger)

    # Step 3: Dispatch to verification backend
    if mode == MODE_REMOTE:
        ok, claims, error = remote_verify(
            nonce=nonce,
            arch=arch,
            evidence=evidence,
            certificate=certificate,
            device_index=device_index,
        )
    elif mode == MODE_LOCAL:
        from .local import local_verify

        ok, claims, error = local_verify(
            nonce=nonce,
            arch=arch,
            evidence=evidence,
            certificate=certificate,
            device_index=device_index,
            collateral=collateral,
            options=options,
        )
    else:
        return False, None, f"GPU {device_index}: unknown verification mode '{mode}'"

    if claims is None:
        return False, None, error

    if not ok:
        return False, claims, error

    # Step 4: Policy validation (can only tighten the backend's verdict)
    if policy is not None:
        try:
            policy.validate_claims(claims)
        except PolicyValidationError as e:
            nvidia_logging.log_verification_step(
                "Policy validation", "FAIL", str(e), log=logger
            )
            return (
                False,
                claims,
                f"GPU {device_index}: policy validation failed: {e}",
            )
        nvidia_logging.log_verification_step("Policy validation", "PASS", log=logger)

    logger.info(f"GPU {device_index} ({arch}): verification successful")
    nvidia_logging.log_function_exit("verify_gpu_evidence", "verified")
    return True, claims, None


def _parse_evidence_envelope(
    gpu_evidence_b64: str, device_index: int
) -> Tuple[Optional[Dict[str, str]], Optional[str]]:
    """
    Parse and validate the GPU evidence envelope (shared logic).

    Returns:
        Tuple of (envelope_dict, error_message). On success error is None.
    """
    # Decode outer base64
    try:
        gpu_envelope_raw = base64.b64decode(gpu_evidence_b64)
    except Exception as e:
        return None, f"GPU {device_index}: failed to decode evidence: {e}"

    if len(gpu_envelope_raw) == 0:
        return None, f"GPU {device_index}: empty evidence"

    # Parse JSON
    try:
        gpu_envelope = json.loads(gpu_envelope_raw)
    except json.JSONDecodeError as e:
        return None, f"GPU {device_index}: invalid evidence JSON: {e}"
    if not isinstance(gpu_envelope, dict):
        return None, f"GPU {device_index}: invalid evidence JSON: expected an object"

    # Validate required fields: present, non-empty strings
    missing_fields = [
        k
        for k in ["arch", "certificate", "evidence", "nonce"]
        if not gpu_envelope.get(k) or not isinstance(gpu_envelope[k], str)
    ]
    if missing_fields:
        return None, f"GPU {device_index}: missing fields: {missing_fields}"

    if not _NONCE_RE.match(gpu_envelope["nonce"]):
        return (
            None,
            f"GPU {device_index}: nonce must be a 64-character hexadecimal string",
        )

    # Validate architecture
    arch = gpu_envelope["arch"]
    if arch not in SUPPORTED_GPU_ARCHITECTURES:
        return None, f"GPU {device_index}: unsupported architecture '{arch}'"

    return gpu_envelope, None


def get_collateral_refs(
    gpu_evidence_b64: str, device_index: int = 0
) -> GpuCollateralRefs:
    """
    Parse evidence far enough to determine which collateral is required.

    This lets a caller (e.g. an attestation service with a shared cache) look
    up the correct RIMs from its cache before invoking local verification, then
    pass any cached collateral into ``verify_gpu_evidence(..., collateral=...)``.

    Only the evidence envelope and the SPDM attestation report are parsed here;
    no signatures, certificates, RIMs, or measurements are verified. The full
    checks still run inside ``verify_gpu_evidence`` / ``local_verify``.

    Args:
        gpu_evidence_b64: Base64-encoded GPU attestation evidence envelope
        device_index: GPU device index (0-based), used for error messages

    Returns:
        GpuCollateralRefs with the architecture and the driver/VBIOS RIM IDs

    Raises:
        ValueError: If the envelope or attestation report cannot be parsed
    """
    envelope, error = _parse_evidence_envelope(gpu_evidence_b64, device_index)
    if error:
        raise ValueError(error)

    # Local-only imports (heavy deps: cryptography/lxml). Kept lazy so remote
    # verification does not require them.
    from .local.report import ReportParseError, parse_attestation_report
    from .local.rim import construct_driver_rim_id, construct_vbios_rim_id

    arch = envelope["arch"]
    try:
        report = parse_attestation_report(envelope["evidence"], envelope["certificate"])
    except ReportParseError as e:
        raise ValueError(f"GPU {device_index}: report parse error: {e}")

    opaque = report.opaque_data
    driver_rim_id = construct_driver_rim_id(
        arch, opaque.driver_version or "", opaque.chip_info or None
    )
    vbios_rim_id = construct_vbios_rim_id(
        opaque.project or "",
        opaque.project_sku or "",
        opaque.chip_sku or "",
        opaque.vbios_version or "",
    )

    return GpuCollateralRefs(
        arch=arch,
        driver_rim_id=driver_rim_id,
        vbios_rim_id=vbios_rim_id,
    )


def verify_gpu_attestation(
    gpu_evidence_list: List[Dict[str, Any]],
    policy: Optional[AttestationPolicy] = None,
    expected_nonce: Optional[str] = None,
    mode: str = MODE_REMOTE,
    options: Optional[LocalVerifyOptions] = None,
) -> Tuple[bool, List[Optional[GpuClaims]], Optional[str]]:
    """
    Verify multiple GPUs' attestation evidence.

    Args:
        gpu_evidence_list: List of dicts with "evidence" (base64), "device-index" (int),
            and "type" (str) keys.
        policy: Optional AttestationPolicy for claims validation
        expected_nonce: Optional nonce that was issued to the GPU agent.
            If provided, each evidence envelope's nonce must match.
        mode: Verification mode — "remote" (NRAS) or "local"

    Returns:
        Tuple of (all_verified, claims_list, first_error):
            - all_verified: True if all GPUs pass
            - claims_list: List of GpuClaims (one per GPU, None if failed)
            - first_error: First error message, or None if all pass
    """
    nvidia_logging.log_function_entry(
        "verify_gpu_attestation", count=len(gpu_evidence_list)
    )

    sorted_list = sorted(gpu_evidence_list, key=lambda e: e.get("device-index", 0))
    claims_list = []

    for entry in sorted_list:
        device_index = entry.get("device-index", 0)
        evidence_b64 = entry.get("evidence", "")

        ok, claims, error = verify_gpu_evidence(
            gpu_evidence_b64=evidence_b64,
            device_index=device_index,
            policy=policy,
            expected_nonce=expected_nonce,
            mode=mode,
            options=options,
        )

        claims_list.append(claims)

        if not ok:
            return False, claims_list, error

    return True, claims_list, None


def main():
    """CLI entry point for nvidia-verify."""
    parser = argparse.ArgumentParser(
        description="Verify NVIDIA GPU attestation evidence"
    )
    parser.add_argument(
        "evidence_file",
        help="Path to file containing base64-encoded GPU evidence envelope",
    )
    parser.add_argument(
        "--mode",
        "-m",
        choices=[MODE_REMOTE, MODE_LOCAL],
        default=MODE_REMOTE,
        help="Verification mode: 'remote' (NRAS) or 'local' (default: remote)",
    )
    parser.add_argument(
        "--policy",
        "-p",
        help="Path to policy JSON file for claims validation",
    )
    parser.add_argument(
        "--nonce",
        "-n",
        help="Expected nonce (hex string) to verify against the evidence",
    )
    parser.add_argument(
        "--ocsp-optional",
        action="store_true",
        help="Local mode: do not fail when a certificate's OCSP status cannot be "
        "established as good (unknown, invalid response, responder unreachable); "
        "revoked still fails. The status is always recorded in the claims.",
    )
    parser.add_argument(
        "--allow-expired-certs",
        action="store_true",
        help="Local mode: do not fail on a device or RIM signing certificate chain "
        "outside its validity period; it is recorded as 'expired' in the claims.",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose output")
    parser.add_argument("--quiet", "-q", action="store_true", help="Quiet output")

    args = parser.parse_args()
    nvidia_logging.setup_cli_logging(verbose=args.verbose, quiet=args.quiet)
    options = LocalVerifyOptions(
        ocsp_required=not args.ocsp_optional,
        allow_expired_certs=args.allow_expired_certs,
    )

    # Load evidence (file contains base64-encoded envelope as produced by the GPU agent)
    with open(args.evidence_file, "r") as f:
        evidence_b64 = f.read().strip()

    # Load optional policy
    policy = None
    if args.policy:
        policy = AttestationPolicy(policy_file=args.policy)

    # Verify
    ok, claims, error = verify_gpu_evidence(
        gpu_evidence_b64=evidence_b64,
        device_index=0,
        policy=policy,
        expected_nonce=args.nonce,
        mode=args.mode,
        options=options,
    )

    if ok:
        logger.info("GPU attestation verification: PASSED")
        if claims:
            logger.info(f"  Hardware model: {claims.hwmodel}")
            logger.info(f"  Driver version: {claims.driver_version}")
            logger.info(f"  vBIOS version: {claims.vbios_version}")
            logger.info(f"  Secure boot: {claims.secboot}")
            logger.info(f"  Debug status: {claims.dbgstat}")
            logger.info(f"  Measurements: {claims.measres}")
            eat_nonce = claims.raw_overall_claims.get("eat_nonce")
            if eat_nonce:
                logger.info(f"  Nonce: {eat_nonce}")
        sys.exit(0)
    else:
        logger.error(f"GPU attestation verification: FAILED - {error}")
        sys.exit(1)
