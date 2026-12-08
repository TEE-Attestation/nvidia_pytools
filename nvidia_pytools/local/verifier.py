# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Local GPU attestation verification pipeline.

"""
Local GPU attestation verifier.

Implements :func:`local_verify`, the end-to-end local verification pipeline:
it parses the SPDM attestation report, validates signatures and certificate
chains, fetches and verifies the driver/VBIOS RIMs, compares runtime
measurements against golden values, and assembles the v3.0 claim set.
"""

import datetime
from typing import Any, Dict, List, Optional, Tuple

from cryptography import x509

from .. import nvidia_logging
from ..claims import GpuClaims
from ..collateral import GpuCollateral
from ..options import LocalVerifyOptions
from .certs import (
    CertChainError,
    check_cert_expiration,
    extract_fwid,
    extract_hwmodel,
    extract_ueid,
    validate_cert_chain,
)
from .constants import (
    DEVICE_ROOT_CERT_PEM,
    OCSP_BASE_URL,
    RIM_ROOT_CERT_PEM,
    SPDM_NONCE_SIZE,
)
from .measurements import MeasurementMismatchError, compare_measurements
from .ocsp import OcspChainResult, check_cert_chain_ocsp
from .report import ReportParseError, parse_attestation_report
from .rim import (
    ParsedRim,
    RimError,
    construct_driver_rim_id,
    construct_vbios_rim_id,
    fetch_rim,
    parse_rim_xml,
    verify_rim_signature,
)
from .signature import (
    SignatureVerificationError,
    extract_leaf_cert_pem,
    verify_report_signature,
)

logger = nvidia_logging.get_logger(__name__)


def _build_cert_chain_claim(
    earliest_expiry: Optional[datetime.datetime],
    certs_valid: bool,
    ocsp_result: Optional[OcspChainResult],
) -> Dict[str, Any]:
    """
    Build a cert-chain claim object.

    """
    expiration_iso = ""
    if earliest_expiry is not None:
        expiration_iso = earliest_expiry.strftime("%Y-%m-%dT%H:%M:%SZ")

    cert_status = "valid" if certs_valid else "expired"

    if ocsp_result is None or not ocsp_result.results:
        ocsp_status = "undefined"
        nonce_matches = False
        response_valid = False
        revocation_reason = None
    else:
        ocsp_status = ocsp_result.worst_status  # "good" | "revoked" | "unknown"
        nonce_matches = all(r.nonce_matches for r in ocsp_result.results)
        response_valid = all(r.response_valid for r in ocsp_result.results)
        revocation_reason = None
        for r in ocsp_result.results:
            if r.status == "revoked" and r.revocation_reason:
                revocation_reason = r.revocation_reason
                break

    return {
        "x-nvidia-cert-expiration-date": expiration_iso,
        "x-nvidia-cert-status": cert_status,
        "x-nvidia-cert-ocsp-status": ocsp_status,
        "x-nvidia-cert-revocation-reason": revocation_reason,
        "x-nvidia-cert-ocsp-nonce-matches": nonce_matches,
        "x-nvidia-cert-ocsp-response-valid": response_valid,
    }


def _chain_status(
    certs: List[x509.Certificate],
    label: str,
    skip_leaf: bool,
    options: LocalVerifyOptions,
    device_index: int,
) -> Tuple[Dict[str, Any], List[str]]:
    """
    Validity period and OCSP status of an already anchored chain.

    Args:
        label: Names the chain in failures and logs ("attestation report",
            "driver RIM", "vbios RIM")

    Returns:
        Tuple of (cert_chain_claim, failures). ``failures`` lists what makes
        the chain unacceptable under ``options``, without the "GPU n: "
        prefix; a revoked certificate is always in it.
    """
    log_prefix = f"GPU {device_index}: {label}"
    certs_valid, earliest_expiry = check_cert_expiration(certs)
    failures = []
    if not certs_valid:
        logger.warning(f"{log_prefix} certificate chain outside its validity period")
        if not options.allow_expired_certs:
            failures.append(
                f"{label} certificate chain outside its validity period "
                f"(earliest notAfter {earliest_expiry})"
            )

    # Never raises: a certificate whose status could not be established is an
    # unknown/invalid entry in the result.
    ocsp_result = check_cert_chain_ocsp(certs, OCSP_BASE_URL, skip_leaf=skip_leaf)

    if not ocsp_result.results:
        if options.ocsp_required:
            failures.append(f"{label} certificate chain OCSP status undefined")
    elif ocsp_result.worst_status == "revoked":
        failures.append(f"{label} certificate chain revoked")
    elif not ocsp_result.all_good:
        logger.warning(
            f"{log_prefix} certificate chain OCSP status: {ocsp_result.worst_status}"
        )
        if options.ocsp_required:
            failures.append(
                f"{label} certificate chain OCSP status {ocsp_result.worst_status}"
            )
    else:
        nvidia_logging.log_verification_step(
            f"{log_prefix} OCSP check", "PASS", log=logger
        )

    return _build_cert_chain_claim(earliest_expiry, certs_valid, ocsp_result), failures


def _verify_rim_cert_chain(
    rim: ParsedRim, device_index: int, rim_label: str, options: LocalVerifyOptions
) -> Tuple[Dict[str, Any], List[str], Optional[str]]:
    """
    Validate a RIM's embedded certificate chain against the RIM root CA and
    OCSP-check it. The XML signature itself is verified separately.

    Returns:
        Tuple of (cert_chain_claim, failures, error). ``error`` is non-None on
        a hard failure (the chain could not be anchored to the trusted RIM root
        CA); ``failures`` are the verdict failures from :func:`_chain_status`.
    """
    if not rim.cert_chain_pems:
        return {}, [], f"GPU {device_index}: {rim_label} RIM has no certificate chain"

    chain_pem = "\n".join(rim.cert_chain_pems)
    try:
        rim_certs = validate_cert_chain(chain_pem, RIM_ROOT_CERT_PEM)
    except CertChainError as e:
        return {}, [], f"GPU {device_index}: {rim_label} RIM cert chain invalid: {e}"

    claim, failures = _chain_status(
        rim_certs, f"{rim_label} RIM", False, options, device_index
    )
    return claim, failures, None


def _get_or_fetch_rim(collateral: GpuCollateral, rim_id: str) -> bytes:
    """
    Return the RIM XML for ``rim_id`` from the provided collateral if present,
    otherwise fetch it from the RIM service and store it back into the
    collateral so the caller can persist newly fetched RIMs.

    Raises:
        RimError: If the RIM has to be fetched and the fetch fails.
    """
    cached = collateral.rims.get(rim_id)
    if cached is not None:
        logger.debug(f"Using cached RIM for {rim_id}")
        return cached
    xml_bytes, _ = fetch_rim(rim_id)
    collateral.rims[rim_id] = xml_bytes
    return xml_bytes


def _fetch_and_verify_rim(
    collateral: GpuCollateral,
    rim_id: str,
    expected_version: str,
    rim_label: str,
    device_index: int,
    options: LocalVerifyOptions,
) -> Tuple[ParsedRim, Dict[str, Any], List[str]]:
    """
    Fetch, parse, and fully verify a single RIM (driver or VBIOS).

    Runs the cache-aware fetch, SWID parse + schema validation, XML signature
    verification, version match against the evidence, and certificate-chain
    validation + OCSP.

    Returns:
        Tuple of ``(rim, cert_chain_claim, failures)`` on success; ``failures``
        are the chain's verdict failures under ``options`` (see
        :func:`_chain_status`).

    Raises:
        RimError: If any step fails; the message is formatted for the
            caller to return as-is.
    """
    try:
        xml = _get_or_fetch_rim(collateral, rim_id)
        rim = parse_rim_xml(xml, rim_id)
        verify_rim_signature(rim)
    except RimError as e:
        raise RimError(f"GPU {device_index}: {rim_label} RIM error: {e}") from e

    if rim.version != expected_version:
        raise RimError(
            f"GPU {device_index}: {rim_label} RIM version mismatch: "
            f"RIM '{rim.version}' != evidence '{expected_version}'"
        )

    cert_chain_claim, failures, rim_err = _verify_rim_cert_chain(
        rim, device_index, rim_label, options
    )
    if rim_err:
        raise RimError(rim_err)

    return rim, cert_chain_claim, failures


def local_verify(
    *,
    nonce: str,
    arch: str,
    evidence: str,
    certificate: str,
    device_index: int = 0,
    collateral: Optional[GpuCollateral] = None,
    options: Optional[LocalVerifyOptions] = None,
) -> Tuple[bool, Optional[GpuClaims], Optional[str]]:
    """
    Verify GPU evidence locally (without NRAS).

    The GPU architecture is validated first, then the pipeline runs:
      1. Parse the attestation report (SPDM request/response + signature)
      2. Extract the leaf certificate from the chain
      3. Verify the outer signature using the leaf cert
      4. Validate the device certificate chain (anchored to the device root CA)
      5. Check certificate expiration
      6. OCSP-check the device certificate chain
      7. Verify the nonce matches
      8. Extract the GPU opaque-data fields
      9. Verify the report FWID matches the certificate extension
      10. Fetch and verify the driver RIM (signature, version, cert chain)
      11. Fetch and verify the VBIOS RIM (signature, version, cert chain)
      12. Compare runtime measurements against the RIM golden values
      13. Assemble the claims (v3.0)

    Args:
        nonce: 64-char hex nonce from the evidence envelope
        arch: GPU architecture ("HOPPER" or "BLACKWELL")
        evidence: Base64-encoded inner evidence (raw attestation report)
        certificate: Base64-encoded certificate chain (PEM)
        device_index: GPU device index (0-based)
        collateral: Optional pre-fetched collateral. Driver/VBIOS RIMs present
            in ``collateral.rims`` (keyed by RIM ID) are used directly; any that
            are missing are fetched from the RIM service and stored back into
            the object so the caller can persist them.
        options: What the verdict requires of the certificate chains; see
            :class:`LocalVerifyOptions`. Defaults to its strict defaults.

    Returns:
        Tuple of ``(is_verified, claims, error_message)``.

        ``claims`` is returned even when ``is_verified`` is ``False`` so the
        caller can log them or apply a policy that explains the failure. It is
        ``None`` only on a hard failure where no meaningful claim set can be
        produced (unsupported arch, unparseable report, bad outer signature,
        un-anchorable cert chain, or a RIM that cannot be
        fetched/parsed/version-matched).

        ``is_verified`` is the verifier's own verdict: ``True`` only when the
        measurements match and every certificate chain (device, driver RIM,
        VBIOS RIM) is acceptable under ``options``. By default that means
        within its validity period and with an authenticated OCSP ``good``
        for every certificate; a revoked chain always fails. The claims record
        the chain status in full either way.
    """
    nvidia_logging.log_function_entry(
        "local_verify", device_index=device_index, arch=arch
    )

    if collateral is None:
        collateral = GpuCollateral()
    if options is None:
        options = LocalVerifyOptions()

    from ..verify import SUPPORTED_GPU_ARCHITECTURES

    arch_check = arch in SUPPORTED_GPU_ARCHITECTURES
    if not arch_check:
        return (
            False,
            None,
            f"GPU {device_index}: unsupported architecture '{arch}' "
            f"(supported: {', '.join(SUPPORTED_GPU_ARCHITECTURES)})",
        )

    # ── Step 1: Parse attestation report ──
    try:
        report = parse_attestation_report(evidence, certificate)
    except ReportParseError as e:
        return False, None, f"GPU {device_index}: report parse error: {e}"

    nvidia_logging.log_verification_step("Parse attestation report", "PASS", log=logger)

    # ── Step 2: Extract the leaf certificate from the parsed chain ──
    chain_pem = report.cert_chain_pem
    try:
        leaf_pem = extract_leaf_cert_pem(chain_pem)
    except SignatureVerificationError as e:
        return False, None, f"GPU {device_index}: no leaf certificate in chain: {e}"

    # ── Step 3: Verify outer signature ──
    try:
        verify_report_signature(
            report.data_without_signature, report.outer_signature, leaf_pem
        )
    except SignatureVerificationError as e:
        return False, None, f"GPU {device_index}: signature verification failed: {e}"

    nvidia_logging.log_verification_step("Report signature", "PASS", log=logger)

    # ── Step 4: Validate device certificate chain ──
    try:
        certs = validate_cert_chain(chain_pem, DEVICE_ROOT_CERT_PEM)
    except CertChainError as e:
        return False, None, f"GPU {device_index}: certificate chain invalid: {e}"

    nvidia_logging.log_verification_step("Certificate chain", "PASS", log=logger)

    # ── Steps 5 and 6: validity period and OCSP (device chain; leaf skipped) ──
    # Failures are collected, not returned: the pipeline still produces the
    # full claim set so the caller can see what was wrong.
    ar_cert_chain_claim, chain_failures = _chain_status(
        certs, "attestation report", True, options, device_index
    )

    # ── Step 7: Verify nonce ──
    try:
        expected_nonce_bytes = bytes.fromhex(nonce)
    except ValueError:
        return False, None, f"GPU {device_index}: nonce is not valid hex"
    if len(expected_nonce_bytes) != SPDM_NONCE_SIZE:
        return (
            False,
            None,
            f"GPU {device_index}: nonce must be {SPDM_NONCE_SIZE} bytes "
            f"({SPDM_NONCE_SIZE * 2} hex chars)",
        )
    if report.spdm_request.nonce != expected_nonce_bytes:
        return False, None, f"GPU {device_index}: nonce mismatch in SPDM request"

    nvidia_logging.log_verification_step("Nonce match", "PASS", log=logger)

    # ── Step 8: Extract opaque data fields ──
    opaque = report.opaque_data
    driver_version = opaque.driver_version or ""
    vbios_version_str = opaque.vbios_version or ""

    hwmodel = extract_hwmodel(certs)
    ueid = extract_ueid(certs)
    nvdec0_status = opaque.nvdec0_status

    # ── Step 9: Verify FWID matches between the report and the certificate ──
    if opaque.fwid is not None:
        # extract_fwid returns None on any extraction failure (handled below).
        cert_fwid = extract_fwid(certs[0], arch)
        if cert_fwid is None:
            return (
                False,
                None,
                f"GPU {device_index}: report contains a FWID but it could not be "
                f"extracted from the certificate (required for FWID match)",
            )
        if cert_fwid != opaque.fwid:
            return (
                False,
                None,
                f"GPU {device_index}: FWID mismatch between report and certificate",
            )
        fwid_match = True
        nvidia_logging.log_verification_step("FWID match", "PASS", log=logger)
    else:
        # No FWID present in the report — nothing to compare against.
        fwid_match = True
        logger.debug(f"GPU {device_index}: no FWID in opaque data — nothing to compare")

    # ── Step 10: Fetch and validate driver RIM ──
    chip_info = opaque.chip_info or None
    driver_rim_id = construct_driver_rim_id(arch, driver_version, chip_info)
    try:
        driver_rim, driver_rim_cert_chain_claim, failures = _fetch_and_verify_rim(
            collateral, driver_rim_id, driver_version, "driver", device_index, options
        )
    except RimError as e:
        return False, None, str(e)
    chain_failures += failures
    nvidia_logging.log_verification_step("Driver RIM", "PASS", log=logger)

    # ── Step 11: Fetch and validate VBIOS RIM ──
    project = opaque.project or ""
    project_sku = opaque.project_sku or ""
    chip_sku = opaque.chip_sku or ""
    vbios_rim_id = construct_vbios_rim_id(
        project, project_sku, chip_sku, vbios_version_str
    )
    try:
        vbios_rim, vbios_rim_cert_chain_claim, failures = _fetch_and_verify_rim(
            collateral, vbios_rim_id, vbios_version_str, "vbios", device_index, options
        )
    except RimError as e:
        return False, None, str(e)
    chain_failures += failures
    nvidia_logging.log_verification_step("VBIOS RIM", "PASS", log=logger)

    # ── Step 12: Compare measurements ──
    try:
        meas_result = compare_measurements(
            runtime_blocks=report.spdm_response.measurements,
            driver_golden=driver_rim.measurements,
            vbios_golden=vbios_rim.measurements,
            nvdec0_status=nvdec0_status,
        )
    except MeasurementMismatchError as e:
        return False, None, f"GPU {device_index}: measurement error: {e}"

    if meas_result.all_match:
        nvidia_logging.log_verification_step(
            "Measurement comparison", "PASS", log=logger
        )
    else:
        logger.warning(
            f"GPU {device_index}: measurement mismatch at indices "
            f"{meas_result.mismatched_indices}"
        )

    # ── Step 13: Build claims  ──
    measurements_matched = meas_result.all_match
    secure_boot = True if measurements_matched else None
    debug_status = "disabled" if measurements_matched else None

    raw_claims = {
        "measres": "success" if measurements_matched else "fail",
        "secboot": secure_boot,
        "dbgstat": debug_status,
        "hwmodel": hwmodel,
        "ueid": ueid,
        "oemid": driver_rim.manufacturer_id or "",
        "x-nvidia-device-type": "gpu",
        "x-nvidia-gpu-arch-check": arch_check,
        "x-nvidia-gpu-driver-version": driver_version,
        "x-nvidia-gpu-vbios-version": vbios_version_str,
        "x-nvidia-gpu-attestation-report-parsed": True,
        "x-nvidia-gpu-attestation-report-nonce-match": True,
        "x-nvidia-gpu-attestation-report-signature-verified": True,
        "x-nvidia-gpu-attestation-report-cert-chain": ar_cert_chain_claim,
        "x-nvidia-gpu-attestation-report-cert-chain-fwid-match": fwid_match,
        "x-nvidia-gpu-driver-rim-fetched": True,
        "x-nvidia-gpu-driver-rim-schema-validated": driver_rim.schema_validated,
        "x-nvidia-gpu-driver-rim-signature-verified": True,
        "x-nvidia-gpu-driver-rim-version-match": True,
        "x-nvidia-gpu-driver-rim-measurements-available": bool(driver_rim.measurements),
        "x-nvidia-gpu-driver-rim-cert-chain": driver_rim_cert_chain_claim,
        "x-nvidia-gpu-vbios-rim-fetched": True,
        "x-nvidia-gpu-vbios-rim-schema-validated": vbios_rim.schema_validated,
        "x-nvidia-gpu-vbios-rim-signature-verified": True,
        "x-nvidia-gpu-vbios-rim-version-match": True,
        "x-nvidia-gpu-vbios-rim-measurements-available": bool(vbios_rim.measurements),
        "x-nvidia-gpu-vbios-rim-cert-chain": vbios_rim_cert_chain_claim,
        "x-nvidia-gpu-vbios-index-no-conflict": True,
        "x-nvidia-gpu-claims-version": "3.0",
    }

    if opaque.switch_pdis:
        raw_claims["x-nvidia-gpu-switch-pdis"] = sorted(
            {pdi[::-1].hex().upper() for pdi in opaque.switch_pdis}
        )

    appraisal_ok = measurements_matched and not chain_failures

    raw_overall_claims = {
        "x-nvidia-overall-att-result": appraisal_ok,
        "x-nvidia-ver": "3.0",
        "eat_nonce": nonce,
    }

    claims = GpuClaims(raw_claims=raw_claims, raw_overall_claims=raw_overall_claims)

    if appraisal_ok:
        logger.info(f"GPU {device_index} ({arch}): local verification PASSED")
        nvidia_logging.log_function_exit("local_verify", "verified")
        return True, claims, None

    reasons = []
    if not measurements_matched:
        reasons.append(
            f"measurement mismatch at indices {meas_result.mismatched_indices}"
        )
    reasons += chain_failures
    error = f"GPU {device_index}: " + "; ".join(reasons)

    logger.info(f"GPU {device_index} ({arch}): local verification FAILED ({error})")
    nvidia_logging.log_function_exit("local_verify", "unverified")
    return False, claims, error
