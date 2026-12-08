# Copyright 2025 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# nvidia_pytools - Python tools for NVIDIA GPU attestation.

"""
nvidia_pytools - Python tools for NVIDIA GPU attestation

This package provides tools for verifying NVIDIA GPU attestation evidence,
including remote verification via NRAS, claims parsing, and policy validation.
"""

# Claims extraction and parsing
from .claims import (
    GpuClaims,
    decode_jwt_payload,
    extract_detached_claims,
    extract_overall_claims,
    parse_nras_response,
)

# Collateral containers (for cache-aware callers)
from .collateral import GpuCollateral, GpuCollateralRefs

# Fetching (NRAS remote attestation)
from .fetch import NRAS_GPU_ATTEST_URL, NRAS_JWKS_URL, attest_gpu, fetch_nras_jwks

# Logging utilities
from .nvidia_logging import (
    get_logger,
    log_function_entry,
    log_function_exit,
    log_network_request,
    log_policy_validation,
    log_section_header,
    log_verification_step,
    setup_cli_logging,
    setup_library_logging,
    setup_logging,
)

# Local verification options
from .options import LocalVerifyOptions

# Policy validation
from .policy import AttestationPolicy, PolicyValidationError, validate_gpu_with_policy

# Token verification
from .token_verification import TokenVerificationError, verify_nras_response

# High-level verification functions
from .verify import (
    MODE_LOCAL,
    MODE_REMOTE,
    get_collateral_refs,
    verify_gpu_attestation,
    verify_gpu_evidence,
)

__version__ = "1.0.0"
__author__ = "Isaac Matthews"

__all__ = [
    # Claims
    "GpuClaims",
    "decode_jwt_payload",
    "extract_detached_claims",
    "extract_overall_claims",
    "parse_nras_response",
    # Fetch / NRAS
    "NRAS_GPU_ATTEST_URL",
    "NRAS_JWKS_URL",
    "attest_gpu",
    "fetch_nras_jwks",
    # Logging
    "get_logger",
    "log_function_entry",
    "log_function_exit",
    "log_network_request",
    "log_policy_validation",
    "log_section_header",
    "log_verification_step",
    "setup_cli_logging",
    "setup_library_logging",
    "setup_logging",
    # Policy
    "AttestationPolicy",
    "PolicyValidationError",
    "validate_gpu_with_policy",
    # Verification
    "MODE_LOCAL",
    "MODE_REMOTE",
    "verify_gpu_attestation",
    "verify_gpu_evidence",
    # Collateral / caching
    "GpuCollateral",
    "GpuCollateralRefs",
    "LocalVerifyOptions",
    "get_collateral_refs",
    # Token verification
    "TokenVerificationError",
    "verify_nras_response",
]
