# nvidia_pytools

A Python library and CLI tool for NVIDIA GPU attestation verification. Attestation can be performed remotely, using the NVIDIA Remote Attestation Service (NRAS), or locally (to be implemented). This project provides functionality for submitting GPU attestation evidence, verifying NRAS response tokens, parsing attestation claims, and enforcing security policies.

## Overview

NVIDIA Confidential Computing enables hardware-level isolation and attestation for supported GPUs (Hopper, Blackwell). GPU attestation evidence is submitted to NRAS, which returns signed EAT (Entity Attestation Token) JWTs containing claims about the GPU's security posture.

### Key Features

- **NRAS Remote Attestation**: Submit GPU attestation evidence to NVIDIA's Remote Attestation Service
- **Cryptographic Token Verification**: ES384 JWT signature verification using NRAS JWKS public keys
- **Submodule Digest Verification**: SHA-256 integrity verification of per-GPU detached tokens
- **EAT Nonce Verification**: Freshness guarantee via nonce matching
- **Claims Parsing**: Structured extraction of overall and per-GPU attestation claims
- **Policy Validation Framework**: JSON-based policy engine for security requirement enforcement
- **Comprehensive Logging**: Detailed verification steps with configurable logging levels
- **CLI Tool**: Ready-to-use command-line utility for evidence verification

## Architecture

The library is organized as follows:

### Core Components

- **`verify.py`**: High-level attestation verification pipeline
  - Evidence decoding and validation
  - NRAS remote attestation submission
  - Token verification orchestration
  - Policy validation

- **`token_verification.py`**: Cryptographic verification of NRAS EAT tokens
  - JWT signature verification (ES384 via JWKS)
  - Submodule digest verification (SHA-256)
  - EAT nonce verification
  - NRAS error-details detection

### Supporting Modules

- **`claims.py`**: NRAS response parsing and claims extraction
- **`fetch.py`**: NRAS API client with retry logic
- **`policy.py`**: Policy validation framework for attestation claims
- **`nvidia_logging.py`**: Centralized logging configuration for CLI and library usage

## Installation

### Requirements

- Python 3.7+
- Dependencies (automatically installed):
  - `requests >= 2.25.0`
  - `cryptography >= 39.0.0`
  - `PyJWT[crypto] >= 2.4.0`

### Install from Source

```bash
git clone https://github.com/TEE-Attestation/nvidia_pytools.git
cd nvidia_pytools
pip install .
```

### Development Installation

```bash
pip install -e . -r requirements-dev.txt
python -m pytest tests/
```

The tests run offline against real H100 evidence and the matching RIMs and
NRAS response checked in under `tests/data/` (see its README).

### Uninstallation

```bash
pip uninstall nvidia_pytools
```

## Usage

### Command Line Tool

#### Verify GPU Attestation Evidence

Verify a base64-encoded GPU evidence envelope against NRAS:

```bash
# Basic verification
nvidia-verify evidence.txt

# With policy validation
nvidia-verify evidence.txt -p policy.json

# With nonce verification (TAS scenario)
nvidia-verify evidence.txt -p policy.json -n <expected-hex-nonce>

# Verbose output
nvidia-verify evidence.txt -p policy.json -v

# Quiet mode (errors only)
nvidia-verify evidence.txt -q
```

**Options:**
- `evidence_file`: Path to file containing base64-encoded GPU evidence envelope
- `-m, --mode`: `remote` (NRAS, default) or `local` (verify the report, certificate chains and RIM measurements here)
- `-p, --policy`: Path to policy JSON file for claims validation (optional)
- `-n, --nonce`: Expected nonce (hex string) to verify against the evidence (optional)
- `--ocsp-optional`: Local mode only. Do not fail when a certificate's OCSP status cannot be established as `good` (`unknown`, an invalid response, or an unreachable responder); `revoked` still fails. The status is recorded in the claims either way.
- `--allow-expired-certs`: Local mode only. Do not fail on a device or RIM signing certificate chain outside its validity period; it is recorded as `expired` in the claims.
- `-v, --verbose`: Enable verbose output (debug level)
- `-q, --quiet`: Quiet output (warnings and errors only)

On success, the CLI outputs the verified `eat_nonce` so it can be checked externally if `--nonce` was not provided.

A policy can only tighten the verdict: evidence the verifier rejects stays rejected whatever the policy says.

### Python API

#### Basic GPU Attestation Verification

```python
from nvidia_pytools import verify_gpu_evidence, AttestationPolicy

# Load evidence (base64-encoded envelope from GPU agent)
with open('evidence.txt', 'r') as f:
    evidence_b64 = f.read().strip()

# Verify without policy
ok, claims, error = verify_gpu_evidence(evidence_b64, device_index=0)

if ok:
    print(f"Hardware model: {claims.hwmodel}")
    print(f"Driver version: {claims.driver_version}")
    print(f"Secure boot: {claims.secboot}")
    print(f"Nonce: {claims.raw_overall_claims.get('eat_nonce')}")
else:
    print(f"Verification failed: {error}")
```

#### Verification with Policy and Nonce

```python
from nvidia_pytools import verify_gpu_evidence, AttestationPolicy

# Load policy
policy = AttestationPolicy(policy_file='policy.json')

# Verify with nonce freshness check
ok, claims, error = verify_gpu_evidence(
    evidence_b64,
    device_index=0,
    policy=policy,
    expected_nonce=nonce_issued_to_agent,
)
```

#### Multi-GPU Verification

```python
from nvidia_pytools import verify_gpu_attestation, AttestationPolicy

# List of GPU evidence entries
gpu_evidence_list = [
    {"evidence": "<base64>", "device-index": 0, "type": "gpu"},
    {"evidence": "<base64>", "device-index": 1, "type": "gpu"},
]

policy = AttestationPolicy(policy_file='policy.json')
all_ok, claims_list, first_error = verify_gpu_attestation(
    gpu_evidence_list,
    policy=policy,
    expected_nonce=nonce_issued_to_agent,
)
```

#### Direct NRAS Token Verification

```python
from nvidia_pytools import verify_nras_response, fetch_nras_jwks

# If you already have an NRAS response and want to verify it independently
jwks = fetch_nras_jwks()
overall_payload = verify_nras_response(nras_response, nonce="<hex-nonce>", jwks=jwks)
```

#### Local Verification Options

In local mode the verdict requires, for the device chain and both RIM signing
chains, an authenticated OCSP `good` for every certificate and a chain inside
its validity period; a revoked chain always fails. `LocalVerifyOptions` relaxes
the first two for deployments that accept the risk, moving the information into
the `x-nvidia-*-cert-chain` claims where a policy can still require it:

```python
from nvidia_pytools import LocalVerifyOptions, MODE_LOCAL, verify_gpu_evidence

ok, claims, error = verify_gpu_evidence(
    evidence_b64,
    mode=MODE_LOCAL,
    expected_nonce=nonce_issued_to_agent,
    options=LocalVerifyOptions(ocsp_required=False, allow_expired_certs=True),
)
```

## Verification Process

The library implements the same verification steps as the official NVIDIA attestation SDK:

1. **Evidence Decoding**: Decode base64 envelope, extract architecture, certificate, evidence, and nonce
2. **Architecture Validation**: Verify GPU architecture is supported (HOPPER, BLACKWELL)
3. **NRAS Submission**: POST evidence to NRAS `/v4/attest/gpu` endpoint
4. **JWKS Fetch**: Retrieve NRAS public keys from `/.well-known/jwks.json`
5. **Overall JWT Signature**: Verify ES384 signature and issuer on overall EAT token
6. **Per-GPU JWT Signatures**: Verify ES384 signature, issuer and `eat_nonce` on each detached device token
7. **Submod Digest Verification**: SHA-256 of raw device JWT must match `submods` in overall token
8. **Submod Count Check**: Number of submods must match number of device tokens
9. **EAT Nonce Verification**: `eat_nonce` in overall token must match submitted nonce
10. **NRAS Error Check**: Detect `x-nvidia-error-details` in device claims
11. **Overall Result Check**: `x-nvidia-overall-att-result` must be `true`
12. **Policy Validation**: Claims validated against configurable JSON policy rules; a policy can only tighten the verdict

In local mode steps 3 to 11 are replaced by verifying the SPDM report signature against the GPU's certificate chain (anchored to NVIDIA's device root), the chain's validity and OCSP status, the FWID, the driver and VBIOS RIMs (XML signature, signing chain, validity and OCSP status) and the measurements against the RIM golden values. OCSP responses are themselves authenticated (signer authority, CertID, nonce, validity window) before their status is used.

## Policy Validation

### Policy File Format

Policies follow the official NVIDIA attestation policy structure:

```json
{
  "version": "4.0",
  "authorization-rules": {
    "type": "JWT",
    "overall-claims": {
      "x-nvidia-overall-att-result": true,
      "x-nvidia-ver": "3.0"
    },
    "detached-claims": {
      "measres": "success",
      "dbgstat": "disabled",
      "secboot": true,
      "x-nvidia-gpu-attestation-report-signature-verified": true,
      "x-nvidia-gpu-attestation-report-cert-chain": {
        "x-nvidia-cert-status": "valid",
        "x-nvidia-cert-ocsp-status": "good"
      },
      "x-nvidia-gpu-driver-rim-signature-verified": true,
      "x-nvidia-gpu-vbios-rim-signature-verified": true
    }
  }
}
```

### Policy Rules

- **Overall claims**: Validated against the NRAS overall EAT token payload
- **Detached claims**: Validated against per-GPU device token payloads
- **Nested dict claims**: Sub-fields validated individually (e.g., cert-chain status)
- **Exact match**: All claim values must match the policy exactly

## Supported GPU Architectures

- HOPPER (H100, H200)
- BLACKWELL (B100, B200)

## Logging and Debugging

```python
import nvidia_pytools.nvidia_logging as logging

# Setup CLI-style logging with colors
logger = logging.setup_cli_logging(verbose=True)

# Setup library-style logging
logger = logging.setup_logging(
    level='DEBUG',
    cli_mode=False,
    log_file='verification.log'
)
```

## Contributing

Contributions are welcome! Please follow the contribution guidelines in the [TAS repository](https://github.com/TEE-Attestation/tas/blob/main/CONTRIBUTING.md). Add a line for user-visible changes under `[Unreleased]` in [CHANGELOG.md](CHANGELOG.md); versions are bumped only in release PRs, as described in [RELEASING.md](RELEASING.md).

## License

MIT License - Copyright 2025 Hewlett Packard Enterprise Development LP.

See [LICENSE](LICENSE) file for details.
