# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Security

- `verify_gpu_evidence` (and so `nvidia-verify -p`) no longer lets a policy
  override a failed verification. Since the local-attestation refactor, a
  policy that was satisfied by the returned claims turned an NRAS overall
  result of `false`, a measurement mismatch or a revoked certificate chain
  into a pass; the policy can now only tighten the backend's verdict. TAS was
  not affected: it verifies without a policy and applies its policy to the
  claims separately.
- NRAS token verification checks the `eat_nonce` of every per-GPU token, not
  only the overall token's; requires the issuer to be exactly
  `https://nras.attestation.nvidia.com` instead of any prefix of it; rejects
  a malformed expected nonce and a response without device tokens up front;
  and reports signed-but-malformed `submods` / `eat_nonce` values as
  `TokenVerificationError` instead of raising `AttributeError`.
- OCSP responses are validated before their status is believed (RFC 6960):
  the signature must come from the certificate's issuer or from a responder
  certificate that issuer delegated to (`OCSPSigning` EKU, in validity,
  signed by the issuer), the response must be about the requested
  certificate, echo the request nonce and lie within its
  `thisUpdate`/`nextUpdate` window. Previously none of this was checked and
  every parsed response was reported as `x-nvidia-cert-ocsp-response-valid:
  true`; a response that fails validation now counts as `unknown` with
  `response-valid: false`. Requires `cryptography` 43 or newer.
- Local verification fails closed on certificate status, as NVIDIA's own
  verifier does. The verdict now requires an authenticated OCSP `good` for
  every certificate in the device chain and both RIM signing chains, and the
  chains to be inside their validity period; previously only `revoked`
  failed, so an unreachable OCSP responder or an expired chain was accepted
  unless a policy happened to pin those claims. `LocalVerifyOptions`
  (`ocsp_required`, `allow_expired_certs`) and the `nvidia-verify`
  `--ocsp-optional` / `--allow-expired-certs` flags restore the soft
  behaviour per deployment; a revoked chain fails regardless, and the claims
  always carry the full chain status.

### Added

- A test suite (`tests/`, 183 tests) covering NRAS token verification, claims
  parsing, policy rules, the `verify_gpu_evidence` / `verify_gpu_attestation`
  entry points, the NRAS client, the CLI and the whole local verification
  pipeline. It runs offline against real NVIDIA H100 NVL evidence with its
  driver and VBIOS RIMs, NRAS response and JWKS (`tests/data/h100_nvl/`), and
  CI runs it on Python 3.10 to 3.14 (`Python Tests` workflow).
- `RELEASING.md` (release checklist) and `scripts/check_versions.sh`, run by
  CI to keep `setup.py`, `__version__` and this changelog in agreement.

### Fixed

- `verify_gpu_evidence` reports an evidence envelope whose JSON is not an
  object as invalid instead of raising `AttributeError`.
- Envelope fields (`arch`, `certificate`, `evidence`, `nonce`) must be
  non-empty strings and the nonce 64 hexadecimal characters; a non-string
  nonce previously raised `AttributeError` when `expected_nonce` was given.

## [1.0.0] - 2026-12-01

First tagged release. Earlier, untagged 0.1.0 builds were only ever installed
from `main`.

### Added
- Remote GPU attestation through the NVIDIA Remote Attestation Service
  (NRAS): evidence submission, ES384 verification of the returned EAT tokens
  against the NRAS JWKS, per-GPU detached-token digest checks and nonce
  freshness.
- Local GPU attestation: verification of the GPU attestation report and its
  certificate chain against NVIDIA RIM collateral (driver and VBIOS
  measurements), with collateral fetching and a collateral object that
  callers can pre-populate from their own cache.
- Claims parsing into overall and per-GPU attestation claims, and a
  JSON-based policy engine for enforcing security requirements on them.
- `nvidia-verify` command-line tool and structured logging with
  `-v`/`--quiet`/`--log-file`.
