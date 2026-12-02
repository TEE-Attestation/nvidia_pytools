# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- `RELEASING.md` (release checklist) and `scripts/check_versions.sh`, run by
  the new `Versions` workflow to keep `setup.py`, `__version__` and this
  changelog in agreement.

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
