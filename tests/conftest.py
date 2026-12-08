# Copyright 2026 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Shared fixtures: the real H100 NVL capture (see tests/data/README.md), a
# synthetic NRAS signer for cases the real tokens cannot express, and a guard
# that fails any test which tries to reach the network.

import base64
import hashlib
import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import jwt
import pytest
import requests
from cryptography.hazmat.primitives.asymmetric import ec

from nvidia_pytools.local.ocsp import OcspChainResult, OcspResult

DATA_DIR = Path(__file__).parent / "data" / "h100_nvl"
DRIVER_RIM_ID = "NV_GPU_DRIVER_GH100_610.57.04"
VBIOS_RIM_ID = "NV_GPU_VBIOS_1010_0210_886_96009F0002"
NRAS_ISSUER = "https://nras.attestation.nvidia.com"


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Every HTTP call in the package goes through requests.Session.request."""

    def refuse(self, method, url, *args, **kwargs):
        raise AssertionError(f"test tried to reach the network: {method} {url}")

    monkeypatch.setattr(requests.Session, "request", refuse)


@dataclass
class H100Fixture:
    envelope_b64: str
    envelope: Dict[str, str]
    nonce: str
    rims: Dict[str, bytes]
    nras_response: list
    jwks: Dict[str, Any]

    @property
    def evidence_b64(self) -> str:
        return self.envelope["evidence"]

    @property
    def certificate_b64(self) -> str:
        return self.envelope["certificate"]

    @property
    def chain_pem(self) -> str:
        return base64.b64decode(self.certificate_b64).decode()

    def envelope_with(self, **changes: Any) -> str:
        """The envelope re-encoded with some fields replaced (or removed if None)."""
        env = dict(self.envelope)
        for key, value in changes.items():
            if value is None:
                env.pop(key, None)
            else:
                env[key] = value
        return base64.b64encode(json.dumps(env).encode()).decode()


@pytest.fixture(scope="session")
def h100() -> H100Fixture:
    envelope_b64 = (DATA_DIR / "envelope.b64").read_text().strip()
    return H100Fixture(
        envelope_b64=envelope_b64,
        envelope=json.loads(base64.b64decode(envelope_b64)),
        nonce=(DATA_DIR / "nonce.txt").read_text().strip(),
        rims={
            rim_id: (DATA_DIR / "rims" / f"{rim_id}.xml").read_bytes()
            for rim_id in (DRIVER_RIM_ID, VBIOS_RIM_ID)
        },
        nras_response=json.loads((DATA_DIR / "nras" / "response.json").read_text()),
        jwks=json.loads((DATA_DIR / "nras" / "jwks.json").read_text()),
    )


def ocsp_chain(status: str = "good") -> OcspChainResult:
    """A chain result as check_cert_chain_ocsp would build it.

    ``"invalid"`` is a response that failed validation and ``"unreachable"`` a
    transport failure: both are recorded as unknown with response_valid=False.
    ``"none"`` is a chain with nothing to check (no results at all).
    """
    if status == "none":
        return OcspChainResult(all_good=False, results=[], worst_status="good")
    if status in ("invalid", "unreachable"):
        result = OcspResult(status="unknown", nonce_matches=False, response_valid=False)
        return OcspChainResult(all_good=False, results=[result], worst_status="unknown")
    return OcspChainResult(
        all_good=status == "good",
        results=[
            OcspResult(
                status=status,
                nonce_matches=True,
                response_valid=True,
                revocation_reason="keyCompromise" if status == "revoked" else None,
            )
        ],
        worst_status=status,
    )


@pytest.fixture
def stub_ocsp(monkeypatch):
    """Replace the live OCSP check; returns a setter for the status it reports.

    ``set_status(x)`` applies to every chain; ``set_status(device=..., rims=...)``
    distinguishes the device chain (skip_leaf=True) from the RIM signing chains.
    """
    state = {"device": "good", "rims": "good", "calls": []}

    def fake(certs, ocsp_url, skip_leaf=True, timeout=None):
        state["calls"].append((len(certs), skip_leaf))
        return ocsp_chain(state["device"] if skip_leaf else state["rims"])

    monkeypatch.setattr("nvidia_pytools.local.verifier.check_cert_chain_ocsp", fake)

    def set_status(status=None, *, device=None, rims=None):
        if status is not None:
            state["device"] = state["rims"] = status
        if device is not None:
            state["device"] = device
        if rims is not None:
            state["rims"] = rims

    set_status.calls = state["calls"]  # type: ignore[attr-defined]
    return set_status


# --------------------------------------------------------------------------- #
# Synthetic NRAS signer
# --------------------------------------------------------------------------- #
class NrasSigner:
    """Signs EAT tokens the way NRAS does (ES384, kid in the header)."""

    def __init__(self, kid: str = "nv-eat-kid-test"):
        self.kid = kid
        self.key = ec.generate_private_key(ec.SECP384R1())
        public_jwk = json.loads(
            jwt.algorithms.ECAlgorithm.to_jwk(self.key.public_key())
        )
        public_jwk.update({"kid": kid, "alg": "ES384", "use": "sig"})
        self.jwks = {"keys": [public_jwk]}

    def sign(self, payload: Dict[str, Any], kid: Optional[str] = "default") -> str:
        headers = {}
        if kid is not None:
            headers["kid"] = self.kid if kid == "default" else kid
        return jwt.encode(payload, self.key, algorithm="ES384", headers=headers)

    def response(
        self,
        nonce: str,
        gpu_claims: Optional[List[Dict[str, Any]]] = None,
        overall_result: bool = True,
        overall_extra: Optional[Dict[str, Any]] = None,
    ) -> list:
        """A complete NRAS v4 response: [["JWT", overall], {"GPU-i": token}]."""
        now = int(time.time())
        base = {"iss": NRAS_ISSUER, "iat": now, "nbf": now, "exp": now + 3600}
        gpu_tokens = {}
        for i, claims in enumerate(gpu_claims or [{}]):
            gpu_tokens[f"GPU-{i}"] = self.sign(
                {**base, "jti": str(uuid.uuid4()), "eat_nonce": nonce, **claims}
            )
        overall = {
            **base,
            "sub": "NVIDIA-PLATFORM-ATTESTATION",
            "jti": str(uuid.uuid4()),
            "x-nvidia-ver": "3.0",
            "x-nvidia-overall-att-result": overall_result,
            "eat_nonce": nonce,
            "submods": {
                key: ["DIGEST", ["SHA-256", hashlib.sha256(tok.encode()).hexdigest()]]
                for key, tok in gpu_tokens.items()
            },
            **(overall_extra or {}),
        }
        return [["JWT", self.sign(overall)], gpu_tokens]


@pytest.fixture(scope="session")
def signer() -> NrasSigner:
    return NrasSigner()


def good_gpu_claims(**overrides: Any) -> Dict[str, Any]:
    """Detached claims of a healthy GPU, in NRAS's v3.0 vocabulary."""
    claims = {
        "hwmodel": "GH100",
        "ueid": "1",
        "oemid": "5703",
        "measres": "success",
        "secboot": True,
        "dbgstat": "disabled",
        "x-nvidia-gpu-driver-version": "610.57.04",
        "x-nvidia-gpu-vbios-version": "96.00.9F.00.02",
        "x-nvidia-gpu-attestation-report-nonce-match": True,
        "x-nvidia-gpu-attestation-report-signature-verified": True,
        "x-nvidia-gpu-attestation-report-cert-chain": {
            "x-nvidia-cert-status": "valid",
            "x-nvidia-cert-ocsp-status": "good",
        },
    }
    claims.update(overrides)
    return claims


def decode_payload(token: str) -> Dict[str, Any]:
    part = token.split(".")[1]
    return json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
