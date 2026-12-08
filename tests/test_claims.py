# Copyright 2026 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Tests for nvidia_pytools.claims: JWT payload decoding, NRAS response
# parsing and the GpuClaims accessors, against synthetic tokens and the real
# NRAS response in tests/data/h100_nvl.

import base64
import json

import pytest
from conftest import good_gpu_claims

from nvidia_pytools import (
    GpuClaims,
    decode_jwt_payload,
    extract_detached_claims,
    extract_overall_claims,
    parse_nras_response,
)

NONCE = "ab" * 32


def unsigned_token(payload: dict) -> str:
    b64 = lambda b: base64.urlsafe_b64encode(b).rstrip(b"=").decode()  # noqa: E731
    return f"{b64(b'{}')}.{b64(json.dumps(payload).encode())}.sig"


class TestDecodeJwtPayload:
    @pytest.mark.parametrize(
        "payload", [{}, {"a": 1}, {"ab": 12}, {"abc": 123}, {"n": "x" * 50}]
    )
    def test_all_base64url_padding_cases(self, payload):
        assert decode_jwt_payload(unsigned_token(payload)) == payload

    def test_does_not_verify_signature(self):
        assert decode_jwt_payload(unsigned_token({"k": "v"})[:-3] + "zzz") == {"k": "v"}

    def test_two_part_token_accepted(self):
        token = unsigned_token({"k": "v"}).rsplit(".", 1)[0]
        assert decode_jwt_payload(token) == {"k": "v"}

    def test_single_segment_rejected(self):
        with pytest.raises(ValueError, match="Invalid JWT format"):
            decode_jwt_payload("onlyonepart")

    def test_real_overall_payload(self, h100):
        payload = decode_jwt_payload(h100.nras_response[0][1])
        assert payload["eat_nonce"] == h100.nonce
        assert payload["x-nvidia-ver"] == "3.0"


class TestParseNrasResponse:
    def test_real_response(self, h100):
        parsed = parse_nras_response(h100.nras_response)
        assert parsed["overall_token"] == h100.nras_response[0][1]
        assert parsed["overall_claims"]["x-nvidia-overall-att-result"] is True
        assert list(parsed["gpu_tokens"]) == ["GPU-0"]
        assert extract_overall_claims(h100.nras_response) == parsed["overall_claims"]

    def test_gpu_tokens_default_to_empty_when_not_a_dict(self):
        response = [["JWT", unsigned_token({"eat_nonce": NONCE})], "unexpected"]
        assert parse_nras_response(response)["gpu_tokens"] == {}

    @pytest.mark.parametrize("response", [None, {}, "x", [], [["JWT", "a.b"]]])
    def test_bad_container(self, response):
        with pytest.raises(ValueError, match="Invalid NRAS response format"):
            parse_nras_response(response)

    @pytest.mark.parametrize("first", ["JWT", ["JWT"], {"JWT": "a.b"}])
    def test_bad_first_element(self, first):
        with pytest.raises(ValueError, match="first element should be"):
            parse_nras_response([first, {}])


class TestExtractDetachedClaims:
    def test_real_gpu_claims(self, h100):
        claims = extract_detached_claims(h100.nras_response, 0)
        assert isinstance(claims, GpuClaims)
        assert claims.hwmodel == "GH100"
        assert claims.driver_version == "610.57.04"
        assert claims.vbios_version == "96.00.9F.00.02"
        assert claims.secboot is True
        assert claims.dbgstat == "disabled"
        assert claims.measres == "success"
        assert claims.attestation_report_nonce_match is True
        assert claims.attestation_report_signature_verified is True
        assert claims.overall_att_result is True
        assert claims["eat_nonce"] == h100.nonce
        assert claims.raw_claims["x-nvidia-gpu-driver-rim-schema-validated"] is True

    def test_missing_device_index(self, h100):
        with pytest.raises(ValueError, match="No detached claims found for GPU-1"):
            extract_detached_claims(h100.nras_response, 1)

    def test_synthetic_two_gpus(self, signer):
        response = signer.response(
            NONCE,
            [
                good_gpu_claims(ueid="first"),
                good_gpu_claims(ueid="second", measres="fail"),
            ],
        )
        assert extract_detached_claims(response, 0)["ueid"] == "first"
        second = extract_detached_claims(response, 1)
        assert second["ueid"] == "second"
        assert second.measres == "fail"
        assert second.overall_att_result is True  # the overall token is shared


class TestGpuClaimsLookup:
    def test_detached_claims_shadow_overall_claims(self):
        claims = GpuClaims(
            raw_claims={"eat_nonce": "detached", "hwmodel": "GH100"},
            raw_overall_claims={"eat_nonce": "overall", "x-nvidia-ver": "3.0"},
        )
        assert claims["eat_nonce"] == "detached"
        assert claims["x-nvidia-ver"] == "3.0"
        assert claims.get("x-nvidia-ver") == "3.0"
        assert claims.get("absent") is None
        assert claims.get("absent", "dflt") == "dflt"
        with pytest.raises(KeyError):
            claims["absent"]

    def test_properties_default_to_none(self):
        empty = GpuClaims()
        assert empty.hwmodel is None
        assert empty.secboot is None
        assert empty.overall_att_result is None
