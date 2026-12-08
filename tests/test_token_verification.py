# Copyright 2026 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Tests for nvidia_pytools.token_verification: ES384 signature checks against
# a JWKS, submod digests, the EAT nonce and the complete NRAS response check.
# Rejection cases use tokens from a local signer; the acceptance path is also
# run against the real NRAS response in tests/data/h100_nvl.

import hashlib
import time

import pytest
from conftest import NRAS_ISSUER, NrasSigner, decode_payload, good_gpu_claims

from nvidia_pytools import TokenVerificationError, verify_nras_response
from nvidia_pytools.token_verification import (
    verify_eat_nonce,
    verify_submod_digests,
    verify_token_signature,
)

NONCE = "ab" * 32


def tamper_signature(token: str) -> str:
    head, sig = token.rsplit(".", 1)
    last = "A" if sig[-1] != "A" else "B"
    return f"{head}.{sig[:-1]}{last}"


# --------------------------------------------------------------------------- #
# verify_token_signature
# --------------------------------------------------------------------------- #
class TestTokenSignature:
    def test_valid_token_returns_payload(self, signer):
        token = signer.sign(
            {"iss": NRAS_ISSUER, "eat_nonce": NONCE, "hwmodel": "GH100"}
        )
        payload = verify_token_signature(token, signer.jwks)
        assert payload["hwmodel"] == "GH100"
        assert payload["eat_nonce"] == NONCE

    @pytest.mark.parametrize("skew", [30, -7200])
    def test_time_claims_are_not_enforced(self, signer, skew):
        # Freshness comes from the nonce. NRAS's clock may run slightly ahead
        # of ours (iat/nbf in our future) and recorded responses outlive exp.
        now = int(time.time()) + skew
        token = signer.sign(
            {"iss": NRAS_ISSUER, "iat": now, "nbf": now, "exp": now + 3600, "a": 1}
        )
        assert verify_token_signature(token, signer.jwks)["a"] == 1

    def test_issuer_is_required_and_exact(self, signer):
        for iss in (
            None,
            "",
            "https://evil.example.com",
            NRAS_ISSUER + ".evil.example",
            NRAS_ISSUER + "/",
        ):
            payload = {"a": 1} if iss is None else {"a": 1, "iss": iss}
            with pytest.raises(TokenVerificationError, match="Unexpected token issuer"):
                verify_token_signature(signer.sign(payload), signer.jwks)
        token = signer.sign({"a": 1, "iss": NRAS_ISSUER})
        assert verify_token_signature(token, signer.jwks) == {
            "a": 1,
            "iss": NRAS_ISSUER,
        }

    def test_missing_kid(self, signer):
        token = signer.sign({"a": 1}, kid=None)
        with pytest.raises(TokenVerificationError, match="missing 'kid'"):
            verify_token_signature(token, signer.jwks)

    def test_unknown_kid(self, signer):
        token = signer.sign({"a": 1}, kid="nv-eat-kid-rotated-away")
        with pytest.raises(TokenVerificationError, match="No key with kid"):
            verify_token_signature(token, signer.jwks)

    def test_empty_jwks(self, signer):
        with pytest.raises(TokenVerificationError, match="No key with kid"):
            verify_token_signature(signer.sign({"a": 1}), {"keys": []})

    def test_tampered_signature(self, signer):
        token = tamper_signature(signer.sign({"a": 1}))
        with pytest.raises(
            TokenVerificationError, match="signature verification failed"
        ):
            verify_token_signature(token, signer.jwks)

    def test_tampered_payload(self, signer):
        header, payload, sig = signer.sign({"measres": "fail"}).split(".")
        forged = NrasSigner().sign({"measres": "success"}).split(".")[1]
        with pytest.raises(
            TokenVerificationError, match="signature verification failed"
        ):
            verify_token_signature(f"{header}.{forged}.{sig}", signer.jwks)

    def test_signed_by_another_key_with_same_kid(self, signer):
        impostor = NrasSigner(kid=signer.kid)
        with pytest.raises(
            TokenVerificationError, match="signature verification failed"
        ):
            verify_token_signature(impostor.sign({"a": 1}), signer.jwks)

    def test_algorithm_other_than_es384_rejected(self, signer):
        import jwt

        token = jwt.encode(
            {"a": 1},
            "shared-secret-of-at-least-32-bytes!",
            algorithm="HS256",
            headers={"kid": signer.kid},
        )
        with pytest.raises(TokenVerificationError):
            verify_token_signature(token, signer.jwks)

    def test_garbage_token(self, signer):
        with pytest.raises(TokenVerificationError, match="decode error"):
            verify_token_signature("not.a.jwt", signer.jwks)

    def test_real_nras_tokens(self, h100):
        overall = verify_token_signature(h100.nras_response[0][1], h100.jwks)
        assert overall["iss"] == NRAS_ISSUER
        assert overall["x-nvidia-overall-att-result"] is True
        assert overall["eat_nonce"] == h100.nonce
        gpu = verify_token_signature(h100.nras_response[1]["GPU-0"], h100.jwks)
        assert gpu["measres"] == "success"
        assert gpu["x-nvidia-gpu-driver-version"] == "610.57.04"

    def test_real_token_tampered(self, h100):
        with pytest.raises(
            TokenVerificationError, match="signature verification failed"
        ):
            verify_token_signature(
                tamper_signature(h100.nras_response[0][1]), h100.jwks
            )


# --------------------------------------------------------------------------- #
# verify_submod_digests
# --------------------------------------------------------------------------- #
def submods_for(tokens):
    return {
        key: ["DIGEST", ["SHA-256", hashlib.sha256(tok.encode()).hexdigest()]]
        for key, tok in tokens.items()
    }


class TestSubmodDigests:
    def test_matching_digests(self):
        tokens = {"GPU-0": "a.b.c", "GPU-1": "d.e.f"}
        verify_submod_digests({"submods": submods_for(tokens)}, tokens)

    @pytest.mark.parametrize("alg", ["SHA-256", "SHA256"])
    def test_both_algorithm_spellings_and_uppercase_hex(self, alg):
        tokens = {"GPU-0": "x.y.z"}
        digest = hashlib.sha256(b"x.y.z").hexdigest().upper()
        verify_submod_digests({"submods": {"GPU-0": ["DIGEST", [alg, digest]]}}, tokens)

    def test_missing_submods(self):
        with pytest.raises(TokenVerificationError, match="missing 'submods'"):
            verify_submod_digests({}, {"GPU-0": "a.b.c"})

    def test_count_mismatch(self):
        tokens = {"GPU-0": "a.b.c", "GPU-1": "d.e.f"}
        payload = {"submods": submods_for({"GPU-0": "a.b.c"})}
        with pytest.raises(TokenVerificationError, match="Submod count mismatch"):
            verify_submod_digests(payload, tokens)

    def test_missing_entry_for_device(self):
        payload = {"submods": submods_for({"GPU-0": "a.b.c"})}
        with pytest.raises(TokenVerificationError, match="No submod entry for 'GPU-1'"):
            verify_submod_digests(payload, {"GPU-1": "a.b.c"})

    @pytest.mark.parametrize(
        "entry",
        [
            "DIGEST",
            ["DIGEST"],
            ["HASH", ["SHA-256", "00"]],
            ["DIGEST", "SHA-256"],
            ["DIGEST", ["SHA-512", "00"]],
            ["DIGEST", ["SHA-256"]],
        ],
    )
    def test_malformed_entry(self, entry):
        with pytest.raises(TokenVerificationError, match="Invalid submod format"):
            verify_submod_digests({"submods": {"GPU-0": entry}}, {"GPU-0": "a.b.c"})

    def test_digest_mismatch(self):
        payload = {"submods": submods_for({"GPU-0": "a.b.c"})}
        with pytest.raises(TokenVerificationError, match="digest mismatch for 'GPU-0'"):
            verify_submod_digests(payload, {"GPU-0": "a.b.X"})

    def test_real_response_digest_binds_the_gpu_token(self, h100):
        overall = decode_payload(h100.nras_response[0][1])
        gpu_tokens = h100.nras_response[1]
        verify_submod_digests(overall, gpu_tokens)
        with pytest.raises(TokenVerificationError, match="digest mismatch"):
            verify_submod_digests(overall, {"GPU-0": gpu_tokens["GPU-0"] + "x"})


# --------------------------------------------------------------------------- #
# verify_eat_nonce
# --------------------------------------------------------------------------- #
class TestEatNonce:
    def test_match_is_case_insensitive(self):
        verify_eat_nonce({"eat_nonce": NONCE}, NONCE)
        verify_eat_nonce({"eat_nonce": NONCE.upper()}, NONCE)

    def test_missing(self):
        with pytest.raises(TokenVerificationError, match="missing 'eat_nonce'"):
            verify_eat_nonce({}, NONCE)

    def test_mismatch(self):
        with pytest.raises(TokenVerificationError, match="EAT nonce mismatch"):
            verify_eat_nonce({"eat_nonce": "cd" * 32}, NONCE)

    @pytest.mark.parametrize("value", [1, [NONCE], {"n": NONCE}])
    def test_non_string_nonce(self, value):
        with pytest.raises(TokenVerificationError, match="not a string"):
            verify_eat_nonce({"eat_nonce": value}, NONCE)

    def test_token_name_in_message(self):
        with pytest.raises(
            TokenVerificationError, match="^GPU-3 token EAT nonce mismatch"
        ):
            verify_eat_nonce({"eat_nonce": "cd" * 32}, NONCE, "GPU-3 token")


# --------------------------------------------------------------------------- #
# verify_nras_response
# --------------------------------------------------------------------------- #
class TestNrasResponse:
    def test_real_response_passes(self, h100):
        overall = verify_nras_response(h100.nras_response, h100.nonce, h100.jwks)
        assert overall["x-nvidia-overall-att-result"] is True
        assert set(overall["submods"]) == {"GPU-0"}

    def test_real_response_wrong_nonce(self, h100):
        with pytest.raises(TokenVerificationError, match="EAT nonce mismatch"):
            verify_nras_response(h100.nras_response, "00" * 32, h100.jwks)

    @pytest.mark.parametrize("nonce", ["", "abc", "zz" * 32, "ab" * 31, None, 12])
    def test_malformed_expected_nonce_is_rejected_before_any_crypto(self, h100, nonce):
        with pytest.raises(TokenVerificationError, match="64-character hexadecimal"):
            verify_nras_response(h100.nras_response, nonce, h100.jwks)

    def test_gpu_token_with_another_nonce_is_rejected(self, signer):
        # Even when the overall token carries the right nonce and the submod
        # digest binds the GPU token, the GPU token's own nonce must match.
        response = signer.response(NONCE, [good_gpu_claims(eat_nonce="cd" * 32)])
        with pytest.raises(
            TokenVerificationError, match="GPU-0 token EAT nonce mismatch"
        ):
            verify_nras_response(response, NONCE, signer.jwks)

    def test_gpu_token_without_nonce_is_rejected(self, signer):
        overall, tokens = signer.response(NONCE, [good_gpu_claims()])
        payload = {
            k: v for k, v in decode_payload(tokens["GPU-0"]).items() if k != "eat_nonce"
        }
        stripped = signer.sign(payload)
        overall_payload = decode_payload(overall[1])
        overall_payload["submods"]["GPU-0"][1][1] = hashlib.sha256(
            stripped.encode()
        ).hexdigest()
        response = [["JWT", signer.sign(overall_payload)], {"GPU-0": stripped}]
        with pytest.raises(
            TokenVerificationError, match="GPU-0 token missing 'eat_nonce'"
        ):
            verify_nras_response(response, NONCE, signer.jwks)

    def test_response_without_device_tokens_is_rejected(self, signer):
        overall = signer.response(NONCE)[0]
        for devices in ({}, [], None, "GPU-0"):
            with pytest.raises(TokenVerificationError, match="no device tokens"):
                verify_nras_response([overall, devices], NONCE, signer.jwks)

    @pytest.mark.parametrize(
        "submods",
        [
            ["DIGEST", ["SHA-256", "00"]],  # a list, not an object
            {"GPU-0": ["DIGEST", ["SHA-256", 42]]},  # digest is not a string
            "GPU-0",
        ],
    )
    def test_signed_but_malformed_submods_raise_the_right_error(self, signer, submods):
        response = signer.response(
            NONCE, [good_gpu_claims()], overall_extra={"submods": submods}
        )
        with pytest.raises(TokenVerificationError, match="submods|submod format"):
            verify_nras_response(response, NONCE, signer.jwks)

    def test_non_string_device_token(self, signer):
        overall = signer.response(NONCE)[0]
        with pytest.raises(TokenVerificationError, match="not a string"):
            verify_nras_response([overall, {"GPU-0": 123}], NONCE, signer.jwks)

    def test_real_response_with_tampered_gpu_token(self, h100):
        overall_entry, gpu_tokens = h100.nras_response
        tampered = [overall_entry, {"GPU-0": tamper_signature(gpu_tokens["GPU-0"])}]
        with pytest.raises(
            TokenVerificationError, match="signature verification failed"
        ):
            verify_nras_response(tampered, h100.nonce, h100.jwks)

    def test_synthetic_response_passes(self, signer):
        response = signer.response(
            NONCE, [good_gpu_claims(), good_gpu_claims(ueid="2")]
        )
        overall = verify_nras_response(response, NONCE, signer.jwks)
        assert overall["eat_nonce"] == NONCE
        assert set(overall["submods"]) == {"GPU-0", "GPU-1"}

    def test_jwks_is_fetched_when_not_given(self, signer, monkeypatch):
        calls = []

        def fake_fetch():
            calls.append(1)
            return signer.jwks

        monkeypatch.setattr(
            "nvidia_pytools.token_verification.fetch_nras_jwks", fake_fetch
        )
        verify_nras_response(signer.response(NONCE), NONCE)
        assert calls == [1]

    @pytest.mark.parametrize("response", [{}, [], [["JWT", "a.b.c"]], "nope"])
    def test_invalid_response_shape(self, response, signer):
        with pytest.raises(TokenVerificationError, match="Invalid NRAS response"):
            verify_nras_response(response, NONCE, signer.jwks)

    @pytest.mark.parametrize("first", ["JWT", ["JWT"], {"JWT": "a.b.c"}, ["JWT", 7]])
    def test_missing_overall_token(self, first, signer):
        with pytest.raises(TokenVerificationError, match="missing overall token"):
            verify_nras_response([first, {"GPU-0": "a.b.c"}], NONCE, signer.jwks)

    def test_nras_error_details_in_device_token(self, signer):
        response = signer.response(
            NONCE, [good_gpu_claims(**{"x-nvidia-error-details": "RIM fetch failed"})]
        )
        with pytest.raises(
            TokenVerificationError, match="NRAS reported error for 'GPU-0'"
        ):
            verify_nras_response(response, NONCE, signer.jwks)

    def test_gpu_token_swapped_between_responses(self, signer):
        first = signer.response(NONCE, [good_gpu_claims()])
        second = signer.response(NONCE, [good_gpu_claims(ueid="other")])
        swapped = [first[0], second[1]]
        with pytest.raises(TokenVerificationError, match="digest mismatch"):
            verify_nras_response(swapped, NONCE, signer.jwks)

    def test_overall_token_from_unknown_key(self, signer):
        response = NrasSigner(kid="nv-eat-kid-unknown").response(NONCE)
        with pytest.raises(TokenVerificationError, match="No key with kid"):
            verify_nras_response(response, NONCE, signer.jwks)
