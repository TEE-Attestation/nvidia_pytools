# Copyright 2026 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Tests for the entry points TAS uses: verify_gpu_evidence (envelope parsing,
# nonce freshness, mode dispatch, policy as the final arbiter),
# verify_gpu_attestation (several GPUs), the NRAS remote path with the real
# H100 NVL response, the NRAS HTTP client and the nvidia-verify CLI. Nothing
# here reaches the network (see conftest.no_network).

import base64
import json
from types import SimpleNamespace

import pytest
from conftest import good_gpu_claims

import nvidia_pytools.fetch as fetch
import nvidia_pytools.remote as remote
import nvidia_pytools.verify as verify_mod
from nvidia_pytools import (
    MODE_LOCAL,
    MODE_REMOTE,
    AttestationPolicy,
    GpuClaims,
    attest_gpu,
    fetch_nras_jwks,
    verify_gpu_attestation,
    verify_gpu_evidence,
)
from nvidia_pytools.remote import remote_verify

OK_CLAIMS = GpuClaims(
    raw_claims=good_gpu_claims(),
    raw_overall_claims={"x-nvidia-overall-att-result": True},
)


def policy_requiring(**detached):
    return AttestationPolicy(
        policy_data={
            "version": "4.0",
            "authorization-rules": {"type": "JWT", "detached-claims": detached},
        }
    )


@pytest.fixture
def backend(monkeypatch):
    """Replace remote_verify with a recorder returning a configurable result."""
    state = {"result": (True, OK_CLAIMS, None), "calls": []}

    def fake(**kwargs):
        state["calls"].append(kwargs)
        return state["result"]

    monkeypatch.setattr(verify_mod, "remote_verify", fake)
    return state


# --------------------------------------------------------------------------- #
# verify_gpu_evidence: envelope and dispatch
# --------------------------------------------------------------------------- #
class TestEnvelope:
    def test_real_envelope_reaches_the_backend(self, h100, backend):
        ok, claims, error = verify_gpu_evidence(h100.envelope_b64, device_index=3)
        assert (ok, claims, error) == (True, OK_CLAIMS, None)
        (call,) = backend["calls"]
        assert call == {
            "nonce": h100.nonce,
            "arch": "HOPPER",
            "evidence": h100.evidence_b64,
            "certificate": h100.certificate_b64,
            "device_index": 3,
        }

    @pytest.mark.parametrize(
        "evidence_b64, message",
        [
            ("", "empty evidence"),
            (base64.b64encode(b"not json").decode(), "invalid evidence JSON"),
            (
                base64.b64encode(b"[1, 2]").decode(),
                "invalid evidence JSON: expected an object",
            ),
            (base64.b64encode(b"{}").decode(), "missing fields"),
        ],
    )
    def test_undecodable_envelopes(self, evidence_b64, message, backend):
        ok, claims, error = verify_gpu_evidence(evidence_b64, device_index=1)
        assert (ok, claims) == (False, None)
        assert error.startswith("GPU 1: ") and message in error
        assert backend["calls"] == []

    @pytest.mark.parametrize("field", ["arch", "certificate", "evidence", "nonce"])
    def test_each_field_is_required(self, h100, backend, field):
        for value in (None, "", 12345, ["x"], {"v": "x"}):
            ok, claims, error = verify_gpu_evidence(
                h100.envelope_with(**{field: value})
            )
            assert (ok, claims) == (False, None)
            assert error == f"GPU 0: missing fields: ['{field}']"
        assert backend["calls"] == []

    @pytest.mark.parametrize("nonce", ["abc", "zz" * 32, "ab" * 31, "ab" * 33])
    def test_envelope_nonce_must_be_64_hex(self, h100, backend, nonce):
        ok, claims, error = verify_gpu_evidence(
            h100.envelope_with(nonce=nonce), expected_nonce=nonce
        )
        assert (ok, claims) == (False, None)
        assert error == "GPU 0: nonce must be a 64-character hexadecimal string"
        assert backend["calls"] == []

    def test_unsupported_architecture(self, h100, backend):
        ok, _, error = verify_gpu_evidence(h100.envelope_with(arch="AMPERE"))
        assert not ok and error == "GPU 0: unsupported architecture 'AMPERE'"
        assert backend["calls"] == []

    def test_unknown_mode(self, h100, backend):
        ok, claims, error = verify_gpu_evidence(h100.envelope_b64, mode="cloud")
        assert (ok, claims, error) == (
            False,
            None,
            "GPU 0: unknown verification mode 'cloud'",
        )
        assert backend["calls"] == []

    def test_local_mode_dispatches_to_local_verify(self, h100, backend, monkeypatch):
        seen = {}

        def fake_local(**kwargs):
            seen.update(kwargs)
            return True, OK_CLAIMS, None

        monkeypatch.setattr("nvidia_pytools.local.local_verify", fake_local)
        ok, _, _ = verify_gpu_evidence(h100.envelope_b64, mode=MODE_LOCAL)
        assert ok and seen["nonce"] == h100.nonce and seen["collateral"] is None
        assert backend["calls"] == []


class TestNonceFreshness:
    def test_matching_nonce_is_case_insensitive(self, h100, backend):
        ok, _, _ = verify_gpu_evidence(
            h100.envelope_b64, expected_nonce=h100.nonce.upper()
        )
        assert ok and len(backend["calls"]) == 1

    def test_stale_nonce_is_rejected_before_any_backend_call(self, h100, backend):
        ok, claims, error = verify_gpu_evidence(
            h100.envelope_b64, expected_nonce="00" * 32
        )
        assert (ok, claims) == (False, None)
        assert error == "GPU 0: evidence nonce does not match expected nonce"
        assert backend["calls"] == []

    def test_no_expected_nonce_skips_the_check(self, h100, backend):
        ok, _, _ = verify_gpu_evidence(h100.envelope_with(nonce="ab" * 32))
        assert ok


class TestPolicyOnlyTightens:
    def test_policy_pass(self, h100, backend):
        ok, claims, error = verify_gpu_evidence(
            h100.envelope_b64, policy=policy_requiring(measres="success")
        )
        assert (ok, claims, error) == (True, OK_CLAIMS, None)

    def test_policy_fail_returns_claims(self, h100, backend):
        ok, claims, error = verify_gpu_evidence(
            h100.envelope_b64, policy=policy_requiring(measres="fail")
        )
        assert not ok and claims is OK_CLAIMS
        assert error.startswith(
            "GPU 0: policy validation failed: Detached claim 'measres'"
        )

    def test_backend_failure_without_policy(self, h100, backend):
        backend["result"] = (
            False,
            OK_CLAIMS,
            "GPU 0: NRAS attestation result is false",
        )
        ok, claims, error = verify_gpu_evidence(h100.envelope_b64)
        assert (ok, claims, error) == (
            False,
            OK_CLAIMS,
            "GPU 0: NRAS attestation result is false",
        )

    def test_policy_cannot_override_a_failed_verdict(self, h100, backend):
        # The backend said no (NRAS overall result false, measurement
        # mismatch, revoked chain...). A policy that happens to be satisfied
        # by the claims must not turn that into a pass; the backend's error
        # is reported and the claims stay available for logging.
        backend["result"] = (
            False,
            OK_CLAIMS,
            "GPU 0: NRAS attestation result is false",
        )
        ok, claims, error = verify_gpu_evidence(
            h100.envelope_b64, policy=policy_requiring(hwmodel="GH100")
        )
        assert (ok, claims, error) == (
            False,
            OK_CLAIMS,
            "GPU 0: NRAS attestation result is false",
        )

    def test_failed_verdict_is_reported_before_a_failing_policy(self, h100, backend):
        backend["result"] = (
            False,
            OK_CLAIMS,
            "GPU 0: measurement mismatch at indices [8]",
        )
        ok, claims, error = verify_gpu_evidence(
            h100.envelope_b64, policy=policy_requiring(measres="fail")
        )
        assert (ok, claims, error) == (
            False,
            OK_CLAIMS,
            "GPU 0: measurement mismatch at indices [8]",
        )

    def test_local_backend_failure_is_final_too(self, h100, backend, monkeypatch):
        failed = GpuClaims(
            raw_claims=good_gpu_claims(measres="fail", secboot=None, dbgstat=None),
            raw_overall_claims={"x-nvidia-overall-att-result": False},
        )
        monkeypatch.setattr(
            "nvidia_pytools.local.local_verify",
            lambda **kwargs: (
                False,
                failed,
                "GPU 0: measurement mismatch at indices [8]",
            ),
        )
        ok, claims, error = verify_gpu_evidence(
            h100.envelope_b64, mode=MODE_LOCAL, policy=policy_requiring(hwmodel="GH100")
        )
        assert (ok, claims, error) == (
            False,
            failed,
            "GPU 0: measurement mismatch at indices [8]",
        )
        assert backend["calls"] == []

    def test_no_claims_means_failure_even_with_policy(self, h100, backend):
        backend["result"] = (False, None, "GPU 0: NRAS error: boom")
        ok, claims, error = verify_gpu_evidence(
            h100.envelope_b64, policy=policy_requiring(measres="success")
        )
        assert (ok, claims, error) == (False, None, "GPU 0: NRAS error: boom")


# --------------------------------------------------------------------------- #
# verify_gpu_attestation: several GPUs
# --------------------------------------------------------------------------- #
class TestMultipleGpus:
    def entries(self, h100, *indices):
        return [
            {"type": "gpu-nvidia", "device-index": i, "evidence": h100.envelope_b64}
            for i in indices
        ]

    def test_sorted_by_device_index_and_all_claims_returned(self, h100, backend):
        ok, claims, error = verify_gpu_attestation(self.entries(h100, 2, 0, 1))
        assert ok and error is None and claims == [OK_CLAIMS] * 3
        assert [c["device_index"] for c in backend["calls"]] == [0, 1, 2]

    def test_stops_at_first_failure(self, h100, backend):
        entries = self.entries(h100, 0, 1, 2)
        entries[1]["evidence"] = h100.envelope_with(arch="AMPERE")
        ok, claims, error = verify_gpu_attestation(entries)
        assert not ok and error == "GPU 1: unsupported architecture 'AMPERE'"
        assert claims == [OK_CLAIMS, None]
        assert len(backend["calls"]) == 1

    def test_expected_nonce_applies_to_every_gpu(self, h100, backend):
        ok, _, error = verify_gpu_attestation(
            self.entries(h100, 0, 1), expected_nonce="11" * 32
        )
        assert not ok and error == "GPU 0: evidence nonce does not match expected nonce"

    def test_empty_list(self, backend):
        assert verify_gpu_attestation([]) == (True, [], None)

    def test_missing_keys_default(self, backend):
        ok, claims, error = verify_gpu_attestation([{}])
        assert not ok and claims == [None] and error == "GPU 0: empty evidence"


# --------------------------------------------------------------------------- #
# remote_verify with the real NRAS response
# --------------------------------------------------------------------------- #
class TestRemoteVerify:
    @pytest.fixture
    def nras(self, h100, monkeypatch):
        """attest_gpu returns the recorded response; the JWKS is the recorded one."""
        state = {"response": h100.nras_response, "calls": []}

        def fake_attest(**kwargs):
            state["calls"].append(kwargs)
            if isinstance(state["response"], Exception):
                raise state["response"]
            return state["response"]

        monkeypatch.setattr(remote, "attest_gpu", fake_attest)
        monkeypatch.setattr(
            "nvidia_pytools.token_verification.fetch_nras_jwks", lambda: h100.jwks
        )
        return state

    def call(self, h100, **overrides):
        kwargs = dict(
            nonce=h100.nonce,
            arch="HOPPER",
            evidence=h100.evidence_b64,
            certificate=h100.certificate_b64,
            device_index=0,
        )
        kwargs.update(overrides)
        return remote_verify(**kwargs)

    def test_real_response_verifies(self, h100, nras):
        ok, claims, error = self.call(h100)
        assert ok and error is None
        assert claims.hwmodel == "GH100"
        assert claims.driver_version == "610.57.04"
        assert claims.vbios_version == "96.00.9F.00.02"
        assert claims.measres == "success" and claims.secboot is True
        assert claims.overall_att_result is True
        assert claims.raw_overall_claims["eat_nonce"] == h100.nonce
        (call,) = nras["calls"]
        assert call == {
            "nonce": h100.nonce,
            "arch": "HOPPER",
            "evidence_list": [
                {"evidence": h100.evidence_b64, "certificate": h100.certificate_b64}
            ],
        }

    def test_through_verify_gpu_evidence(self, h100, nras):
        ok, claims, _ = verify_gpu_evidence(
            h100.envelope_b64,
            expected_nonce=h100.nonce,
            mode=MODE_REMOTE,
            policy=policy_requiring(measres="success", hwmodel="GH100"),
        )
        assert ok and claims.attestation_report_signature_verified is True

    def test_nras_rejects_evidence(self, h100, nras):
        nras["response"] = ValueError(
            "NRAS attestation failed (HTTP 400): bad evidence"
        )
        ok, claims, error = self.call(h100)
        assert (ok, claims) == (False, None)
        assert error == "GPU 0: NRAS attestation failed (HTTP 400): bad evidence"

    def test_nras_unreachable(self, h100, nras):
        nras["response"] = ConnectionError("refused")
        ok, claims, error = self.call(h100, device_index=2)
        assert (ok, claims) == (False, None) and error == "GPU 2: NRAS error: refused"

    def test_response_for_another_nonce_is_rejected(self, h100, nras):
        ok, claims, error = self.call(h100, nonce="cd" * 32)
        assert (ok, claims) == (False, None)
        assert error.startswith(
            "GPU 0: token verification failed: GPU-0 token EAT nonce mismatch"
        )

    def test_tampered_gpu_token_is_rejected(self, h100, nras):
        overall, tokens = h100.nras_response
        header, payload, sig = tokens["GPU-0"].split(".")
        nras["response"] = [overall, {"GPU-0": f"{header}.{payload}.{sig[:-4]}AAAA"}]
        ok, claims, error = self.call(h100)
        assert (ok, claims) == (False, None)
        assert "token verification failed" in error

    def test_overall_result_false_returns_claims(self, h100, nras, signer, monkeypatch):
        monkeypatch.setattr(
            "nvidia_pytools.token_verification.fetch_nras_jwks", lambda: signer.jwks
        )
        nras["response"] = signer.response(
            h100.nonce, [good_gpu_claims(measres="fail")], overall_result=False
        )
        ok, claims, error = self.call(h100)
        assert not ok and error == "GPU 0: NRAS attestation result is false"
        assert claims.measres == "fail" and claims.overall_att_result is False

    def test_missing_device_token(self, h100, nras, signer, monkeypatch):
        monkeypatch.setattr(
            "nvidia_pytools.token_verification.fetch_nras_jwks", lambda: signer.jwks
        )
        nras["response"] = signer.response(h100.nonce, [good_gpu_claims()])
        ok, claims, error = self.call(h100, device_index=1)
        assert (ok, claims) == (False, None)
        assert (
            error
            == "GPU 1: failed to parse NRAS claims: No detached claims found for GPU-1"
        )


# --------------------------------------------------------------------------- #
# NRAS HTTP client
# --------------------------------------------------------------------------- #
class FakeSession:
    def __init__(self, status=200, body=None):
        self.status, self.body, self.calls = status, body, []

    def _respond(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        return SimpleNamespace(
            status_code=self.status,
            text=json.dumps(self.body),
            json=lambda: self.body,
        )

    def post(self, url, **kwargs):
        return self._respond("POST", url, **kwargs)

    def get(self, url, **kwargs):
        return self._respond("GET", url, **kwargs)


class TestNrasClient:
    @pytest.fixture
    def session(self, monkeypatch):
        fake = FakeSession(body=[["JWT", "x"], {}])
        monkeypatch.setattr(fetch, "create_retry_session", lambda timeout: fake)
        return fake

    def test_attest_gpu_request_shape(self, h100, session):
        evidence_list = [
            {"evidence": h100.evidence_b64, "certificate": h100.certificate_b64}
        ]
        result = attest_gpu(
            nonce=h100.nonce, arch="HOPPER", evidence_list=evidence_list
        )
        assert result == [["JWT", "x"], {}]
        ((method, url, kwargs),) = session.calls
        assert (method, url) == ("POST", fetch.NRAS_GPU_ATTEST_URL)
        assert kwargs["json"] == {
            "nonce": h100.nonce,
            "arch": "HOPPER",
            "evidence_list": evidence_list,
            "claims_version": "3.0",
        }
        assert kwargs["headers"]["Accept"] == "application/json"
        assert kwargs["timeout"] == fetch.NRAS_TIMEOUT_SECONDS

    @pytest.mark.parametrize("nonce", ["", "abc", "zz" * 32, "ab" * 31, "ab" * 33])
    def test_attest_gpu_validates_the_nonce_first(self, nonce, session):
        with pytest.raises(ValueError, match="64-character hexadecimal"):
            attest_gpu(nonce=nonce, arch="HOPPER", evidence_list=[])
        assert session.calls == []

    def test_attest_gpu_non_200(self, h100, session):
        session.status, session.body = 503, {"error": "busy"}
        with pytest.raises(ValueError, match=r"HTTP 503.*busy"):
            attest_gpu(nonce=h100.nonce, arch="HOPPER", evidence_list=[])

    def test_fetch_jwks(self, session):
        session.body = {"keys": []}
        assert fetch_nras_jwks() == {"keys": []}
        ((method, url, _),) = session.calls
        assert (method, url) == ("GET", fetch.NRAS_JWKS_URL)

    def test_fetch_jwks_non_200(self, session):
        session.status = 404
        with pytest.raises(ValueError, match="HTTP 404"):
            fetch_nras_jwks()

    def test_create_retry_session_configuration(self):
        session = fetch.create_retry_session(retries=5, timeout=7)
        adapter = session.get_adapter("https://nras.attestation.nvidia.com/")
        assert adapter.max_retries.total == 5
        assert session.timeout == 7


# --------------------------------------------------------------------------- #
# nvidia-verify CLI
# --------------------------------------------------------------------------- #
class TestCli:
    @pytest.fixture
    def evidence_file(self, h100, tmp_path):
        path = tmp_path / "evidence.txt"
        path.write_text(h100.envelope_b64 + "\n")
        return str(path)

    def run(self, monkeypatch, *argv):
        monkeypatch.setattr("sys.argv", ["nvidia-verify", *argv])
        with pytest.raises(SystemExit) as e:
            verify_mod.main()
        return e.value.code

    def test_pass(self, evidence_file, backend, monkeypatch, h100):
        assert (
            self.run(monkeypatch, evidence_file, "--nonce", h100.nonce, "--quiet") == 0
        )
        assert backend["calls"][0]["nonce"] == h100.nonce

    def test_fail(self, evidence_file, backend, monkeypatch):
        backend["result"] = (False, None, "GPU 0: NRAS error: down")
        assert self.run(monkeypatch, evidence_file, "--quiet") == 1

    def test_policy_file(self, evidence_file, backend, monkeypatch, tmp_path):
        policy = tmp_path / "policy.json"
        policy.write_text(
            json.dumps(
                {
                    "version": "4.0",
                    "authorization-rules": {"detached-claims": {"measres": "fail"}},
                }
            )
        )
        assert self.run(monkeypatch, evidence_file, "-p", str(policy), "--quiet") == 1

    def test_policy_does_not_rescue_a_failed_verification(
        self, evidence_file, backend, monkeypatch, tmp_path
    ):
        backend["result"] = (
            False,
            OK_CLAIMS,
            "GPU 0: NRAS attestation result is false",
        )
        policy = tmp_path / "policy.json"
        policy.write_text(
            json.dumps(
                {
                    "version": "4.0",
                    "authorization-rules": {"detached-claims": {"hwmodel": "GH100"}},
                }
            )
        )
        assert self.run(monkeypatch, evidence_file, "-p", str(policy), "--quiet") == 1

    def test_stale_nonce(self, evidence_file, backend, monkeypatch):
        assert (
            self.run(monkeypatch, evidence_file, "--nonce", "00" * 32, "--quiet") == 1
        )
        assert backend["calls"] == []
