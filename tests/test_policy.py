# Copyright 2026 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Tests for nvidia_pytools.policy: AttestationPolicy loading, the exact-match
# and nested-dict rule semantics against overall and detached claims, failure
# messages, and the validate_gpu_with_policy helper. Claims come from the real
# H100 NVL NRAS response (see tests/data/README.md).

import json

import pytest

from nvidia_pytools import (
    AttestationPolicy,
    GpuClaims,
    PolicyValidationError,
    extract_detached_claims,
    validate_gpu_with_policy,
)


def policy(overall=None, detached=None, **extra):
    data = {
        "version": "4.0",
        "authorization-rules": {
            "type": "JWT",
            "overall-claims": overall or {},
            "detached-claims": detached or {},
        },
    }
    data.update(extra)
    return data


@pytest.fixture(scope="module")
def claims(h100) -> GpuClaims:
    return extract_detached_claims(h100.nras_response, 0)


class TestLoading:
    def test_requires_data_or_file(self):
        with pytest.raises(ValueError, match="policy_data or policy_file"):
            AttestationPolicy()

    def test_from_data(self):
        assert AttestationPolicy(policy_data=policy()).policy["version"] == "4.0"

    def test_from_file(self, tmp_path):
        path = tmp_path / "policy.json"
        path.write_text(json.dumps(policy(detached={"measres": "success"})))
        loaded = AttestationPolicy(policy_file=str(path))
        assert loaded.policy["authorization-rules"]["detached-claims"] == {
            "measres": "success"
        }

    def test_missing_file(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="Policy file not found"):
            AttestationPolicy(policy_file=str(tmp_path / "nope.json"))

    def test_invalid_json_file(self, tmp_path):
        path = tmp_path / "bad.json"
        path.write_text("{not json")
        with pytest.raises(json.JSONDecodeError):
            AttestationPolicy(policy_file=str(path))

    def test_authorization_rules_required(self):
        with pytest.raises(ValueError, match="authorization-rules"):
            AttestationPolicy(policy_data={"version": "4.0"})

    def test_summary(self):
        p = AttestationPolicy(
            policy_data=policy(
                overall={"x-nvidia-overall-att-result": True},
                detached={"measres": "success", "secboot": True},
            )
        )
        assert p.get_policy_summary() == (
            "Policy v4.0 (type=JWT, 1 overall rules, 2 detached rules)"
        )

    def test_summary_defaults(self):
        p = AttestationPolicy(policy_data={"authorization-rules": {}})
        assert p.get_policy_summary() == (
            "Policy vunknown (type=unknown, 0 overall rules, 0 detached rules)"
        )


class TestRules:
    def test_empty_rules_pass(self, claims):
        assert AttestationPolicy(policy_data=policy()).validate_claims(claims)

    def test_real_gpu_passes_a_realistic_policy(self, claims):
        p = policy(
            overall={"x-nvidia-overall-att-result": True, "x-nvidia-ver": "3.0"},
            detached={
                "hwmodel": "GH100",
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
                "x-nvidia-gpu-driver-rim-cert-chain": {
                    "x-nvidia-cert-ocsp-status": "good",
                },
            },
        )
        assert AttestationPolicy(policy_data=p).validate_claims(claims)

    def test_detached_mismatch(self, claims):
        p = AttestationPolicy(policy_data=policy(detached={"measres": "fail"}))
        with pytest.raises(PolicyValidationError) as e:
            p.validate_claims(claims)
        assert (
            str(e.value) == "Detached claim 'measres': expected 'fail', got 'success'"
        )

    def test_overall_mismatch(self, claims):
        p = AttestationPolicy(
            policy_data=policy(overall={"x-nvidia-overall-att-result": False})
        )
        with pytest.raises(PolicyValidationError, match="^Overall claim"):
            p.validate_claims(claims)

    def test_overall_rules_do_not_see_detached_claims(self, claims):
        # Overall rules are checked against the overall token only: a detached
        # claim name there is simply absent.
        p = AttestationPolicy(policy_data=policy(overall={"measres": "success"}))
        with pytest.raises(PolicyValidationError, match="expected 'success', got None"):
            p.validate_claims(claims)

    def test_missing_claim_reads_as_none(self, claims):
        p = AttestationPolicy(policy_data=policy(detached={"x-nvidia-no-such": 1}))
        with pytest.raises(PolicyValidationError, match="got None"):
            p.validate_claims(claims)

    def test_values_are_compared_exactly(self, claims):
        for wrong in ("SUCCESS", "succes", None, 1):
            p = AttestationPolicy(policy_data=policy(detached={"measres": wrong}))
            with pytest.raises(PolicyValidationError):
                p.validate_claims(claims)

    def test_nested_subkey_mismatch(self, claims):
        p = AttestationPolicy(
            policy_data=policy(
                detached={
                    "x-nvidia-gpu-attestation-report-cert-chain": {
                        "x-nvidia-cert-ocsp-status": "revoked"
                    }
                }
            )
        )
        with pytest.raises(PolicyValidationError) as e:
            p.validate_claims(claims)
        assert str(e.value) == (
            "Detached claim 'x-nvidia-gpu-attestation-report-cert-chain."
            "x-nvidia-cert-ocsp-status': expected 'revoked', got 'good'"
        )

    def test_nested_rule_only_checks_listed_subkeys(self, claims):
        p = AttestationPolicy(
            policy_data=policy(
                detached={
                    "x-nvidia-gpu-vbios-rim-cert-chain": {
                        "x-nvidia-cert-status": "valid"
                    }
                }
            )
        )
        assert p.validate_claims(claims)

    def test_nested_rule_against_scalar_claim(self, claims):
        p = AttestationPolicy(policy_data=policy(detached={"measres": {"x": 1}}))
        with pytest.raises(PolicyValidationError, match="expected dict, got str"):
            p.validate_claims(claims)

    def test_nested_rule_against_missing_claim(self, claims):
        p = AttestationPolicy(policy_data=policy(detached={"absent": {"x": 1}}))
        with pytest.raises(PolicyValidationError, match="expected dict, got NoneType"):
            p.validate_claims(claims)

    def test_first_failure_is_reported(self, claims):
        p = AttestationPolicy(
            policy_data=policy(
                overall={"x-nvidia-overall-att-result": False},
                detached={"measres": "fail"},
            )
        )
        with pytest.raises(PolicyValidationError, match="^Overall claim"):
            p.validate_claims(claims)


class TestHelper:
    def test_with_policy_data(self, claims):
        assert validate_gpu_with_policy(
            claims, policy_data=policy(detached={"secboot": True})
        )

    def test_with_policy_file(self, claims, tmp_path):
        path = tmp_path / "policy.json"
        path.write_text(json.dumps(policy(detached={"hwmodel": "GH100"})))
        assert validate_gpu_with_policy(claims, policy_file=str(path))

    def test_failure_propagates(self, claims):
        with pytest.raises(PolicyValidationError):
            validate_gpu_with_policy(
                claims, policy_data=policy(detached={"hwmodel": "GB200"})
            )

    def test_synthetic_claims(self):
        claims = GpuClaims(
            raw_claims={"measres": "fail", "secboot": False},
            raw_overall_claims={"x-nvidia-overall-att-result": False},
        )
        with pytest.raises(
            PolicyValidationError, match="'secboot': expected True, got False"
        ):
            validate_gpu_with_policy(
                claims, policy_data=policy(detached={"secboot": True})
            )
