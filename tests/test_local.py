# Copyright 2026 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Tests for the local (NRAS-free) verification path against the real H100 NVL
# evidence: the full local_verify pipeline, collateral handling, OCSP as a soft
# or hard signal, tamper detection, and the building blocks (report parsing,
# device certificates, RIM parsing/signatures, measurement comparison). Facts
# asserted here are listed in tests/data/README.md.

import base64
import copy
import datetime
import json

import pytest
from conftest import DRIVER_RIM_ID, VBIOS_RIM_ID
from cryptography import x509

import nvidia_pytools.local.verifier as verifier_mod
from nvidia_pytools import (
    MODE_LOCAL,
    AttestationPolicy,
    GpuCollateral,
    LocalVerifyOptions,
    get_collateral_refs,
    verify_gpu_evidence,
)
from nvidia_pytools.local.certs import (
    CertChainError,
    check_cert_expiration,
    extract_fwid,
    extract_hwmodel,
    extract_ueid,
    validate_cert_chain,
)
from nvidia_pytools.local.constants import (
    DEVICE_ROOT_CERT_PEM,
    NVDEC0_DISABLED,
    NVDEC0_ENABLED,
    NVDEC0_MEASUREMENT_INDEX,
    RIM_ROOT_CERT_PEM,
)
from nvidia_pytools.local.measurements import compare_measurements
from nvidia_pytools.local.report import ReportParseError, parse_attestation_report
from nvidia_pytools.local.rim import (
    RimError,
    construct_driver_rim_id,
    construct_vbios_rim_id,
    parse_rim_xml,
    verify_rim_signature,
)
from nvidia_pytools.local.signature import (
    SignatureVerificationError,
    extract_leaf_cert_pem,
    verify_report_signature,
)
from nvidia_pytools.local.verifier import local_verify
from nvidia_pytools.verify import main as verify_main

HWMODEL = "GH100 A01 GSP BROM"
UEID = "684859434327858824983410555138878981514066039184"


def run_local(h100, collateral=None, **overrides):
    kwargs = dict(
        nonce=h100.nonce,
        arch="HOPPER",
        evidence=h100.evidence_b64,
        certificate=h100.certificate_b64,
        device_index=0,
        collateral=(
            GpuCollateral(rims=dict(h100.rims)) if collateral is None else collateral
        ),
    )
    kwargs.update(overrides)
    return local_verify(**kwargs)


def with_byte_flipped(evidence_b64: str, offset: int) -> str:
    raw = bytearray(base64.b64decode(evidence_b64))
    raw[offset] ^= 0x01
    return base64.b64encode(bytes(raw)).decode()


@pytest.fixture(scope="module")
def report(h100):
    return parse_attestation_report(h100.evidence_b64, h100.certificate_b64)


@pytest.fixture(scope="module")
def device_certs(report):
    return validate_cert_chain(report.cert_chain_pem, DEVICE_ROOT_CERT_PEM)


@pytest.fixture(scope="module")
def rims(h100):
    return {rim_id: parse_rim_xml(xml, rim_id) for rim_id, xml in h100.rims.items()}


# --------------------------------------------------------------------------- #
# Full pipeline
# --------------------------------------------------------------------------- #
class TestLocalVerify:
    def test_real_evidence_passes(self, h100, stub_ocsp):
        ok, claims, error = run_local(h100)
        assert ok and error is None
        assert claims.measres == "success"
        assert claims.secboot is True and claims.dbgstat == "disabled"
        assert claims.hwmodel == HWMODEL
        assert claims["ueid"] == UEID
        assert claims["oemid"] == "5703"
        assert claims.driver_version == "610.57.04"
        assert claims.vbios_version == "96.00.9F.00.02"
        assert claims.attestation_report_nonce_match is True
        assert claims.attestation_report_signature_verified is True
        assert claims["x-nvidia-gpu-attestation-report-cert-chain-fwid-match"] is True
        assert claims["x-nvidia-gpu-claims-version"] == "3.0"
        for prefix in ("driver", "vbios"):
            for suffix in (
                "fetched",
                "schema-validated",
                "signature-verified",
                "version-match",
                "measurements-available",
            ):
                assert claims[f"x-nvidia-gpu-{prefix}-rim-{suffix}"] is True, suffix
        assert claims.raw_overall_claims == {
            "x-nvidia-overall-att-result": True,
            "x-nvidia-ver": "3.0",
            "eat_nonce": h100.nonce,
        }
        # Device chain (leaf skipped) plus the two RIM signing chains.
        assert stub_ocsp.calls == [(5, True), (4, False), (4, False)]

    def test_cert_chain_claims(self, h100, stub_ocsp):
        _, claims, _ = run_local(h100)
        device = claims["x-nvidia-gpu-attestation-report-cert-chain"]
        assert device["x-nvidia-cert-status"] == "valid"
        assert device["x-nvidia-cert-ocsp-status"] == "good"
        assert device["x-nvidia-cert-expiration-date"].startswith("9999-12-31")
        assert claims["x-nvidia-gpu-driver-rim-cert-chain"][
            "x-nvidia-cert-expiration-date"
        ].startswith("2028-07-28")
        assert claims["x-nvidia-gpu-vbios-rim-cert-chain"][
            "x-nvidia-cert-expiration-date"
        ].startswith("2028-01-07")

    def test_through_verify_gpu_evidence_with_policy(self, h100, stub_ocsp):
        policy = AttestationPolicy(
            policy_data={
                "version": "4.0",
                "authorization-rules": {
                    "overall-claims": {"x-nvidia-overall-att-result": True},
                    "detached-claims": {
                        "hwmodel": HWMODEL,
                        "measres": "success",
                        "x-nvidia-gpu-driver-version": "610.57.04",
                        "x-nvidia-gpu-attestation-report-cert-chain": {
                            "x-nvidia-cert-ocsp-status": "good"
                        },
                    },
                },
            }
        )
        ok, claims, error = verify_gpu_evidence(
            h100.envelope_b64,
            expected_nonce=h100.nonce,
            mode=MODE_LOCAL,
            policy=policy,
            collateral=GpuCollateral(rims=dict(h100.rims)),
        )
        assert ok and error is None and claims.hwmodel == HWMODEL

    def test_missing_rims_are_fetched_and_cached(self, h100, stub_ocsp, monkeypatch):
        fetched = []

        def fake_fetch(rim_id):
            fetched.append(rim_id)
            return h100.rims[rim_id], "sha256"

        monkeypatch.setattr(verifier_mod, "fetch_rim", fake_fetch)
        collateral = GpuCollateral(rims={DRIVER_RIM_ID: h100.rims[DRIVER_RIM_ID]})
        ok, _, _ = run_local(h100, collateral=collateral)
        assert ok
        assert fetched == [VBIOS_RIM_ID]
        assert collateral.rims == h100.rims  # the fetched RIM is stored back

    def test_no_collateral_at_all_fetches_both(self, h100, stub_ocsp, monkeypatch):
        fetched = []
        monkeypatch.setattr(
            verifier_mod,
            "fetch_rim",
            lambda rim_id: (fetched.append(rim_id), h100.rims[rim_id], "")[1:],
        )
        ok, _, _ = run_local(h100, collateral=GpuCollateral())
        assert ok and fetched == [DRIVER_RIM_ID, VBIOS_RIM_ID]

    def test_unsupported_architecture(self, h100, stub_ocsp):
        ok, claims, error = run_local(h100, arch="AMPERE")
        assert (ok, claims) == (False, None)
        assert error.startswith("GPU 0: unsupported architecture 'AMPERE'")


class TestChainVerdict:
    """Default: every chain needs an authenticated OCSP good and must be in validity."""

    def test_revoked_device_chain_fails_and_returns_claims(self, h100, stub_ocsp):
        stub_ocsp("revoked")
        ok, claims, error = run_local(h100)
        assert not ok
        assert error == (
            "GPU 0: attestation report certificate chain revoked; "
            "driver RIM certificate chain revoked; vbios RIM certificate chain revoked"
        )
        assert claims.measres == "success"  # measurements were still compared
        assert claims.overall_att_result is False
        chain = claims["x-nvidia-gpu-attestation-report-cert-chain"]
        assert chain["x-nvidia-cert-ocsp-status"] == "revoked"
        assert chain["x-nvidia-cert-revocation-reason"] == "keyCompromise"

    def test_revoked_fails_even_when_ocsp_is_optional(self, h100, stub_ocsp):
        stub_ocsp(device="revoked")
        ok, claims, error = run_local(
            h100, options=LocalVerifyOptions(ocsp_required=False)
        )
        assert not ok and error == "GPU 0: attestation report certificate chain revoked"
        assert claims.overall_att_result is False

    @pytest.mark.parametrize(
        "status, message",
        [
            ("unknown", "OCSP status unknown"),
            ("invalid", "OCSP status unknown"),
            ("unreachable", "OCSP status unknown"),
            ("none", "OCSP status undefined"),
        ],
    )
    def test_unestablished_status_fails_by_default(
        self, h100, stub_ocsp, status, message
    ):
        stub_ocsp(device=status)
        ok, claims, error = run_local(h100)
        assert not ok
        assert error == f"GPU 0: attestation report certificate chain {message}"
        assert claims is not None and claims.overall_att_result is False
        assert claims.measres == "success"

    def test_rim_chain_status_counts_too(self, h100, stub_ocsp):
        stub_ocsp(rims="unknown")
        ok, _, error = run_local(h100)
        assert not ok
        assert error == (
            "GPU 0: driver RIM certificate chain OCSP status unknown; "
            "vbios RIM certificate chain OCSP status unknown"
        )

    @pytest.mark.parametrize(
        "status, claim_status, response_valid",
        [
            ("unknown", "unknown", True),
            ("invalid", "unknown", False),
            ("unreachable", "unknown", False),
            ("none", "undefined", False),
        ],
    )
    def test_ocsp_optional_records_the_status(
        self, h100, stub_ocsp, status, claim_status, response_valid
    ):
        stub_ocsp(status)
        ok, claims, error = run_local(
            h100, options=LocalVerifyOptions(ocsp_required=False)
        )
        assert ok and error is None and claims.overall_att_result is True
        chain = claims["x-nvidia-gpu-driver-rim-cert-chain"]
        assert chain["x-nvidia-cert-ocsp-status"] == claim_status
        assert chain["x-nvidia-cert-ocsp-response-valid"] is response_valid

    def test_measurement_mismatch_and_chain_failure_are_both_reported(
        self, h100, stub_ocsp, rims, monkeypatch
    ):
        stub_ocsp(device="unknown")
        altered = copy.deepcopy(rims[VBIOS_RIM_ID])
        first_active = next(m for m in altered.measurements if m.active)
        first_active.alternatives = [b"\x5a" * 48]
        real_parse = verifier_mod.parse_rim_xml
        monkeypatch.setattr(
            verifier_mod,
            "parse_rim_xml",
            lambda xml, rim_id: (
                altered if rim_id == VBIOS_RIM_ID else real_parse(xml, rim_id)
            ),
        )
        monkeypatch.setattr(verifier_mod, "verify_rim_signature", lambda rim: None)
        ok, claims, error = run_local(h100)
        assert not ok
        assert error == (
            f"GPU 0: measurement mismatch at indices [{first_active.index + 1}]; "
            "attestation report certificate chain OCSP status unknown"
        )
        assert claims.measres == "fail"

    def test_expired_rim_chain_fails_by_default(self, h100, stub_ocsp, monkeypatch):
        # The fixture's RIM signing chains expire in 2028; the device chain never does.
        later = datetime.datetime(2029, 1, 1, tzinfo=datetime.timezone.utc)

        class FrozenDatetime(datetime.datetime):
            @classmethod
            def now(cls, tz=None):
                return later if tz else later.replace(tzinfo=None)

        monkeypatch.setattr(
            "nvidia_pytools.local.certs.datetime.datetime", FrozenDatetime
        )
        ok, claims, error = run_local(h100)
        assert not ok
        assert error == (
            "GPU 0: driver RIM certificate chain outside its validity period "
            "(earliest notAfter 2028-07-28 01:52:16+00:00); "
            "vbios RIM certificate chain outside its validity period "
            "(earliest notAfter 2028-01-07 18:39:27+00:00)"
        )
        assert (
            claims["x-nvidia-gpu-driver-rim-cert-chain"]["x-nvidia-cert-status"]
            == "expired"
        )
        assert (
            claims["x-nvidia-gpu-attestation-report-cert-chain"]["x-nvidia-cert-status"]
            == "valid"
        )

        ok, claims, error = run_local(
            h100, options=LocalVerifyOptions(allow_expired_certs=True)
        )
        assert ok and error is None
        assert (
            claims["x-nvidia-gpu-driver-rim-cert-chain"]["x-nvidia-cert-status"]
            == "expired"
        )

    def test_options_default_to_strict(self):
        assert LocalVerifyOptions() == LocalVerifyOptions(
            ocsp_required=True, allow_expired_certs=False
        )

    def test_options_flow_through_verify_gpu_evidence(self, h100, stub_ocsp):
        stub_ocsp("unreachable")
        ok, _, _ = verify_gpu_evidence(
            h100.envelope_b64,
            mode=MODE_LOCAL,
            collateral=GpuCollateral(rims=dict(h100.rims)),
        )
        assert not ok
        ok, _, _ = verify_gpu_evidence(
            h100.envelope_b64,
            mode=MODE_LOCAL,
            collateral=GpuCollateral(rims=dict(h100.rims)),
            options=LocalVerifyOptions(ocsp_required=False),
        )
        assert ok

    def test_cli_flags(self, h100, stub_ocsp, tmp_path, monkeypatch):
        stub_ocsp("unreachable")
        monkeypatch.setattr(
            verifier_mod, "fetch_rim", lambda rim_id: (h100.rims[rim_id], "")
        )
        evidence = tmp_path / "evidence.txt"
        evidence.write_text(h100.envelope_b64)

        def run(*flags):
            monkeypatch.setattr(
                "sys.argv",
                ["nvidia-verify", str(evidence), "-m", "local", "-q", *flags],
            )
            with pytest.raises(SystemExit) as e:
                verify_main()
            return e.value.code

        assert run() == 1
        assert run("--ocsp-optional") == 0


class TestTamperDetection:
    def test_wrong_nonce(self, h100, stub_ocsp):
        ok, claims, error = run_local(h100, nonce="ab" * 32)
        assert (ok, claims, error) == (
            False,
            None,
            "GPU 0: nonce mismatch in SPDM request",
        )

    @pytest.mark.parametrize(
        "nonce, message", [("xyz", "not valid hex"), ("ab" * 16, "must be 32 bytes")]
    )
    def test_malformed_nonce(self, h100, stub_ocsp, nonce, message):
        ok, claims, error = run_local(h100, nonce=nonce)
        assert (ok, claims) == (False, None) and message in error

    def test_tampered_signature(self, h100, stub_ocsp):
        ok, claims, error = run_local(
            h100, evidence=with_byte_flipped(h100.evidence_b64, -1)
        )
        assert (ok, claims) == (False, None)
        assert error.startswith("GPU 0: signature verification failed")

    def test_tampered_measurement_breaks_the_signature(self, h100, stub_ocsp, report):
        offset = report.raw_data.find(report.spdm_response.measurements[1].value)
        ok, claims, error = run_local(
            h100, evidence=with_byte_flipped(h100.evidence_b64, offset)
        )
        assert (ok, claims) == (False, None)
        assert error.startswith("GPU 0: signature verification failed")

    def test_certificate_from_another_gpu_is_rejected(self, h100, stub_ocsp):
        # NVIDIA's own sample Hopper chain has the right shape and root but a
        # different leaf key: the report signature must not verify under it.
        chain = h100.chain_pem.split("-----END CERTIFICATE-----\n", 1)[
            1
        ]  # drop the leaf
        ok, claims, error = run_local(
            h100, certificate=base64.b64encode(chain.encode()).decode()
        )
        assert (ok, claims) == (False, None)
        assert error.startswith("GPU 0: signature verification failed")

    def test_truncated_report(self, h100, stub_ocsp):
        short = base64.b64encode(base64.b64decode(h100.evidence_b64)[:100]).decode()
        ok, claims, error = run_local(h100, evidence=short)
        assert (ok, claims) == (False, None) and error.startswith(
            "GPU 0: report parse error"
        )

    def test_rim_under_the_wrong_id_is_a_version_mismatch(self, h100, stub_ocsp):
        collateral = GpuCollateral(
            rims={
                DRIVER_RIM_ID: h100.rims[DRIVER_RIM_ID],
                VBIOS_RIM_ID: h100.rims[DRIVER_RIM_ID],
            }
        )
        ok, claims, error = run_local(h100, collateral=collateral)
        assert (ok, claims) == (False, None)
        assert error == (
            "GPU 0: vbios RIM version mismatch: RIM '610.57.04' != evidence '96.00.9F.00.02'"
        )

    def test_tampered_rim_fails_its_signature(self, h100, stub_ocsp):
        xml = h100.rims[DRIVER_RIM_ID]
        tampered = xml.replace(b'active="True"', b'active="False"', 1)
        assert tampered != xml
        collateral = GpuCollateral(
            rims={DRIVER_RIM_ID: tampered, VBIOS_RIM_ID: h100.rims[VBIOS_RIM_ID]}
        )
        ok, claims, error = run_local(h100, collateral=collateral)
        assert (ok, claims) == (False, None)
        assert error.startswith("GPU 0: driver RIM error")

    def test_golden_value_mismatch_is_reported_with_claims(
        self, h100, stub_ocsp, rims, monkeypatch
    ):
        altered = copy.deepcopy(rims[VBIOS_RIM_ID])
        first_active = next(m for m in altered.measurements if m.active)
        first_active.alternatives = [b"\x5a" * 48]
        real_parse = verifier_mod.parse_rim_xml
        monkeypatch.setattr(
            verifier_mod,
            "parse_rim_xml",
            lambda xml, rim_id: (
                altered if rim_id == VBIOS_RIM_ID else real_parse(xml, rim_id)
            ),
        )
        monkeypatch.setattr(verifier_mod, "verify_rim_signature", lambda rim: None)
        ok, claims, error = run_local(h100)
        assert not ok
        assert (
            error
            == f"GPU 0: measurement mismatch at indices [{first_active.index + 1}]"
        )
        assert (
            claims.measres == "fail"
            and claims.secboot is None
            and claims.dbgstat is None
        )
        assert claims.overall_att_result is False


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class TestCollateralRefs:
    def test_real_envelope(self, h100):
        refs = get_collateral_refs(h100.envelope_b64)
        assert (refs.arch, refs.driver_rim_id, refs.vbios_rim_id) == (
            "HOPPER",
            DRIVER_RIM_ID,
            VBIOS_RIM_ID,
        )

    def test_unparseable_envelope(self):
        with pytest.raises(ValueError, match="GPU 0: empty evidence"):
            get_collateral_refs("")

    def test_unparseable_report(self, h100):
        broken = h100.envelope_with(evidence=base64.b64encode(b"\x00" * 50).decode())
        with pytest.raises(ValueError, match="GPU 4: report parse error"):
            get_collateral_refs(broken, device_index=4)

    def test_rim_id_construction(self):
        assert construct_driver_rim_id("HOPPER", "610.57.04") == DRIVER_RIM_ID
        assert (
            construct_driver_rim_id("BLACKWELL", "580.1", "GB200")
            == "NV_GPU_CC_DRIVER_GB200_580.1"
        )
        assert (
            construct_driver_rim_id("BLACKWELL", "580.1")
            == "NV_GPU_CC_DRIVER_GB100_580.1"
        )
        assert (
            construct_vbios_rim_id("1010", "0210", "886", "96.00.9f.00.02")
            == VBIOS_RIM_ID
        )


class TestReport:
    def test_structure(self, h100, report):
        assert len(report.raw_data) == 4129
        assert len(report.outer_signature) == 96
        assert report.raw_data.endswith(report.outer_signature)
        assert report.spdm_request.nonce.hex() == h100.nonce
        assert report.spdm_response.number_of_blocks == 64
        assert [b.index for b in report.spdm_response.measurements] == list(
            range(1, 65)
        )
        assert {len(b.value) for b in report.spdm_response.measurements} == {48}

    def test_opaque_data(self, report):
        opaque = report.opaque_data
        assert opaque.driver_version == "610.57.04"
        assert opaque.vbios_version == "96.00.9F.00.02"
        assert (opaque.project, opaque.project_sku, opaque.chip_sku) == (
            "1010",
            "0210",
            "886",
        )
        assert opaque.nvdec0_status == NVDEC0_DISABLED
        assert len(opaque.fwid) == 48

    def test_signature_verifies_with_the_leaf_only(self, report):
        leaf = extract_leaf_cert_pem(report.cert_chain_pem)
        verify_report_signature(
            report.data_without_signature, report.outer_signature, leaf
        )
        with pytest.raises(SignatureVerificationError):
            verify_report_signature(
                report.data_without_signature[:-1], report.outer_signature, leaf
            )

    @pytest.mark.parametrize("size", [0, 10, 140])
    def test_too_short(self, h100, size):
        with pytest.raises(ReportParseError, match="too short"):
            parse_attestation_report(
                base64.b64encode(b"\x00" * size).decode(), h100.certificate_b64
            )


class TestDeviceCertificates:
    def test_chain_anchors_to_the_device_root(self, device_certs):
        assert len(device_certs) == 5
        assert extract_hwmodel(device_certs) == HWMODEL
        assert extract_ueid(device_certs) == UEID
        assert check_cert_expiration(device_certs)[0] is True

    def test_validity_period_covers_both_ends(self):
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.primitives.hashes import SHA256
        from cryptography.x509.oid import NameOID

        key = ec.generate_private_key(ec.SECP256R1())
        now = datetime.datetime.now(datetime.timezone.utc)
        day = datetime.timedelta(days=1)

        def cert(not_before, not_after):
            name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "t")])
            return (
                x509.CertificateBuilder()
                .subject_name(name)
                .issuer_name(name)
                .public_key(key.public_key())
                .serial_number(1)
                .not_valid_before(not_before)
                .not_valid_after(not_after)
                .sign(key, SHA256())
            )

        current = cert(now - day, now + day)
        expired = cert(now - 2 * day, now - day)
        future = cert(now + day, now + 2 * day)
        assert check_cert_expiration([current]) == (True, current.not_valid_after_utc)
        assert check_cert_expiration([current, expired])[0] is False
        assert check_cert_expiration([current, future])[0] is False
        assert check_cert_expiration([]) == (False, None)

    def test_fwid_in_certificate_matches_the_report(self, device_certs, report):
        assert extract_fwid(device_certs[0], "HOPPER") == report.opaque_data.fwid

    def test_wrong_root_is_rejected(self, report):
        with pytest.raises(CertChainError):
            validate_cert_chain(report.cert_chain_pem, RIM_ROOT_CERT_PEM)

    def test_broken_chain_is_rejected(self, h100):
        certs = h100.chain_pem.split("-----END CERTIFICATE-----\n")
        without_intermediate = "-----END CERTIFICATE-----\n".join(certs[:2] + certs[3:])
        with pytest.raises(CertChainError):
            validate_cert_chain(without_intermediate, DEVICE_ROOT_CERT_PEM)

    def test_hwmodel_and_ueid_need_certificates(self):
        assert extract_hwmodel([]) is None and extract_ueid([]) is None


class TestRims:
    @pytest.mark.parametrize(
        "rim_id, version, active, first_index",
        [(DRIVER_RIM_ID, "610.57.04", 22, 7), (VBIOS_RIM_ID, "96.00.9F.00.02", 12, 0)],
    )
    def test_parse(self, rims, rim_id, version, active, first_index):
        rim = rims[rim_id]
        assert rim.rim_id == rim_id and rim.version == version
        assert rim.schema_validated and rim.manufacturer_id == "5703"
        assert len(rim.measurements) == 64
        active_ms = [m for m in rim.measurements if m.active]
        assert len(active_ms) == active and active_ms[0].index == first_index
        assert all(len(alt) == 48 for m in active_ms for alt in m.alternatives)
        assert len(rim.cert_chain_pems) == 4

    def test_signatures_verify(self, rims):
        for rim in rims.values():
            verify_rim_signature(rim)

    def test_signing_chains_anchor_to_the_rim_root(self, rims):
        for rim in rims.values():
            certs = validate_cert_chain(
                "\n".join(rim.cert_chain_pems), RIM_ROOT_CERT_PEM
            )
            assert len(certs) == 4

    def test_tampered_xml(self, h100):
        tampered = h100.rims[VBIOS_RIM_ID].replace(
            b"96.00.9F.00.02", b"96.00.9F.00.03", 1
        )
        rim = parse_rim_xml(tampered, VBIOS_RIM_ID)
        assert rim.version == "96.00.9F.00.03"
        with pytest.raises(RimError):
            verify_rim_signature(rim)

    def test_not_xml(self):
        with pytest.raises(RimError):
            parse_rim_xml(b"<html>503 Service Unavailable</html>", DRIVER_RIM_ID)


class TestMeasurements:
    def test_real_values_match(self, report, rims):
        result = compare_measurements(
            report.spdm_response.measurements,
            rims[DRIVER_RIM_ID].measurements,
            rims[VBIOS_RIM_ID].measurements,
            nvdec0_status=NVDEC0_DISABLED,
        )
        assert result.all_match
        # 22 + 12 active golden values, minus the NVDEC0 slot skipped on this GPU.
        assert (result.total_golden, result.matched) == (33, 33)
        assert result.skipped_indices == [NVDEC0_MEASUREMENT_INDEX + 1]
        assert result.mismatched_indices == []

    def test_nvdec0_enabled_compares_the_slot(self, report, rims):
        result = compare_measurements(
            report.spdm_response.measurements,
            rims[DRIVER_RIM_ID].measurements,
            rims[VBIOS_RIM_ID].measurements,
            nvdec0_status=NVDEC0_ENABLED,
        )
        assert result.skipped_indices == []
        assert result.total_golden == 34

    def test_mismatch_and_missing_runtime_block(self, report, rims):
        golden = copy.deepcopy(rims[DRIVER_RIM_ID].measurements)
        changed = next(m for m in golden if m.active)
        changed.alternatives = [b"\x11" * 48]
        runtime = [
            b for b in report.spdm_response.measurements if b.index != 1
        ]  # drop SPDM block 1
        result = compare_measurements(runtime, golden, rims[VBIOS_RIM_ID].measurements)
        assert not result.all_match
        # Driver golden values are checked before VBIOS ones.
        assert result.mismatched_indices == [changed.index + 1, 1]

    def test_any_alternative_matches(self, report, rims):
        golden = copy.deepcopy(rims[VBIOS_RIM_ID].measurements)
        first = next(m for m in golden if m.active)
        first.alternatives = [b"\x22" * 48] + first.alternatives
        result = compare_measurements(
            report.spdm_response.measurements, rims[DRIVER_RIM_ID].measurements, golden
        )
        assert result.all_match
