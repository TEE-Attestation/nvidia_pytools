# Copyright 2026 Hewlett Packard Enterprise Development LP.
# SPDX-License-Identifier: MIT
#
# Tests for nvidia_pytools.local.ocsp: every response is validated (signer
# authorisation, CertID, nonce, validity window) before its status is used.
# A synthetic CA with a delegated responder covers the rejection cases; the
# responses NVIDIA's responder gave for the fixture chains (see
# tests/data/README.md) cover the real format, replayed at their recording
# time with the recorded nonce.

import base64
import datetime
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.hashes import SHA1, SHA256, SHA384
from cryptography.x509 import ocsp
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

import nvidia_pytools.local.ocsp as ocsp_mod
from nvidia_pytools.local.certs import validate_cert_chain
from nvidia_pytools.local.constants import DEVICE_ROOT_CERT_PEM, RIM_ROOT_CERT_PEM
from nvidia_pytools.local.ocsp import (
    OcspError,
    check_cert_chain_ocsp,
    check_single_cert_ocsp,
)
from nvidia_pytools.local.rim import parse_rim_xml

OCSP_DIR = Path(__file__).parent / "data" / "h100_nvl" / "ocsp"
NOW = datetime.datetime(2026, 6, 1, 12, 0, tzinfo=datetime.timezone.utc)
DAY = datetime.timedelta(days=1)


# --------------------------------------------------------------------------- #
# Synthetic CA and responder
# --------------------------------------------------------------------------- #
def _name(cn):
    return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])


def _cert(
    subject,
    issuer_name,
    key,
    issuer_key,
    *,
    ca=False,
    eku=None,
    not_before=None,
    not_after=None,
):
    builder = (
        x509.CertificateBuilder()
        .subject_name(_name(subject))
        .issuer_name(_name(issuer_name))
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(not_before or NOW - 30 * DAY)
        .not_valid_after(not_after or NOW + 365 * DAY)
        .add_extension(x509.BasicConstraints(ca=ca, path_length=None), critical=True)
    )
    if eku:
        builder = builder.add_extension(x509.ExtendedKeyUsage(eku), critical=False)
    return builder.sign(issuer_key, SHA384())


class Pki:
    """root -> intermediate -> leaf, with an OCSP responder delegated by each CA."""

    def __init__(self):
        self.root_key = ec.generate_private_key(ec.SECP384R1())
        self.int_key = ec.generate_private_key(ec.SECP384R1())
        self.leaf_key = ec.generate_private_key(ec.SECP384R1())
        self.root = _cert(
            "Test Root", "Test Root", self.root_key, self.root_key, ca=True
        )
        self.intermediate = _cert(
            "Test ICA", "Test Root", self.int_key, self.root_key, ca=True
        )
        self.leaf = _cert("Test Leaf", "Test ICA", self.leaf_key, self.int_key)
        self.chain = [self.leaf, self.intermediate, self.root]
        self.responder_keys = {}
        self.responders = {}
        for ca_cert, ca_key in (
            (self.intermediate, self.int_key),
            (self.root, self.root_key),
        ):
            key = ec.generate_private_key(ec.SECP384R1())
            self.responder_keys[ca_cert] = key
            self.responders[ca_cert] = _cert(
                f"OCSP for {ca_cert.subject.rfc4514_string()}",
                ca_cert.subject.rfc4514_string().split("=", 1)[1],
                key,
                ca_key,
                eku=[ExtendedKeyUsageOID.OCSP_SIGNING],
            )

    def respond(
        self,
        subject,
        issuer,
        nonce,
        *,
        status=ocsp.OCSPCertStatus.GOOD,
        reason=None,
        this_update=None,
        next_update=None,
        signer=None,
        signer_key=None,
        embed=True,
        echo_nonce=True,
        for_cert=None,
    ):
        """A DER OCSP response for (subject, issuer); defaults to a valid GOOD."""
        if signer is None:
            signer = self.responders[issuer]
            signer_key = self.responder_keys[issuer]
        builder = ocsp.OCSPResponseBuilder().add_response(
            cert=for_cert or subject,
            issuer=issuer,
            algorithm=SHA1(),
            cert_status=status,
            this_update=this_update or NOW - datetime.timedelta(hours=1),
            next_update=next_update or NOW + DAY,
            revocation_time=(
                NOW - DAY if status == ocsp.OCSPCertStatus.REVOKED else None
            ),
            revocation_reason=reason,
        )
        builder = builder.responder_id(ocsp.OCSPResponderEncoding.HASH, signer)
        if embed:
            builder = builder.certificates([signer])
        if echo_nonce:
            builder = builder.add_extension(x509.OCSPNonce(nonce), critical=False)
        return builder.sign(signer_key, SHA256()).public_bytes(
            serialization.Encoding.DER
        )


@pytest.fixture(scope="module")
def pki():
    return Pki()


@pytest.fixture
def responder(monkeypatch):
    """Routes requests.post to a table of DER responses keyed by subject serial.

    Fixes the request nonce and the clock so responses can be prepared ahead.
    """
    table = {}
    log = []
    nonce = b"\x5a" * 16
    monkeypatch.setattr(ocsp_mod, "_new_nonce", lambda: nonce)
    monkeypatch.setattr(ocsp_mod, "_now", lambda: NOW)

    def fake_post(url, data, headers, timeout):
        request = ocsp.load_der_ocsp_request(data)
        log.append((url, request.serial_number))
        entry = table.get(request.serial_number)
        if entry is None:
            return SimpleNamespace(status_code=404, content=b"")
        if isinstance(entry, Exception):
            raise entry
        status, body = entry
        return SimpleNamespace(status_code=status, content=body)

    monkeypatch.setattr(ocsp_mod.requests, "post", fake_post)
    return SimpleNamespace(table=table, log=log, nonce=nonce)


# --------------------------------------------------------------------------- #
# Single-certificate validation
# --------------------------------------------------------------------------- #
class TestSingleCert:
    def check(self, pki):
        return check_single_cert_ocsp(pki.leaf, pki.intermediate, "https://ocsp.test")

    def test_good_response_from_a_delegated_responder(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(pki.leaf, pki.intermediate, responder.nonce),
        )
        result = self.check(pki)
        assert (result.status, result.response_valid, result.nonce_matches) == (
            "good",
            True,
            True,
        )
        assert result.revocation_reason is None
        assert responder.log == [("https://ocsp.test", pki.leaf.serial_number)]

    def test_good_response_signed_by_the_issuer_itself(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(
                pki.leaf,
                pki.intermediate,
                responder.nonce,
                signer=pki.intermediate,
                signer_key=pki.int_key,
                embed=False,
            ),
        )
        assert self.check(pki).status == "good"

    def test_revoked(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(
                pki.leaf,
                pki.intermediate,
                responder.nonce,
                status=ocsp.OCSPCertStatus.REVOKED,
                reason=x509.ReasonFlags.key_compromise,
            ),
        )
        result = self.check(pki)
        assert (result.status, result.response_valid) == ("revoked", True)
        assert result.revocation_reason == "key_compromise"

    def test_unknown_status(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(
                pki.leaf,
                pki.intermediate,
                responder.nonce,
                status=ocsp.OCSPCertStatus.UNKNOWN,
            ),
        )
        result = self.check(pki)
        assert (result.status, result.response_valid) == ("unknown", True)

    def test_signed_by_a_key_the_issuer_did_not_delegate(self, pki, responder):
        rogue_key = ec.generate_private_key(ec.SECP384R1())
        rogue = _cert(
            "Rogue responder",
            "Test ICA",
            rogue_key,
            rogue_key,
            eku=[ExtendedKeyUsageOID.OCSP_SIGNING],
        )
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(
                pki.leaf,
                pki.intermediate,
                responder.nonce,
                signer=rogue,
                signer_key=rogue_key,
            ),
        )
        with pytest.raises(
            OcspError, match="not signed by the issuer or a responder it delegated to"
        ):
            self.check(pki)

    def test_responder_without_ocsp_signing_eku(self, pki, responder):
        key = ec.generate_private_key(ec.SECP384R1())
        plain = _cert(
            "Not a responder", "Test ICA", key, pki.int_key
        )  # issued by the CA, no EKU
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(
                pki.leaf,
                pki.intermediate,
                responder.nonce,
                signer=plain,
                signer_key=key,
            ),
        )
        with pytest.raises(OcspError, match="not signed by the issuer"):
            self.check(pki)

    def test_responder_delegated_by_another_ca(self, pki, responder):
        # The root's responder is legitimate for the root's certificates, not
        # for the intermediate's.
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(
                pki.leaf,
                pki.intermediate,
                responder.nonce,
                signer=pki.responders[pki.root],
                signer_key=pki.responder_keys[pki.root],
            ),
        )
        with pytest.raises(OcspError, match="not signed by the issuer"):
            self.check(pki)

    def test_expired_responder_certificate(self, pki, responder):
        key = ec.generate_private_key(ec.SECP384R1())
        old = _cert(
            "Old responder",
            "Test ICA",
            key,
            pki.int_key,
            eku=[ExtendedKeyUsageOID.OCSP_SIGNING],
            not_before=NOW - 400 * DAY,
            not_after=NOW - DAY,
        )
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(
                pki.leaf, pki.intermediate, responder.nonce, signer=old, signer_key=key
            ),
        )
        with pytest.raises(OcspError, match="not signed by the issuer"):
            self.check(pki)

    def test_delegated_responder_not_embedded(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(pki.leaf, pki.intermediate, responder.nonce, embed=False),
        )
        with pytest.raises(OcspError, match="not signed by the issuer"):
            self.check(pki)

    def test_tampered_signature(self, pki, responder):
        der = pki.respond(pki.leaf, pki.intermediate, responder.nonce)
        parsed = ocsp.load_der_ocsp_response(der)
        offset = der.find(parsed.signature) + len(parsed.signature) // 2
        tampered = bytearray(der)
        tampered[offset] ^= 0x01
        responder.table[pki.leaf.serial_number] = (200, bytes(tampered))
        with pytest.raises(OcspError, match="not signed by the issuer"):
            self.check(pki)

    def test_tampered_signed_content(self, pki, responder):
        # Flip a byte inside tbsResponseData (the signed part) and leave the
        # signature and the responder certificate intact.
        der = pki.respond(pki.leaf, pki.intermediate, responder.nonce)
        parsed = ocsp.load_der_ocsp_response(der)
        offset = (
            der.find(parsed.tbs_response_bytes) + len(parsed.tbs_response_bytes) - 1
        )
        tampered = bytearray(der)
        tampered[offset] ^= 0x01
        responder.table[pki.leaf.serial_number] = (200, bytes(tampered))
        with pytest.raises(OcspError, match="not signed by the issuer|Malformed"):
            self.check(pki)

    def test_unknown_signature_algorithm_is_an_ocsp_error(self, pki, responder):
        # cryptography raises UnsupportedAlgorithm from the accessor; that must
        # surface as OcspError, not escape the verifier.
        der = pki.respond(pki.leaf, pki.intermediate, responder.nonce)
        ecdsa_sha256 = bytes.fromhex("06082a8648ce3d040302")
        assert der.count(ecdsa_sha256) >= 1
        bogus = der.replace(ecdsa_sha256, bytes.fromhex("06082a8648ce3d040309"), 1)
        responder.table[pki.leaf.serial_number] = (200, bogus)
        with pytest.raises(
            OcspError, match="Malformed OCSP response: UnsupportedAlgorithm"
        ):
            self.check(pki)

    def test_response_about_another_certificate(self, pki, responder):
        # A valid GOOD answer for the intermediate must not count for the leaf.
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(
                pki.intermediate,
                pki.intermediate,
                responder.nonce,
                for_cert=pki.intermediate,
            ),
        )
        with pytest.raises(OcspError, match="different certificate"):
            self.check(pki)

    def test_missing_nonce(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(pki.leaf, pki.intermediate, responder.nonce, echo_nonce=False),
        )
        with pytest.raises(OcspError, match="does not echo the request nonce"):
            self.check(pki)

    def test_wrong_nonce(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(pki.leaf, pki.intermediate, b"\x00" * 16),
        )
        with pytest.raises(OcspError, match="nonce does not match"):
            self.check(pki)

    def test_expired_response(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(
                pki.leaf,
                pki.intermediate,
                responder.nonce,
                this_update=NOW - 3 * DAY,
                next_update=NOW - DAY,
            ),
        )
        with pytest.raises(OcspError, match="has expired"):
            self.check(pki)

    def test_response_from_the_future(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(
                pki.leaf,
                pki.intermediate,
                responder.nonce,
                this_update=NOW + DAY,
                next_update=NOW + 2 * DAY,
            ),
        )
        with pytest.raises(OcspError, match="not yet valid"):
            self.check(pki)

    def test_clock_skew_tolerance(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(
                pki.leaf,
                pki.intermediate,
                responder.nonce,
                this_update=NOW + datetime.timedelta(minutes=2),
                next_update=NOW + DAY,
            ),
        )
        assert self.check(pki).status == "good"

    @pytest.mark.parametrize(
        "unsuccessful",
        [ocsp.OCSPResponseStatus.TRY_LATER, ocsp.OCSPResponseStatus.UNAUTHORIZED],
    )
    def test_unsuccessful_response_status(self, pki, responder, unsuccessful):
        der = ocsp.OCSPResponseBuilder.build_unsuccessful(unsuccessful).public_bytes(
            serialization.Encoding.DER
        )
        responder.table[pki.leaf.serial_number] = (200, der)
        with pytest.raises(
            OcspError, match=f"OCSP response status: {unsuccessful.name}"
        ):
            self.check(pki)

    def test_http_error(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (503, b"")
        with pytest.raises(OcspError, match="HTTP 503"):
            self.check(pki)

    def test_garbage_body(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (200, b"<html>")
        with pytest.raises(OcspError, match="Failed to parse"):
            self.check(pki)

    def test_transport_failure(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            ocsp_mod.requests.exceptions.ConnectionError("refused")
        )
        with pytest.raises(OcspError, match="HTTP request failed"):
            self.check(pki)


# --------------------------------------------------------------------------- #
# Chain aggregation
# --------------------------------------------------------------------------- #
class TestChain:
    def test_all_good(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(pki.leaf, pki.intermediate, responder.nonce),
        )
        responder.table[pki.intermediate.serial_number] = (
            200,
            pki.respond(pki.intermediate, pki.root, responder.nonce),
        )
        result = check_cert_chain_ocsp(pki.chain, "https://ocsp.test", skip_leaf=False)
        assert result.all_good and result.worst_status == "good"
        assert [r.status for r in result.results] == ["good", "good"]
        assert [serial for _, serial in responder.log] == [
            pki.leaf.serial_number,
            pki.intermediate.serial_number,
        ]

    def test_skip_leaf(self, pki, responder):
        responder.table[pki.intermediate.serial_number] = (
            200,
            pki.respond(pki.intermediate, pki.root, responder.nonce),
        )
        result = check_cert_chain_ocsp(pki.chain, "https://ocsp.test", skip_leaf=True)
        assert result.all_good and len(result.results) == 1

    def test_invalid_response_is_unknown_not_good(self, pki, responder):
        responder.table[pki.leaf.serial_number] = (
            200,
            pki.respond(pki.leaf, pki.intermediate, b"\x00" * 16),  # wrong nonce
        )
        responder.table[pki.intermediate.serial_number] = (
            200,
            pki.respond(pki.intermediate, pki.root, responder.nonce),
        )
        result = check_cert_chain_ocsp(pki.chain, "https://ocsp.test", skip_leaf=False)
        assert not result.all_good and result.worst_status == "unknown"
        assert (result.results[0].status, result.results[0].response_valid) == (
            "unknown",
            False,
        )
        assert result.results[0].nonce_matches is False

    def test_revoked_outranks_unknown(self, pki, responder):
        responder.table[pki.intermediate.serial_number] = (
            200,
            pki.respond(
                pki.intermediate,
                pki.root,
                responder.nonce,
                status=ocsp.OCSPCertStatus.REVOKED,
                reason=x509.ReasonFlags.ca_compromise,
            ),
        )
        result = check_cert_chain_ocsp(pki.chain, "https://ocsp.test", skip_leaf=False)
        assert not result.all_good and result.worst_status == "revoked"
        assert [r.status for r in result.results] == ["unknown", "revoked"]

    def test_unreachable_responder(self, pki, responder):
        err = ocsp_mod.requests.exceptions.ConnectionError("down")
        responder.table[pki.leaf.serial_number] = err
        responder.table[pki.intermediate.serial_number] = err
        result = check_cert_chain_ocsp(pki.chain, "https://ocsp.test", skip_leaf=False)
        assert not result.all_good and result.worst_status == "unknown"
        assert all(not r.response_valid for r in result.results)

    def test_nothing_to_check_is_not_good(self, pki, responder):
        # A two-certificate chain with the leaf skipped checks nothing at all.
        result = check_cert_chain_ocsp(
            [pki.leaf, pki.intermediate], "https://ocsp.test"
        )
        assert result.results == [] and not result.all_good
        assert responder.log == []


# --------------------------------------------------------------------------- #
# NVIDIA's responder, replayed
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def recorded():
    return json.loads((OCSP_DIR / "responses.json").read_text())


@pytest.fixture
def nvidia_responder(recorded, monkeypatch):
    """Replays the recorded NVIDIA responses at the time they were recorded."""
    nonce = bytes.fromhex(recorded["nonce"])
    recorded_at = datetime.datetime.fromisoformat(recorded["recorded_at"])
    monkeypatch.setattr(ocsp_mod, "_new_nonce", lambda: nonce)
    monkeypatch.setattr(ocsp_mod, "_now", lambda: recorded_at)
    log = []

    def fake_post(url, data, headers, timeout):
        request = ocsp.load_der_ocsp_request(data)
        log.append(url)
        body = recorded["responses"].get(f"{request.serial_number:x}")
        if body is None:
            return SimpleNamespace(status_code=404, content=b"")
        return SimpleNamespace(status_code=200, content=base64.b64decode(body))

    monkeypatch.setattr(ocsp_mod.requests, "post", fake_post)
    return SimpleNamespace(log=log, recorded_at=recorded_at)


class TestNvidiaResponder:
    def test_device_chain(self, h100, nvidia_responder):
        certs = validate_cert_chain(h100.chain_pem, DEVICE_ROOT_CERT_PEM)
        result = check_cert_chain_ocsp(certs, skip_leaf=True)
        assert result.all_good and result.worst_status == "good"
        assert len(result.results) == 3
        assert all(r.response_valid and r.nonce_matches for r in result.results)
        assert nvidia_responder.log == [ocsp_mod.OCSP_BASE_URL] * 3

    @pytest.mark.parametrize(
        "rim_id",
        ["NV_GPU_DRIVER_GH100_610.57.04", "NV_GPU_VBIOS_1010_0210_886_96009F0002"],
    )
    def test_rim_signing_chains(self, h100, nvidia_responder, rim_id):
        rim = parse_rim_xml(h100.rims[rim_id], rim_id)
        certs = validate_cert_chain("\n".join(rim.cert_chain_pems), RIM_ROOT_CERT_PEM)
        result = check_cert_chain_ocsp(certs, skip_leaf=False)
        assert result.all_good and len(result.results) == 3

    def test_recorded_responses_are_delegated_and_signed(self, h100, recorded):
        # What the validation relies on: a responder certificate issued by the
        # subject's issuer, with the OCSPSigning EKU, signing the response.
        certs = validate_cert_chain(h100.chain_pem, DEVICE_ROOT_CERT_PEM)
        for subject, issuer in zip(certs[1:-1], certs[2:]):
            response = ocsp.load_der_ocsp_response(
                base64.b64decode(recorded["responses"][f"{subject.serial_number:x}"])
            )
            (responder_cert,) = response.certificates
            assert responder_cert.issuer == issuer.subject
            eku = responder_cert.extensions.get_extension_for_class(
                x509.ExtendedKeyUsage
            ).value
            assert ExtendedKeyUsageOID.OCSP_SIGNING in eku
            assert ocsp_mod._signature_valid(
                responder_cert.public_key(),
                response.signature,
                response.tbs_response_bytes,
                response.signature_hash_algorithm,
            )
            assert not ocsp_mod._signature_valid(
                issuer.public_key(),
                response.signature,
                response.tbs_response_bytes,
                response.signature_hash_algorithm,
            )

    def test_recorded_responses_expire(self, h100, nvidia_responder, monkeypatch):
        monkeypatch.setattr(
            ocsp_mod, "_now", lambda: nvidia_responder.recorded_at + 2 * DAY
        )
        certs = validate_cert_chain(h100.chain_pem, DEVICE_ROOT_CERT_PEM)
        result = check_cert_chain_ocsp(certs, skip_leaf=True)
        assert not result.all_good and result.worst_status == "unknown"
