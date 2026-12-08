# Test fixtures

## `h100_nvl/`

Real attestation evidence from an NVIDIA H100 NVL in confidential-computing
(production) mode, captured on 2026-12-02 inside the CVM that owned the GPU.
The evidence was read from the driver with the two NVML calls NVIDIA's own
attestation SDK uses, `nvmlDeviceGetConfComputeGpuCertificate` (the PEM
chain) and `nvmlDeviceGetConfComputeGpuAttestationReport` with a fresh 32-byte
nonce (the SPDM report), through `nvidia-ml-py` 13.615.71, and wrapped in the
envelope `tas_agent` sends. The collateral was fetched the same day from
NVIDIA's RIM service, NRAS (`/v4/attest/gpu` with the same nonce and evidence)
and the NRAS JWKS endpoint.

| File | Purpose |
|---|---|
| `envelope.b64` | The per-GPU evidence envelope exactly as `tas_agent` sends it to TAS: base64 of `{"arch": "HOPPER", "certificate": <base64 PEM chain>, "evidence": <base64 SPDM attestation report>, "nonce": <64 hex>}` |
| `nonce.txt` | The nonce the report was generated for |
| `rims/NV_GPU_DRIVER_GH100_610.57.04.xml` | Driver RIM (signed SWID) from NVIDIA's RIM service, unmodified |
| `rims/NV_GPU_VBIOS_1010_0210_886_96009F0002.xml` | VBIOS RIM, unmodified |
| `nras/response.json` | NRAS v4 response for this evidence and nonce: `[["JWT", <overall EAT>], {"GPU-0": <detached EAT>}]` |
| `nras/jwks.json` | The NRAS JWKS entry that signed those tokens (trimmed from the full key set) |
| `ocsp/responses.json` | NVIDIA's OCSP responses (DER, base64) for every certificate the local verifier checks: the device chain with the leaf skipped and both RIM signing chains, keyed by certificate serial. All were requested with the same nonce (`nonce`, the first 16 bytes of the attestation nonce) at `recorded_at`, so the tests replay them with that nonce and clock. Each is signed by a delegated responder certificate issued by the subject's issuer; the responses are valid for 24 hours and the responder certificates until 2028/2029. |
| `capture.json` | Capture metadata, including the verification results at capture time |

Facts the tests pin (all read from the files above):

- GPU: `hwmodel` `GH100 A01 GSP BROM` (device chain) / `GH100` (NRAS claim),
  driver `610.57.04`, VBIOS `96.00.9F.00.02`, project `1010`, project SKU
  `0210`, chip SKU `886`, NVDEC0 disabled (`0x55`), 5-certificate device chain
  anchored to the NVIDIA Device Identity CA, 4129-byte report with a 96-byte
  P-384 signature and 64 measurement blocks.
- RIMs: 64 golden measurements each (22 active in the driver RIM, 12 in the
  VBIOS RIM), manufacturer `5703`, 4-certificate signing chains anchored to the
  NVIDIA RIM root. The device certificates never expire; the RIM signing
  chains expire 2028-01-07 (VBIOS) and 2028-07-28 (driver), which only affects
  the soft `x-nvidia-cert-status` claim, not the verdict.
- NRAS: overall result `true`, `measres` `success`, `secboot` `true`,
  `dbgstat` `disabled`. The tokens carry `exp`, which the verifier does not
  enforce, so the saved response stays verifiable.

Both verification paths pass against this fixture with nvidia_pytools 1.0.0
(see `capture.json`). The tests never reach the network: the NRAS, RIM and
OCSP fetches are replaced by these files.

To refresh (new driver/VBIOS, or a Blackwell fixture): inside a CC guest, read
the certificate chain and a report for a fresh nonce through NVML as above,
build the envelope, then fetch the two RIMs whose IDs
`nvidia_pytools.get_collateral_refs` derives from it, post the same evidence
and nonce to NRAS, save the response and the signing key from the JWKS, ask
`https://ocsp.ndis.nvidia.com` about each certificate pair with one fixed
nonce (`check_single_cert_ocsp` shows the request), and replace the directory.
