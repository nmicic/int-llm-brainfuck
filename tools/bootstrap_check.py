#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić
"""Verify the pinned models, reference corpus, and packed-F12 layout."""

from __future__ import annotations

import hashlib
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HEADER = struct.Struct("<4sIIIQQ32s")
CONFIG = struct.Struct("<16i")
INDEX = struct.Struct("<64sQQIIII")
RAW_INT64_TAG = 0xFFFFFFFF

ARTIFACTS = {
    "model/model-wide.mgw": (
        115_576,
        "466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb",
    ),
    "model/uniform-f12.mgw": (
        115_576,
        "742cbd6d0b750bf3d164a23d97390171e3fe545ee9d87a2b0e843d3d8d1ae9f4",
    ),
    "model/uniform-f12.mgwi": (
        29_944,
        "6f2e5e2e97840e65a4c9edc0a70f48cede5e02f15bd2a0dbe8285b5d9bf81e51",
    ),
    "tests/fixtures/uniform-f12-corrupt.mgwi": (
        29_944,
        "2058ea8e2383bbf795306ebeb2bde80c903945b837269446d6adb0591bd9c6a4",
    ),
    "tests/fixtures/uniform-f12-malformed.mgwi": (
        29_944,
        "7e5f3073c42dac6a16f54ce2099a9ce7644d406e72a64f60b7710b02195a801e",
    ),
    "tests/fixtures/uniform-f12-rng-mutated.mgwi": (
        29_944,
        "7e168a0b08c7c837399f396c47746b895c67590c0ed9c24302e640a9757aeb16",
    ),
    "reference/dump_main.c": (
        None,
        "7b7117d07f6e272883f8e49ef53ed205bdd944b9c876a70e12e224997d78def7",
    ),
    "reference/train_dump_main.c": (
        None,
        "709c7315d68e8cdd62d3d401705eeb9e10b569e4160c0079549f8ad333d2279f",
    ),
    "reference/bf_output_main.c": (
        None,
        "c9f7d8d9c420552acdfa35805ba547394f8dcf303745d169a80324f03cfa0f13",
    ),
    "reference/boundary_main.c": (
        None,
        "3a0f3188cfdf75ec68857ffb64ab80e207bb318c4643504e91b8ca50205a74f2",
    ),
    "reference/fp_math.h": (
        None,
        "21d6952213c1afcd1ad22e9b7a630cfdc619d10f7497978d00a2a9a0d9d95735",
    ),
    "reference/golden_transcript.txt": (
        None,
        "10dc40aae5c3bfd83fd959888c321fbc23e0ce853a088b092153fff65d70810f",
    ),
    "reference/host_main.c": (
        None,
        "6bab8bd2544d31b41891f150e6a308e3fc2d9fdd9d8bc6092b1ec7bf752d8d7e",
    ),
    "reference/microgpt_int.c": (
        None,
        "b25fc25ec2c7f0f6fd9511412f53d46473cc6a89e26d14af4d32b9ba8a0021d4",
    ),
    "reference/trace.txt": (
        None,
        "892e969f2c911afac7d5536b2d003a68d79aebcf3c65822515c2ff33c0775e37",
    ),
    "reference/vectors.txt": (
        None,
        "52777e6d677dbb134164c25e6a4b1ece607b60d614cace51adac241c2d57f028",
    ),
    "reference/weights.txt": (
        None,
        "352d79d3ee5a6ffed1f0fcf26acc8c31663b269d7e0b7a6d19ec842640785d66",
    ),
    "tools/mgw_precision.py": (
        None,
        "7ec7b014be24f96b0c67f0c5037dc59c62739a9e7aa33abd84df54433cddc8d6",
    ),
    "tools/mgwi_pack.py": (
        None,
        "d3474dd6c0bf1b8010e1c0fdfad4c0c79a682dee906b2e13f3b3a20d1078a947",
    ),
    "expected_output.txt": (
        None,
        "f5cf579805ab03d435e2deab875e188b6043010d0e0f33a9177dcb9cdd31500f",
    ),
    "reference/expected_corrupt_output.txt": (
        None,
        "b801fd06f1c1c1ed0faf05b8e49ce7402abe84c8ae78246247425315f176279f",
    ),
    "reference/expected_boundary0.bin": (
        33,
        "1bf78917b5a93d0952fed3c4e1475443a07eb217513a2984a67d52dd613c0d0e",
    ),
    "reference/expected_model_error.txt": (
        12,
        "8013fb3b3ad6005392eafa2f282c71f3288c36ac4d2e760a7de3ca2e3aab1e1a",
    ),
    "reference/expected_rng_mutated_output.txt": (
        423,
        "fc7aa3c58f9879a68f8d9926cf2302fda9f7f8aaeec91c2c607e25022b781f6a",
    ),
    "reference/expected_train_output.txt": (
        155_509,
        "f08ab58cf3c44bfca056b3504733c5993ce2b491c295b0d055feb202d4116823",
    ),
    "reference/training/first-forward.bfs": (
        457_360,
        "16b3dcffd41af4896bfdb7676c1214abd412dff0784fb6e59be9d20206776ed4",
    ),
    "reference/training/first-gradients.bfs": (
        457_360,
        "64cfdde80970ebf3682520847c2df741124f55d8c15db1e6de54738dbb1fe409",
    ),
    "reference/training/post-step-0001.bfs": (
        457_360,
        "ad94f09db41fd73e5b073f588decc1bfd60e1c2d405e6f632708db827f41471f",
    ),
    "reference/training/post-step-0020.bfs": (
        457_360,
        "e6e3d64c845473b06ba34942456c2c689f895e5ca269e2486583930706431ced",
    ),
    "tests/primitives/training_oracle.c": (
        None,
        "3d5ba74a6464dcc2d37b4bbb3c3ba91282d764bd28a0f7037b747a7e27e7d141",
    ),
    "reference/training/primitives-input.bin": (
        19_239,
        "f001ad417c4c93eca58a322f4d5931cf49b967e26a5967b0d8b472ec27ed701b",
    ),
    "reference/training/primitives-expected.bin": (
        18_656,
        "2f6145d4b81fd76d611df7ba74c195e489c1aab277882f856d6d8060eafe8779",
    ),
    "reference/training/primitives-manifest.txt": (
        474,
        "2173fac585e8c2601d63f88a53172e1bb4e179911935929da6db414e11e955c2",
    ),
}

EXPECTED_CONFIG = (32, 4, 4, 8, 1, 128, 27, 8, 0, 0, 0, 0, 0, 0, 0, 0)
EXPECTED_TENSORS = (
    ("wte", 864, 2, 27, 32, 12),
    ("wpe", 256, 2, 8, 32, 12),
    ("lm_head", 864, 2, 27, 32, 12),
    ("layers.0.attn_wq", 1024, 2, 32, 32, 12),
    ("layers.0.attn_wk", 1024, 2, 32, 32, 12),
    ("layers.0.attn_wv", 1024, 2, 32, 32, 12),
    ("layers.0.attn_wo", 1024, 2, 32, 32, 12),
    ("layers.0.mlp_fc1", 4096, 2, 128, 32, 12),
    ("layers.0.mlp_fc2", 4096, 2, 32, 128, 12),
    ("tokenizer.uchars", 26, 1, 26, 0, RAW_INT64_TAG),
    ("rng.state", 1, 1, 1, 0, RAW_INT64_TAG),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_artifacts(errors: list[str]) -> None:
    for relative, (expected_size, expected_hash) in ARTIFACTS.items():
        path = ROOT / relative
        if not path.is_file():
            errors.append(f"missing {relative}")
            continue
        if expected_size is not None and path.stat().st_size != expected_size:
            errors.append(
                f"{relative}: size {path.stat().st_size}, expected {expected_size}"
            )
        actual_hash = sha256(path)
        if actual_hash != expected_hash:
            errors.append(
                f"{relative}: SHA-256 {actual_hash}, expected {expected_hash}"
            )
        else:
            print(f"sha256={actual_hash}  {relative}")


def verify_mgwi(path: Path, errors: list[str]) -> None:
    if not path.is_file():
        return
    raw = path.read_bytes()
    if len(raw) < HEADER.size + CONFIG.size:
        errors.append(f"{path.relative_to(ROOT)}: truncated")
        return
    magic, version, endian, count, index_offset, data_offset, reserved = (
        HEADER.unpack_from(raw)
    )
    if (magic, version, endian, count) != (b"MGWI", 1, 0x01020304, 11):
        errors.append(f"{path.relative_to(ROOT)}: non-canonical header")
    if index_offset != 128 or data_offset != 1184 or any(reserved):
        errors.append(f"{path.relative_to(ROOT)}: non-canonical offsets/reserved")
    if CONFIG.unpack_from(raw, HEADER.size) != EXPECTED_CONFIG:
        errors.append(f"{path.relative_to(ROOT)}: config mismatch")

    cursor = data_offset
    for tensor_index, expected in enumerate(EXPECTED_TENSORS):
        offset = index_offset + tensor_index * INDEX.size
        if offset + INDEX.size > len(raw):
            errors.append(f"{path.relative_to(ROOT)}: truncated tensor index")
            return
        name_raw, elements, payload, ndims, shape0, shape1, tag = (
            INDEX.unpack_from(raw, offset)
        )
        try:
            name = name_raw.split(b"\0", 1)[0].decode("ascii")
        except UnicodeDecodeError:
            name = "<non-ASCII>"
        actual = (name, elements, ndims, shape0, shape1, tag)
        if actual != expected:
            errors.append(
                f"{path.relative_to(ROOT)}: tensor {tensor_index} "
                f"{actual!r}, expected {expected!r}"
            )
        if payload != cursor:
            errors.append(
                f"{path.relative_to(ROOT)}: tensor {name} offset "
                f"{payload}, expected {cursor}"
            )
        element_bytes = 8 if tag == RAW_INT64_TAG else 2
        cursor += elements * element_bytes
    if cursor != len(raw):
        errors.append(
            f"{path.relative_to(ROOT)}: payload ends at {cursor}, "
            f"file ends at {len(raw)}"
        )


def verify_roundtrip(
    packed_path: Path,
    wide_path: Path,
    errors: list[str],
) -> None:
    if not packed_path.is_file() or not wide_path.is_file():
        return
    packed = packed_path.read_bytes()
    wide = wide_path.read_bytes()
    if len(packed) < HEADER.size + CONFIG.size or len(wide) < HEADER.size + CONFIG.size:
        return
    packed_header = HEADER.unpack_from(packed)
    wide_header = HEADER.unpack_from(wide)
    expected_packed_header = (b"MGWI", 1, 0x01020304, 11, 128, 1184)
    expected_wide_header = (b"MGW\0", 1, 0x01020304, 11, 128, 1184)
    if packed_header[:6] != expected_packed_header or any(packed_header[6]):
        return
    if wide_header[:6] != expected_wide_header or any(wide_header[6]):
        errors.append("model/uniform-f12.mgw: non-canonical header")
        return
    if CONFIG.unpack_from(wide, HEADER.size) != EXPECTED_CONFIG:
        errors.append("model/uniform-f12.mgw: config mismatch")
        return
    if packed_header[4:6] != (128, 1184):
        return

    packed_cursor = packed_header[5]
    wide_cursor = wide_header[5]
    for tensor_index, expected in enumerate(EXPECTED_TENSORS):
        index_offset = 128 + tensor_index * INDEX.size
        packed_entry = INDEX.unpack_from(packed, index_offset)
        wide_entry = INDEX.unpack_from(wide, index_offset)
        packed_name = packed_entry[0].split(b"\0", 1)[0]
        wide_name = wide_entry[0].split(b"\0", 1)[0]
        name = expected[0].encode("ascii")
        elements = expected[1]
        tag = expected[5]
        if packed_name != name or wide_name != name:
            errors.append(f"round-trip tensor {tensor_index}: name mismatch")
            return
        if packed_entry[1] != elements or wide_entry[1] != elements:
            errors.append(f"round-trip tensor {expected[0]}: element mismatch")
            return
        if packed_entry[2] != packed_cursor or wide_entry[2] != wide_cursor:
            errors.append(f"round-trip tensor {expected[0]}: offset mismatch")
            return
        if (
            packed_entry[3:6] != wide_entry[3:6]
            or packed_entry[3:6] != expected[2:5]
            or packed_entry[6] != tag
            or wide_entry[6] != 0
        ):
            errors.append(f"round-trip tensor {expected[0]}: index mismatch")
            return

        if tag == RAW_INT64_TAG:
            payload_size = elements * 8
            if (
                packed[packed_cursor : packed_cursor + payload_size]
                != wide[wide_cursor : wide_cursor + payload_size]
            ):
                errors.append(
                    f"round-trip tensor {expected[0]}: raw payload mismatch"
                )
                return
            packed_cursor += payload_size
            wide_cursor += payload_size
            continue

        for element in range(elements):
            (code,) = struct.unpack_from(
                "<h",
                packed,
                packed_cursor + element * 2,
            )
            (wide_value,) = struct.unpack_from(
                "<q",
                wide,
                wide_cursor + element * 8,
            )
            if wide_value != code << (48 - tag):
                errors.append(
                    f"round-trip tensor {expected[0]} element {element}: "
                    "value mismatch"
                )
                return
        packed_cursor += elements * 2
        wide_cursor += elements * 8

    if packed_cursor != len(packed) or wide_cursor != len(wide):
        errors.append("packed-to-wide round-trip: trailing or missing bytes")
        return
    print("mgwi_roundtrip=PASS")


def verify_rng_mutation(errors: list[str]) -> None:
    canonical_path = ROOT / "model/uniform-f12.mgwi"
    mutated_path = ROOT / "tests/fixtures/uniform-f12-rng-mutated.mgwi"
    if not canonical_path.is_file() or not mutated_path.is_file():
        return
    canonical = canonical_path.read_bytes()
    mutated = mutated_path.read_bytes()
    differences = [
        index
        for index, pair in enumerate(zip(canonical, mutated, strict=False))
        if pair[0] != pair[1]
    ]
    if len(canonical) != len(mutated) or differences != [29_936]:
        errors.append(
            "rng-mutated fixture must differ only at rng.state byte 29936"
        )
        return
    if canonical[29_936] ^ mutated[29_936] != 1:
        errors.append("rng-mutated fixture must flip only the low RNG-state bit")
        return
    print("rng_mutation_scope=PASS")


def main() -> int:
    errors: list[str] = []
    verify_artifacts(errors)
    verify_mgwi(ROOT / "model/uniform-f12.mgwi", errors)
    verify_mgwi(
        ROOT / "tests/fixtures/uniform-f12-corrupt.mgwi",
        errors,
    )
    verify_mgwi(
        ROOT / "tests/fixtures/uniform-f12-rng-mutated.mgwi",
        errors,
    )
    verify_roundtrip(
        ROOT / "model/uniform-f12.mgwi",
        ROOT / "model/uniform-f12.mgw",
        errors,
    )
    verify_rng_mutation(errors)
    if errors:
        for error in errors:
            print(f"BOOTSTRAP_ERROR: {error}")
        print("BOOTSTRAP_RESULT=FAIL")
        return 1
    print("mgwi_layout=PASS")
    print("BOOTSTRAP_RESULT=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
