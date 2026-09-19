# Model artifacts

Phase 1 reads `uniform-f12.mgwi` directly from binary stdin. It is the packed
representation of `uniform-f12.mgw`; unpacking every signed-int16 F12 code to
Q16.48 (`code << 36`) recreates the rounded-wide checkpoint byte-for-byte.

## Files

| File | Container | Weight payload | Bytes | SHA-256 |
|---|---|---|---:|---|
| `model-wide.mgw` | MGW v1 | signed-int64 Q16.48 | 115,576 | `466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb` |
| `uniform-f12.mgw` | MGW v1 | F12-grid values in signed-int64 Q16.48 words | 115,576 | `742cbd6d0b750bf3d164a23d97390171e3fe545ee9d87a2b0e843d3d8d1ae9f4` |
| `uniform-f12.mgwi` | MGWI v1 | signed-int16 F12 codes | 29,944 | `6f2e5e2e97840e65a4c9edc0a70f48cede5e02f15bd2a0dbe8285b5d9bf81e51` |

MGWI retains the 64-byte header, 64-byte config, and 96-byte tensor-index
entries. Its magic is `MGWI`. Nine weight tensors have tag 12 and two-byte
payload elements. `tokenizer.uchars` and `rng.state` have tag `0xffffffff`
and retain their eight-byte raw-int64 elements.

The canonical image contains:

- hidden size 32, four heads, head size 8;
- one transformer layer and intermediate size 128;
- vocabulary size 27 and block size 8;
- 11 tensors: nine weights, the 26-character tokenizer, and RNG state;
- 14,272 F12 weight codes and 27 raw-int64 metadata elements.

`tools/mgwi_pack.py` is the format oracle. It can unpack the MGWI image to a
wide MGW file for independent comparison; it is not part of the Brainfuck
runtime.

Phase 2 keeps trainable values in wide Q16.48. It serializes the canonical
wide MGW v1 checkpoint and separately rounds weights to F12 while writing a
second MGW v1 int64 checkpoint. Packing that exported F12 MGW as MGWI is a
lossless storage transformation outside the training arithmetic.
