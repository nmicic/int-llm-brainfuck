# Model fixtures

`uniform-f12-corrupt.mgwi` is layout-valid and changes one weight payload.
It must traverse the complete inference path and produce the pinned negative
raw-logit hash.

`uniform-f12-malformed.mgwi` changes only `config.hidden_dim` from 32 to 31.
The Brainfuck loader must reject it with `MODEL_ERROR` before inference. It is
generated deterministically by `tools/make_fixtures.py` and pinned as:

```text
bytes: 29944
sha256: 7e5f3073c42dac6a16f54ce2099a9ce7644d406e72a64f60b7710b02195a801e
```

`uniform-f12-rng-mutated.mgwi` flips only the least-significant bit of the
raw `rng.state` payload at offset 29,936. It preserves the complete model and
layout while requiring a different runtime-generated sample stream:

```text
bytes: 29944
sha256: 7e168a0b08c7c837399f396c47746b895c67590c0ed9c24302e640a9757aeb16
```

Its expected transcript is derived by `tools/make_hardening_fixture.py` from
the C oracle and pinned at `reference/expected_rng_mutated_output.txt`.
