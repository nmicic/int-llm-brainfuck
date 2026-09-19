# Reference corpus

These files define observable behavior and staged differential tests. They
are reference material, not runtime dependencies of `microgpt.bf`.

| File | Role |
|---|---|
| `bfi_ref.py` | Independent BF8 interpreter; simple by default, generic run/transfer peepholes with `--opt` for long differential lanes |
| `microgpt_int.c` | Integer MicroGPT model, inference, training, model I/O, sampler |
| `fp_math.h` | Exact Q16.48 arithmetic and xorshift64 semantics |
| `host_main.c` | Wide/packed/corrupt inference gate and FNV-1a observers |
| `bf_output_main.c` | Exact Brainfuck-format transcript oracle for arbitrary MGWI inputs |
| `boundary_main.c` | One-sample zero-RNG oracle for the eight-position generation boundary |
| `dump_main.c` | Generator for arithmetic vectors, decoded weights, and stage traces |
| `train_dump_main.c` | Stop-after C driver for deterministic Phase 2 BFS2 state snapshots |
| `vectors.txt` | Fixed-point and RNG primitive cases |
| `weights.txt` | Decoded canonical model values |
| `trace.txt` | Full 20-sample stage-by-stage trace |
| `golden_transcript.txt` | Wide, packed, corrupt hashes and canonical names |
| `expected_corrupt_output.txt` | Required Brainfuck negative-control stdout |
| `expected_boundary0.bin` | Compact sample/logit hash, step, and name record for the position-seven/exhaustion gate |
| `expected_model_error.txt` | Required final-artifact output for malformed MGWI layout |
| `expected_rng_mutated_output.txt` | RNG-state hardening transcript derived from the C oracle |
| `expected_train_output.txt` | Complete 5,000-step C training and sample transcript |
| `training/` | BFS2 first-forward, first-gradient, first-Adam, and 20-step oracle snapshots |
| `phase1-verification-results.log` | Auditable full-gate outcomes; a run is complete only when its final status is `BF_VERIFY=PASS` |
| `phase2-verification-results.log` | Auditable completed Brainfuck training-stage outcomes, including the final 5,000-step gate |

The corpus was copied from the `int-llm-sql` reference lane at commit
`6353817f5cdaa295cb7a8d2cc89eb4b0d4992e5d`. Its model arithmetic is pinned
to `int-llm` commit
`0b4b6d04eb3e9e969d125804a154309eed3be9de`.

The first implementation gates should consume compact binary fixtures derived
from these text files. Fixture conversion is allowed; computing expected
answers in the Brainfuck source generator is not. Every converted fixture
must carry the source file hash and a deterministic round-trip check.

The boundary diagnostic deliberately starts the RNG at zero because that
deterministically produces eight characters; its runtime logit hash verifies
all eight positions instead of treating the forced name alone as proof.

Phase 1's RMS mean uses five arithmetic right shifts. This is exact for the
reachable nonnegative sum-of-squares domain; SPEC section 6 explicitly
records why that is the oracle's single truncating division by 32 rather than
an arithmetic reassociation.

`bfi_ref.py --opt PROGRAM` changes only interpreter execution strategy. Both
its simple and optimized modes run the complete machine-semantic suite before
the optimized mode is used for the 23-operation primitive cross-check.

## Phase 2 oracle bootstrap

Run the complete reproducibility gate with:

```sh
make phase2-oracle-bootstrap
```

It verifies `input.txt` as the 228,145-byte pinned names dataset with SHA-256
`0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d`,
copied from makemore commit
`988aa59e4d8fefa526d06f3b453ad116258398d4`. It then checks that the ordinary
5,000-step C oracle exactly reproduces the
155,509-byte `expected_train_output.txt` and 115,576-byte
`model/model-wide.mgw`. It also deterministically regenerates and compares the
four BFS2 snapshots and the 583-record training-primitive corpus documented in
`training/README.md`, and exercises the strict BFT1 splitter. A complete run
emits `PHASE2_ORACLE_BOOTSTRAP=PASS`.

Fixture maintainers may regenerate the two binary corpora explicitly:

```sh
make regen-training-fixtures
make regen-training-primitive-fixtures
```

The pinned snapshot SHA-256 values are
`16b3dcffd41af4896bfdb7676c1214abd412dff0784fb6e59be9d20206776ed4`,
`64cfdde80970ebf3682520847c2df741124f55d8c15db1e6de54738dbb1fe409`,
`ad94f09db41fd73e5b073f588decc1bfd60e1c2d405e6f632708db827f41471f`,
and `e6e3d64c845473b06ba34942456c2c689f895e5ca269e2486583930706431ced`.
The primitive input, output, and manifest SHA-256 values are respectively
`f001ad417c4c93eca58a322f4d5931cf49b967e26a5967b0d8b472ec27ed701b`,
`2f6145d4b81fd76d611df7ba74c195e489c1aab277882f856d6d8060eafe8779`,
and `2173fac585e8c2601d63f88a53172e1bb4e179911935929da6db414e11e955c2`.
