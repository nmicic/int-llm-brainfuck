# Phase 2 training oracle snapshots

These fixtures pin the ordinary wide-Q16.48 C trainer at the first forward,
first backward, first Adam update, and post-step 20 boundaries. Regenerate and
check them with:

```sh
make regen-training-fixtures
make check-training-fixtures
```

`reference/train_dump_main.c` accepts `--stop-after N`, but the cosine schedule
field and computation always retain denominator 5,000. The post-step-0001
fixture is both the first post-Adam state and the required `stop_after=1`
snapshot.

## BFS2 little-endian schema

Every file is exactly 457,360 bytes. Its 80-byte header is:

| Offset | Type | Meaning |
|---:|---|---|
| 0 | 4 bytes | ASCII `BFS2` |
| 4 | `u32` | version 1 |
| 8 | `u32` | stage: 1 forward, 2 gradients, 3 post-step |
| 12 | `u32` | completed steps |
| 16 | `u32` | current sequence length |
| 20 | `u32` | tensor count, 9 |
| 24 | `u32` | parameter count, 14,272 |
| 28 | `u32` | array-record count, 36 |
| 32 | `i64` | current raw Q16.48 loss |
| 40 | `u64` | xorshift64 state |
| 48 | `i64` | raw Q16.48 beta1 power |
| 56 | `i64` | raw Q16.48 beta2 power |
| 64 | `i64` | raw Q16.48 learning rate; zero before update |
| 72 | `u32` | schedule denominator, 5,000 |
| 76 | `u32` | zero reserved field |

Each following record has `tensor_index:u32`, `array_kind:u32`, and
`element_count:u64`, followed by exactly that many raw signed-Q16.48 `i64`
words. For each tensor, kinds appear in parameter, gradient, Adam-m, Adam-v
order. Tensor order and counts are:

```text
wte 864
wpe 256
lm_head 864
layers.0.attn_wq 1024
layers.0.attn_wk 1024
layers.0.attn_wv 1024
layers.0.attn_wo 1024
layers.0.mlp_fc1 4096
layers.0.mlp_fc2 4096
```

## Pins

| Fixture | Boundary | Loss raw | SHA-256 |
|---|---|---:|---|
| `first-forward.bfs` | before backward | 917212313132735 | `16b3dcffd41af4896bfdb7676c1214abd412dff0784fb6e59be9d20206776ed4` |
| `first-gradients.bfs` | after backward, before Adam | 917212313132735 | `64cfdde80970ebf3682520847c2df741124f55d8c15db1e6de54738dbb1fe409` |
| `post-step-0001.bfs` | after first Adam update | 917212313132735 | `ad94f09db41fd73e5b073f588decc1bfd60e1c2d405e6f632708db827f41471f` |
| `post-step-0020.bfs` | after twentieth Adam update | 643470880369209 | `e6e3d64c845473b06ba34942456c2c689f895e5ca269e2486583930706431ced` |

The fixture-generator source SHA-256 is
`709c7315d68e8cdd62d3d401705eeb9e10b569e4160c0079549f8ad333d2279f`.

## Phase 2 primitive corpus

`make regen-training-primitive-fixtures` and
`make check-training-primitive-fixtures` use
`tests/primitives/training_oracle.c` to produce a fixed-size protocol. Each
33-byte input is an operation byte plus four raw little-endian 64-bit words;
each result is 32 bytes with unused bytes zero. Operations 24 through 31 are
safe-log, fast-sqrt, CORDIC sin/cos, Gaussian, shuffle-eight, loss text, F12
export rounding, and runtime Machin-formula Pi.

The corpus contains 583 records. Its input is 19,239 bytes with SHA-256
`f001ad417c4c93eca58a322f4d5931cf49b967e26a5967b0d8b472ec27ed701b`;
expected output is 18,656 bytes with SHA-256
`2f6145d4b81fd76d611df7ba74c195e489c1aab277882f856d6d8060eafe8779`.
Independent Python tests cover ties-to-even text, signed halfway-away F12
rounding and saturation, Fisher–Yates ordering, and all 12 RNG draws for
zero-deviation Gaussian initialization. They also pin the exact raw Q16.48
Machin-formula Pi result.

### Brainfuck dataset decoder gate

The first incremental `src/gen_train.py` mode reads the dataset into tape,
reproduces the C loader's empty-record rejection and repeated trailing-CR
trimming, retains a final unterminated document, and asserts the decoded
document count inside Brainfuck. The diagnostic output is `BFD2`, the
little-endian `u32` document count, then every retained document separated
by NUL. Run its synthetic edge gates and complete pinned-input gate with:

```sh
make test-training-dataset-small
make TRAINING_DATASET_TIMEOUT=21600 test-training-dataset
```

The synthetic gate covers LF termination, the final unterminated record,
empty records, repeated trailing CR, retained internal CR, and a deliberately
wrong internal document-count assertion. The complete gate first runs the
repository dataset verifier and keeps BF stdout and statistics in files.

The deterministic full diagnostic is 935,838,987 bytes, contains 928,104,780
Brainfuck commands with maximum bracket depth 6, and has SHA-256
`22cec8f0ad76865b8eb243e5b5070cf038079bcb93e92ab18b880e15232557dd`.
Its checked tape map allocates through cell 3,194,315 of 4,194,303.

On 2026-08-28, the optimized generic BF8 runner completed the full gate on
x86-64 Ubuntu in 3.842605902 seconds. It reported
1,344,265,104,440,109 dynamically executed Brainfuck commands and maximum
cell 3,194,067. The 228,154-byte output had SHA-256
`938e403633bd62ee1829579fe7fc364edbc607590fbdb0517f7b03b53b1a37b7`,
matched the independent normalizer byte-for-byte, and ended with
`TRAINING_DATASET_BF=PASS`. This gate covers loading and line decoding only;
shuffle, tokenizer construction, and parameter initialization have separate
subsequent gates.

### Brainfuck document shuffle gate

The shuffle mode retains the decoded document table, initializes a complete
little-endian `u16` order vector, and performs the C oracle's descending
Fisher–Yates loop with the Brainfuck-resident xorshift64 state. The diagnostic
output is `BFSH`, the `u16` document count, the final `u64` RNG state, and all
32,033 shuffled `u16` indices. Run the synthetic, wide-index, and pinned gates
with:

```sh
make test-training-shuffle-small
make test-training-shuffle-u16
make TRAINING_SHUFFLE_TIMEOUT=21600 test-training-shuffle
```

The deterministic full diagnostic is 81,782,667,200 bytes, contains
81,106,777,388 Brainfuck commands with maximum bracket depth 7, and has
SHA-256
`b91f985ef6ddebbab3a0b4af3fdf6339816685341e20ae0308005148f5ab2fd4`.
Its checked tape map allocates through cell 4,136,550.

On 2026-08-28, the optimized generic BF8 runner completed the pinned gate on
x86-64 Ubuntu in 7,030.123811866 seconds. It reported
1,744,937,169,286,165,124 dynamically executed Brainfuck commands and maximum
cell 4,136,550. The 64,080-byte output had SHA-256
`57bc59cd6ebbe41e74fe0a69589caceadcbf1e6523e57ab9bc9f5b97f9737443`,
contained final RNG state `0xdd60bcb132da1db7`, matched the independent
Fisher–Yates oracle byte-for-byte, and ended with
`TRAINING_SHUFFLE_BF=PASS`.

### Brainfuck tokenizer-construction gate

The tokenizer mode scans retained document bytes inside Brainfuck, constructs
the sorted byte vocabulary, and assigns BOS to the vocabulary count. Its
diagnostic output is `BFTK`, the `u16` vocabulary count, the `u16` BOS id, and
the sorted vocabulary bytes. Run both gates with:

```sh
make test-training-tokenizer-small
make TRAINING_TOKENIZER_TIMEOUT=21600 test-training-tokenizer
```

The deterministic full diagnostic is 22,389,834,716 bytes, contains
22,204,794,759 Brainfuck commands with maximum bracket depth 6, and has
SHA-256
`7cb6f828ea3ea8a39b69ac15e33df85e12bfbe317ebf5ba130d1b9eb6eacf3ac`.
Its checked tape map allocates through cell 3,194,575.

On 2026-08-28, the optimized generic BF8 runner completed the pinned gate on
x86-64 Ubuntu in 99.671981185 seconds. It reported
60,644,919,909,147,512 dynamically executed Brainfuck commands and maximum
cell 3,194,575. The 34-byte output had SHA-256
`39a3eb2f5f725a45883b8266ca0ac521efa5add2985fa970d42671645b4fca31`,
was exactly `BFTK`, count 26, BOS 26, and bytes `a` through `z`, and ended with
`TRAINING_TOKENIZER_BF=PASS`.

### Brainfuck primitive gate

`src/gen_training_primitives.py` emits a streaming, fixed-record Brainfuck
harness for operations 24 through 31. Generate and lint it, run a curated
smoke subset, or compare all 583 records with:

```sh
make training-primitives-program
make test-training-primitives-smoke
make TRAINING_PRIMITIVE_JOBS=3 \
  TRAINING_PRIMITIVE_TIMEOUT=21600 test-training-primitives
```

The deterministic generated harness is 54,017,466 bytes, contains 53,571,040
Brainfuck commands with maximum bracket depth 11, and has SHA-256
`4f38786ec9da487a64a60b0dbcc3219522a9d23ac1f1057a3da397583a657ec8`.
It contains only the eight Brainfuck commands and LF.

The current harness computes Pi once at startup using the same runtime integer
Machin series as the integrated trainer and passes that stored value into
every CORDIC sin/cos record. Operation 31 independently recomputes Pi so the
corpus also checks the primitive result directly.

The full gate splits only on the corpus's 33-byte input and 32-byte output
record boundaries. Safe-log is divided into eight shards; the seven remaining
operation ranges are separate shards. Each runner writes stdout and stats to
files, so a timeout preserves partial diagnostics. Passing requires every
shard and their ordered concatenation to equal
`primitives-expected.bin` byte-for-byte.

On 2026-08-28, the optimized generic BF8 runner completed the predecessor gate on
x86-64 Ubuntu with GCC 13.3.0 and Python 3.12.3. It reported 716.320701959
seconds wall time, 14,706,771,603,533 dynamically executed Brainfuck
commands, maximum cell 439, 582 records, and 14 shards, followed by
`TRAINING_PRIMITIVE_VECTORS=PASS`. The concatenated BF output SHA-256 was
`60d39c41c69cfb899590664d13d19be3cd268bb0ee881c11b726f569e3bb84c4`,
identical to the independently generated oracle corpus.

On 2026-08-29, the frozen v4 runtime-Machin-Pi harness completed all 583
records in 36.070288196 seconds across 15 shards. It reported
15,011,297,032,892 dynamically executed Brainfuck commands, maximum cell 439,
and output SHA-256
`2f6145d4b81fd76d611df7ba74c195e489c1aab277882f856d6d8060eafe8779`,
identical to the independently generated oracle corpus.

## Separate Phase 2B compatibility contract

The four Phase 2B prerequisites were audited against committed upstream
`int-llm-q16-16` commit `074f0881095fdaa30a3919e909c4de024573f696`:

- linear config C is pinned in `PROVENANCE.md` and `rungs/state-ladder.json`;
- `v=30/32` has no `:sqrt` suffix and is linear in `src/train_state.h`;
- `trs_round_grid()` and `tests/test_train_state.py` pin halfway rounding away
  from zero for both signs;
- `src/train_state.h` and `src/training_trace.h` retain separate saturation
  and underflow counters for p, g, m, and v arrays.

Those files are also vendored by `int-llm-verilog` commit
`f8a48b8317467d0860bc59e8846763fec25dfd8c`. Config C changes the optimizer
trajectory and is not byte-exact to the required wide-Q16.48 checkpoint.
Therefore canonical Brainfuck Phase 2 remains wide Q16.48; config C is kept as
a separate Phase 2B compatibility contract, not substituted for this oracle.

## BFT1 splitter

`tools/split_training_stream.py` accepts only the normative BFT1 order. It
streams nonempty type-1 chunks into one transcript, one 115,576-byte type-2
record into the wide checkpoint, and the following 115,576-byte type-3 record
into the F12 checkpoint. It requires the final loss before checkpoints and a
post-checkpoint chunk beginning `saved model_trained.mgw`, then one zero-length
type-255 end record and immediate EOF. Temporary outputs are atomically
published only after the complete stream passes; model words are never parsed
or transformed.
