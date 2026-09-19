# int-llm-brainfuck implementation contract

Version 0.1, 2026-08-26.

The words MUST, MUST NOT, SHOULD, SHOULD NOT, and MAY are normative.
Phase 1 defines the first release. Phase 2 is the required training
continuation and begins only after the Phase 1 correctness and performance
gates are measured.

## 1. Conformance boundary

The release computation MUST be performed by Brainfuck source. The canonical
inference artifact is `microgpt.bf`. It MUST contain only:

```text
> < + - . , [ ] LF
```

LF is formatting only. Any other byte, including CR, space, comment prose,
license text, or an encoding marker, is forbidden in a release `.bf` file.
Human-readable source, licensing, macro definitions, and tape maps belong in
adjacent files.

A deterministic source generator MAY:

- expand Brainfuck macros;
- assign non-overlapping tape regions;
- emit architecture constants, format constants, printable labels, and
  generic arithmetic routines;
- emit fixed canonical MGWI offsets after checking them against the model
  manifest;
- emit the pinned positive hash as the operand of the final pass/fail
  comparison.

The generator MUST NOT:

- run MicroGPT inference or training;
- embed generated names, logits, probability arrays, losses, checkpoints, or
  the corrupt-checkpoint result;
- replace a required Brainfuck calculation with a precomputed answer;
- specialize execution based on the expected token sequence;
- copy the model payload into the source artifact.

Generated artifacts MUST be reproducible. Re-running the generator with the
same checked-in inputs MUST produce a byte-identical `microgpt.bf`.

## 2. Brainfuck machine profile

The release runner MUST implement this exact BF8 profile:

- eight opcodes with their conventional meanings;
- 4,194,304 unsigned 8-bit cells;
- all cells initially zero;
- data pointer initially at cell zero;
- `+` and `-` wrap modulo 256;
- `[` and `]` test the current cell for zero;
- binary `,` and `.` with no newline or character-set translation;
- `,` stores zero after EOF;
- pointer underflow, pointer overflow, invalid source bytes, and unmatched
  brackets terminate with a nonzero runner status.

The runner MUST NOT provide model-aware opcodes, callbacks, foreign
functions, tensor operations, fixed-point operations, or output shortcuts.
Generic Brainfuck optimizations are allowed only when differential tests show
identical BF8 behavior.

The repository MUST include:

1. a small independent reference interpreter used for semantic tests; and
2. a generic optimized C runner used for release and benchmark gates.

Both interpreters MUST agree on source probes, arithmetic fixtures, binary
I/O fixtures, pointer faults, wrapping, EOF, and staged model diagnostics.
The optimized C runner MUST execute both full Phase 1 model gates. A full run
under the independent reference interpreter is a separately reported long
gate: it SHOULD run when measurement shows it is practical, but it is not a
Phase 1 release blocker.

The optimized runner MUST support `--stats` and write one line to stderr:

```text
BF_STATS elapsed_seconds=N executed_opcodes=N max_cell=N
```

`executed_opcodes` counts dynamically executed source Brainfuck opcodes, not
optimized intermediate instructions. `max_cell` is the highest zero-based
tape index touched. Statistics MUST NOT alter stdout or program semantics.

## 3. Phase 1 input

The normal run receives exactly 29,944 bytes from
`model/uniform-f12.mgwi` on stdin. The artifact has SHA-256:

```text
6f2e5e2e97840e65a4c9edc0a70f48cede5e02f15bd2a0dbe8285b5d9bf81e51
```

The Brainfuck program MUST perform the model reads itself. The interpreter
MUST NOT parse MGWI. A separate pre-run integrity tool MAY hash and inspect
the fixture, but its results MUST NOT be injected into the running program.

The program MUST consume the complete canonical image without reading past
it. It MUST validate the header, config, tensor order, shapes, payload
offsets, and tags needed by the computation. A header or layout mismatch
MUST prevent inference and emit `MODEL_ERROR` followed by LF.

The canonical MGWI layout is:

| Tensor | Shape | Elements | Tag | Payload offset |
|---|---:|---:|---:|---:|
| `wte` | 27 × 32 | 864 | 12 | 1,184 |
| `wpe` | 8 × 32 | 256 | 12 | 2,912 |
| `lm_head` | 27 × 32 | 864 | 12 | 3,424 |
| `layers.0.attn_wq` | 32 × 32 | 1,024 | 12 | 5,152 |
| `layers.0.attn_wk` | 32 × 32 | 1,024 | 12 | 7,200 |
| `layers.0.attn_wv` | 32 × 32 | 1,024 | 12 | 9,248 |
| `layers.0.attn_wo` | 32 × 32 | 1,024 | 12 | 11,296 |
| `layers.0.mlp_fc1` | 128 × 32 | 4,096 | 12 | 13,344 |
| `layers.0.mlp_fc2` | 32 × 128 | 4,096 | 12 | 21,536 |
| `tokenizer.uchars` | 26 | 26 | 0xffffffff | 29,728 |
| `rng.state` | 1 | 1 | 0xffffffff | 29,936 |

The header occupies bytes 0–63, config bytes 64–127, tensor index bytes
128–1,183, and payload bytes 1,184–29,943. All multibyte fields and payloads
are little-endian.

The required config is hidden size 32, four query heads, four KV heads, head
size 8, one layer, intermediate size 128, vocabulary size 27, maximum
sequence length 8, untied LM head, and no rotary embedding.

## 4. Tape representation

General model values are signed Q16.48 `int64` bit patterns stored as eight
little-endian cells. Arithmetic on those words MUST match two's-complement
64-bit results, including discarded carries.

Packed weights remain two-cell little-endian signed-int16 F12 codes. They
SHOULD NOT be expanded into eight-cell Q16.48 arrays. The tokenizer and RNG
state are raw eight-cell int64 payloads.

Embedding lookup MUST sign-extend each WTE/WPE code and shift it left by 36
before Q16.48 addition. The direct packed multiply in section 5.2 applies to
linear layers, not embedding addition.

The generator MUST emit a human-readable tape map outside the `.bf` file.
Tape regions MUST be explicit and non-overlapping. Release verification MUST
record the highest cell touched and prove it is below 4,194,304.

Reusable scratch regions SHOULD be preferred over per-call allocation.
Inference MUST clear the key and value caches after every sampled name, as the
C oracle does.

## 5. Integer and fixed-point primitives

Every primitive MUST first pass differential binary fixtures. Inputs and
outputs in primitive harnesses SHOULD be raw little-endian bytes so decimal
formatting does not obscure arithmetic errors.

At minimum, implement:

- 8-, 16-, 32-, 64-, 112-, and 128-bit copy, clear, equality, and zero tests;
- bytewise add/subtract with carry/borrow;
- two's-complement negation and absolute magnitude, including `INT64_MIN`;
- unsigned and signed comparisons;
- logical left/right shifts and arithmetic right shifts;
- count-leading-zero or exact significant-bit count;
- unsigned multiply and restoring division;
- xorshift64 and FNV-1a-64;
- unsigned decimal and fixed-width lowercase hexadecimal output.

`FP_ONE` is `1 << 48`. Addition and subtraction use low 64-bit
two's-complement results.

### 5.1 General Q16.48 multiply

For signed inputs `a` and `b`, form the exact signed 128-bit product, perform
an arithmetic right shift by 48, and retain the low 64 bits:

```text
fp_mul(a, b) = low64(asr128(signed128(a) * signed128(b), 48))
```

This is floor division for negative products, not truncation toward zero.
The implementation MUST cover all vector cases and edge cases used by the
reference backend.

### 5.2 Packed F12 multiply

For a Q16.48 activation `x` and signed-int16 F12 code `q`, the wide weight is
`q << 36`. Therefore:

```text
fp_mul(x, q << 36) = low64(asr128(x * q, 12))
```

Linear layers SHOULD use this exact packed operation directly. It is a
storage optimization only; the result and accumulation order are unchanged.

### 5.3 Division

`fp_div(a, b)` MUST form the signed 128-bit numerator `a * 2^48`, divide
magnitudes by restoring unsigned division, and restore the sign so division
truncates toward zero. The relevant numerator magnitude occupies at most 112
bits. Division-by-zero is outside every valid model path and MUST fail a
primitive harness rather than return a model value.

### 5.4 Higher primitives

The Brainfuck program MUST reproduce `reference/fp_math.h` exactly for every
called path:

- inverse square root: range reduction, eight Newton iterations, and the same
  saturation behavior;
- exponential: dyadic base with `k = 14` and repeated exact `fp_mul`;
- safe exponential: clamp above +10 and return zero below -10;
- logarithm and fast square root for Phase 2;
- CORDIC sine/cosine and Machin-formula Pi for Phase 2;
- xorshift64 shifts in the order 13 left, 7 logical right, 17 left.

No host floating-point, Brainfuck extension, approximate replacement, lookup
table of observed outputs, or changed operation order is conforming.

## 6. Phase 1 transformer order

The canonical architecture is one layer, 32 dimensions, four heads, head
dimension eight, MLP dimension 128, block size eight, and vocabulary 27.

For each token and position, execution MUST follow
`inference_forward` in `reference/microgpt_int.c`:

1. sign-extend and shift the token and position F12 codes, then add the
   resulting Q16.48 embeddings;
2. initial RMSNorm;
3. preserve the attention residual;
4. RMSNorm, then Q, K, and V linear projections in that order;
5. write K and V to the cache;
6. per head, calculate causal QK dots in increasing source order;
7. multiply by `1/sqrt(8)`;
8. max-subtract, safe-exp, normalize, and accumulate V in source order;
9. apply the attention output projection and residual;
10. preserve the MLP residual;
11. RMSNorm, FC1, ReLU, FC2, and residual;
12. apply the untied LM head.

RMSNorm MUST preserve the oracle's exact order: sum `fp_mul(x[i], x[i])`,
divide the sum by `n == 32` with truncation toward zero, add
`FP_ONE / 100000`, run inverse square root, then multiply each element by the
scale. Because the reachable sum of squares is nonnegative, five successive
arithmetic right shifts are exactly this single mathematical division by 32
and are permitted; this does not permit reassociation or intermediate
division while accumulating the sum.

Linear-layer sums, attention sums, residuals, and all loops MUST preserve the
C iteration order. Algebraically equivalent reassociation is forbidden.

## 7. Sampling and observers

Each of 20 samples starts with BOS token 26 and runs at most eight positions.
At every position:

1. run the forward pass;
2. feed all 27 raw pre-temperature logits to the running logit observer;
3. set `temperature = FP_ONE / 2`, compute
   `inv_t = fp_div(FP_ONE, temperature)`, then replace each logit with
   `fp_mul(logit, inv_t)`;
4. run softmax;
5. call weighted choice using one xorshift64 uniform;
6. stop on BOS, otherwise emit the corresponding tokenizer byte.

Weighted choice MUST sum probabilities in token order, calculate
`r = fp_mul(fp_rng_uniform(), total)`, and return the first token for which
`r < cumulative`, falling back to the last token.

The logit observer is one continuous FNV-1a-64 state across every generated
position and every logit. It starts at 14695981039346656037. Each signed
Q16.48 logit contributes its eight raw two's-complement bytes in
little-endian order. The FNV prime is 1099511628211. The position counter
MUST finish at 122.

The sample observer is a second FNV-1a-64 state with the same offset and
prime. It hashes each generated name byte followed by LF, for all 20 names.

Hash values, the step count, and the pass/fail decision MUST be derived from
runtime state. `BF_GATE=PASS` requires the computed sample hash, computed
logit hash, and computed step count to equal all three positive pins. Any
mismatch MUST produce `BF_GATE=FAIL`.

## 8. Phase 1 output and negative control

For the canonical model, stdout MUST be byte-identical to
`expected_output.txt`. It begins:

```text
LANE brainfuck sample_hash=0f6b22da7c9b715b logits_hash=0610f72f01c199cb steps=122
```

It then emits all 20 `SAMPLE` lines and `BF_GATE=PASS`.

The same program MUST accept
`tests/fixtures/uniform-f12-corrupt.mgwi`, SHA-256
`2058ea8e2383bbf795306ebeb2bde80c903945b837269446d6adb0591bd9c6a4`.
Its stdout MUST be byte-identical to
`reference/expected_corrupt_output.txt`. The sample sequence and sample hash
remain unchanged, while the computed logit hash becomes
`b10c3a08150e95c6` and the final gate is FAIL.

The negative control prevents a program that merely prints the positive
transcript from conforming.

## 9. Phase 1 implementation gates

Gates MUST be added and kept green in this order:

1. `make bootstrap`: pinned assets and MGWI structure.
2. runner semantics: wrapping, loops, nested loops, binary zero bytes, EOF,
   bracket errors, and pointer bounds on two independent interpreters.
3. source lint: only eight commands plus LF, balanced brackets,
   deterministic regeneration.
4. malformed-layout fixture: the Brainfuck program emits `MODEL_ERROR` and
   performs no inference.
5. primitive vectors: add, negate, compare, shifts, CLZ, multiply, divide,
   inverse square root, safe exponential, xorshift64, and FNV-1a.
6. model decode: canonical config, tensor offsets, all decoded values, and RNG
   state match `reference/weights.txt`.
7. position-zero trace: every named stage and all 27 logits match
   `reference/trace.txt`.
8. one deterministic name.
9. `make verify-positive`: exact 20-name transcript and hashes.
10. `make verify-negative`: exact corrupt-model transcript and distinct hash.
11. `make verify`: both full gates on the optimized runner plus all
    independent-interpreter diagnostic cross-checks.

Every optimized-runner model gate MUST report elapsed time, dynamically
executed source-opcode count, and maximum tape cell touched. Performance
optimization begins only after the corresponding result is bit-exact.

## 10. Phase 2 training

Phase 2 produces `microgpt_train.bf` from the same macro and arithmetic
library as Phase 1. Hand-copying the transformer or fixed-point core into a
second implementation is forbidden.

The canonical dataset is `input.txt`, 228,145 bytes and 32,033 documents. It
contains 32,032 LF bytes; the final document is not LF-terminated. Its
SHA-256 is:

```text
0a30b5557f192f32ab962680889aac5f6fda0f4cecf40a6d0b5694f58ea8cc4d
```

The dataset is not committed in this bootstrap. The Phase 2 input target MUST
fetch or locate it, verify this hash, and pipe its exact bytes to the
Brainfuck trainer. Dataset decoding MUST assert `num_docs == 32033`.

The trainer MUST match the C oracle's order:

1. read nonempty records, retaining the final unterminated record and
   trimming trailing LF and CR;
2. initialize document order and Fisher–Yates shuffle it using raw xorshift64
   draws from seed 42;
3. build the sorted byte tokenizer and BOS;
4. initialize all nine tensors in canonical order with 12-uniform CLT
   Gaussian draws per element;
5. consume Gaussian RNG draws even for zero-standard-deviation attention WO
   and MLP FC2 initialization;
6. run 5,000 steps, document `step % num_docs`, sequence length capped at
   eight;
7. run whole-sequence forward, two-phase backward, then Adam in the exact
   tensor and element order of `reference/microgpt_int.c`;
8. update beta products, bias-correction inverses, and CORDIC cosine learning
   rate in the exact C call order;
9. clip every gradient to [-1, 1], clear it after its Adam update, and retain
   Q16.48 parameters, gradients, `m`, and `v` throughout;
10. serialize checkpoints before the 20-sample pass so the stored RNG state
    is the sampler's starting state.

The hyperparameters are learning rate 0.01, beta1 0.9, beta2 0.95, epsilon
1e-8, and 5,000 steps, each formed with the same integer expressions as the C
source. Loss probability is floored to four raw units before safe log.
Formatting of each `%.4f` loss MUST reproduce the C oracle's round-to-nearest,
ties-to-even text exactly without using floating point.

The complete type-1 transcript MUST equal
`reference/expected_train_output.txt`: 155,509 bytes, SHA-256
`f08ab58cf3c44bfca056b3504733c5993ce2b491c295b0d055feb202d4116823`.
It is the normal C `--save model_trained.mgw` stdout, including the banner,
Pi line, `num docs: 32033`, all 5,000 losses,
`saved model_trained.mgw`, the blank line, inference heading, and 20 samples.

Training MUST produce two MGW v1 int64 images:

- the wide Q16.48 checkpoint, byte-identical to `model/model-wide.mgw`;
- the uniform-F12 checkpoint, byte-identical to
  `model/uniform-f12.mgw`.

The F12 exporter MUST round only the nine final weight tensors to multiples of
`2^36` raw Q16.48 units, with halfway cases away from zero. Round the unsigned
magnitude, then restore the sign. A positive result at `2^63` saturates to
`INT64_MAX`; a negative result at `-2^63` is `INT64_MIN`. It MUST preserve the
header, config, tensor index, `tokenizer.uchars`, and `rng.state` exactly. It
MUST NOT quantize any in-memory weight after an optimizer step. Tests MUST
cover ±`2^35` half cases and both signed endpoints. The BF-produced F12 model
MUST also equal an independent canonical conversion of the BF-produced wide
model, not only the precommitted file hash.

Because Brainfuck has one output stream, the trainer MUST emit a streaming
record format. The first four bytes are ASCII `BFT1`. Each record is a
one-byte type, an unsigned four-byte little-endian length, then exactly that
many payload bytes.

- Type 1 is a nonempty transcript chunk and MAY repeat.
- Type 2 occurs exactly once, has length 115,576, and contains the wide MGW.
- Type 3 occurs exactly once after type 2, has length 115,576, and contains
  the uniform-F12 MGW.
- Type 255 occurs exactly once after all other records, has length zero, and
  ends the stream.

Legal order is: one or more type-1 chunks through the final loss line; the
type-2 checkpoint; the type-3 checkpoint; one or more type-1 chunks beginning
with `saved model_trained.mgw` and containing the inference/sample remainder;
then the end record. Both checkpoints therefore finish before sampling.
Concatenating every type-1 payload MUST yield exactly the pinned 155,509-byte
transcript. Records after end, trailing bytes, missing or repeated checkpoint
records, wrong checkpoint lengths, and any other interleaving are errors.

A repository-owned splitter MAY concatenate payloads by record type. It MUST
not interpret losses, modify checkpoints, or perform model computation.
Phase 2 conformance requires byte comparisons of the complete transcript,
both checkpoints, and the subsequent sample stream.

Short training gates MUST run the canonical schedule with denominator 5,000
and stop after N completed steps; they MUST NOT change `num_steps` to N.
Name this oracle control `stop_after`. One forward loss, one backward pass,
one Adam update, and `stop_after=1` and `stop_after=20` snapshot gates MUST
precede the full 5,000-step long gate.

## 11. Trust and publication

The model loader targets the pinned canonical layouts; it is not required to
be a hardened parser for arbitrary untrusted files. Tests and documentation
MUST not imply otherwise.

Only release-relevant source, references, fixtures, and documentation belong
in the tracked tree; `archive/` remains ignored. Public files MUST not contain
local absolute paths, credentials, private remotes, generated build output,
or prose inside release `.bf` files.
