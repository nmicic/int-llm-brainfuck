# int-llm-brainfuck

**This repository generates two Brainfuck programs, one for integer MicroGPT inference and one for end-to-end training.** On the generic Linux x86-64 runner, the trainer reproduced the C reference’s full 5,000-step transcript, wide checkpoint and F12 checkpoint. The inference and training programs occupy 16.4 GB and 210.3 GB respectively. [Completed inference run](reference/phase1-verification-results.log) · [Completed training run](reference/phase2-verification-results.log)

Run `make test-tools` with Python 3 to check the generators and fixtures from a fresh clone. The full programs can be regenerated from the published sources. The training log records the independently replayed evidence digest `5615dfba0f75534d254d044f16380e3d870f23f955c3c0a427b7891cfc9edc0f`. [C reference](https://github.com/nmicic/int-llm) · [Article on the three implementations](https://dev.to/nmicic/the-same-gpt-in-sql-postscript-and-brainfuck-byte-for-byte-59lc)

**Nenad Micic, Belgium** · [LinkedIn](https://be.linkedin.com/in/nenadmicic) · [ORCID](https://orcid.org/0009-0005-6816-8621) · [Citation and BibTeX](citation.md)

The Phase 1 computational artifact uses only Brainfuck's eight commands, and
the Phase 2 artifact is held to the same boundary. A repository-owned
interpreter provides the pinned byte-cell machine; it does not parse the model
or perform tensor, fixed-point, transformer, RNG, hash, or training work for
the program.

## About this repository

The implementation was developed and tested end to end by AI, which seems worth stating
plainly, even if by 2026 the more unusual claim would be a project that is
not AI-assisted. Correctness does not rest on that, however: every gate
compares Brainfuck output byte for byte against an independent C oracle, and
the results are recorded in `reference/`. If you are a human who is willing
to validate 210 gigabytes of generated Brainfuck by hand, the author would
very much like to meet you.

The two generated Brainfuck programs are not committed because they are
comically large:

| Program | Bytes |
|---|---:|
| `microgpt.bf` (Phase 1 inference) | 16,395,194,474 |
| `microgpt_train.bf` (Phase 2 training) | 210,300,828,662 |

Files of that size do not belong in an ordinary public Git repository. What is
published here is the useful material: the generators, the tape map, the
reference oracle corpus, the fixtures, and the exact sizes, hashes, and
validation records. Anyone sufficiently patient and well supplied with disk
space can regenerate the programs:

```sh
make regen                  # microgpt.bf and microgpt.map
make training-full-program  # microgpt_train.bf
```

The Phase 2 training corpus `input.txt` is likewise not committed; `make input`
fetches it from its pinned source.

## Two phases

### Phase 1: packed-F12 inference

`microgpt.bf` reads the 29,944-byte `model/uniform-f12.mgwi` image from
binary stdin. The nine weight tensors remain signed-int16 F12 codes in tape
storage. Embedding codes are sign-extended and shifted into Q16.48; all
activations and arithmetic results use signed Q16.48, represented as eight
little-endian wrapping byte cells.

The Phase 1 result is exact to the rounded-wide `uniform-f12.mgw` checkpoint.
It does not claim equality with the original unrounded `model-wide.mgw`.

The release gate is exact:

```text
sample_hash=0f6b22da7c9b715b
logits_hash=0610f72f01c199cb
steps=122
```

It must also reproduce all 20 names in `expected_output.txt`. A corrupted
checkpoint is a mandatory negative control: it produces the same names but
the distinct raw-logit hash `b10c3a08150e95c6`.

Phase 1 work proceeds in this order:

1. Pin and test the Brainfuck machine and binary I/O.
2. Build differential gates for multi-byte integer primitives.
3. Load and validate the canonical MGWI layout inside Brainfuck.
4. Match the reference fixed-point vectors.
5. Match one position-zero forward trace.
6. Match one generated name, then all 20 names and both hashes.
7. Pass the corrupt-checkpoint control and benchmark the full run.

### Phase 2: bit-exact training

Training is the completed second phase after inference correctness and runtime
were measured. It implements the original Q16.48 initialization,
whole-sequence forward/backward pass, Adam updates, gradient clipping,
bias correction, cosine learning-rate schedule, checkpoint serialization,
and the post-training sample pass in Brainfuck.

All parameters, gradients, optimizer state, and updates remain bit-exact
Q16.48. Uniform F12 is applied only while exporting the completed checkpoint;
weights are never requantized after optimizer steps. The Phase 2 gate compares
every training loss line, the 20 samples, the wide MGW v1 checkpoint, and the
F12-at-export MGW v1 checkpoint with the C oracle; all comparisons pass
exactly.

The pinned full training transcript is 155,509 bytes with SHA-256
`f08ab58cf3c44bfca056b3504733c5993ce2b491c295b0d055feb202d4116823`.

Training uses a framed binary output so a non-computational host splitter
can separate the transcript and checkpoints without performing model work.
The complete 5,000-step target is a long-running gate and took 409:29:53 wall
time, including cold AOT compilation, in the sealed validation run.

## Pinned Brainfuck machine

Brainfuck implementations disagree on cell width, wrapping, EOF, and tape
behavior, so the project defines its own release profile:

- exactly the commands `><+-.,[]`;
- unsigned wrapping 8-bit cells;
- 4,194,304 zero-initialized cells;
- data pointer starts at cell zero;
- pointer underflow and overflow are errors;
- binary stdin and stdout with no newline translation;
- `,` writes zero at EOF, although conforming model runs never read past EOF;
- unmatched brackets and invalid source bytes are errors.

The canonical `.bf` file contains only the eight commands and LF. It contains
no prose comments: ordinary comment text can accidentally contain executable
Brainfuck commands. The profile is based on the language's
[eight-command definition](https://brainfuck.org/brainfuck.html), with EOF
behavior pinned explicitly because implementations
[use different conventions](https://brainfuck.org/epistle.html).

## Runtime boundary

```text
uniform-f12.mgwi --binary stdin--> generic BF8 interpreter
                                      |
                                      v
                                microgpt.bf
                  MGWI load, Q16.48 math, transformer,
                    xorshift64, sampling, FNV-1a hashes
                                      |
                                      v
                                  stdout bytes
```

The interpreter may execute Brainfuck, enforce tape limits, and expose
instruction counts. It must not recognize MGWI, Q16.48, MicroGPT tensors, or
expected outputs. A source generator may expand macros and allocate static
tape regions, but it must not precompute logits, samples, hashes, losses, or
checkpoints.

### Optional exact Linux x86-64 runner

The portable `build/bfi` interpreter remains the default release runner.  On
Linux x86-64, the repository also provides a generic AOT execution strategy
that compiles the same optimized BF8 IR to ordinary x86-64 code:

```sh
make native-runner
make test-native-runner
make verify RUNNER=build/bfi_x86
```

This backend has no model-aware operation.  Its additional optimization
memoizes only statically balanced, I/O-free Brainfuck loops after proving a
complete bounded set of accessed tape cells.  Cache entries include the full
input and output cell snapshots plus the exact 128-bit dynamic source-opcode
delta.  Pointer bounds are checked at every base, and a hit is disabled until
the ordinary high-water path has already reached the loop's proven maximum.
The native executable cache is private to its owner, locked per source hash,
and published atomically.  `BF_STATS` measures execution of the compiled
program; external wall-time records should separately include a cold AOT
build when reporting end-to-end performance.

## Bootstrap

The current passing target checks every pinned artifact and the exact MGWI
layout, including a packed-to-wide value round-trip:

```sh
make bootstrap
```

`make verify` regenerates and lints the real `microgpt.bf`, runs the primitive
and staged diagnostic gates, and checks the canonical, corrupt-checkpoint, and
RNG-mutated outputs byte-for-byte. A complete success emits the literal
`BF_VERIFY=PASS` marker.

The final-runner record contains exactly one `BF_VERIFY=PASS`, a zero gate
exit, exact output comparisons for all three full-model lanes, runner
statistics for each lane, and a separate `PHASE1_EVIDENCE=PASS` validation of
the sealed hashes and CPU histories.

The bootstrap check uses only the Python standard library. Optional model
packing and precision tools require Python 3.10 or newer and NumPy.

The Phase 2 oracle foundation has its own aggregate gate:

```sh
make phase2-oracle-bootstrap
```

It verifies the pinned dataset, reproduces the ordinary 5,000-step C transcript
and wide checkpoint, regenerates and compares all four BFS2 state snapshots,
checks the extended training-primitive corpus, and tests the strict BFT1 stream
splitter. It emits `PHASE2_ORACLE_BOOTSTRAP=PASS`; that marker alone does not
claim that the Brainfuck trainer passes. Complete Brainfuck evidence is
recorded separately below.

The first three complete Brainfuck training stages are also pinned. Parameter
initialization matches all 14,272 wide-Q16.48 parameters and final RNG state;
the first whole-sequence forward gate matches the exact seven-position loss;
and the complete reverse/forward backward gate matches every one of the 14,272
gradients. Their artifact hashes, elapsed times, dynamic opcode counts, tape
high-water marks, and output hashes are recorded in
`reference/phase2-verification-results.log`. The corrected integrated
stop-after-one gate additionally matches the complete pinned post-Adam state,
with identical output and execution statistics from the portable and Linux
x86-64 runners. The final fixed artifact is 159,265,433,496 bytes with SHA-256
`9e542eb29c9487592a447596c64715fe7fdf06f9a722e50af41484905f2042b5`;
both runners emitted the expected 456,757-byte state with SHA-256
`70923a124c0f0255c43a71ffaa67fd78a25315006888790d00c44a3ec3eceef3`
and identical opcode/high-water statistics. Its independently replayed
evidence manifest has SHA-256
`2fa555b160558a97e941d77765e6f5b4ddc9e43fd866dd7a08469002059abe7c`.
The corrected stop-after-20 artifact is 159,265,460,356 bytes with SHA-256
`061c3eaa96423dbd1d4bc2d286fe482676c46459912a5500335be8efe66f4c23`.
Both runners emitted the exact 456,757-byte step-20 state with SHA-256
`5bda259741fe4e064fefa2a670bf9ed77b5f1998519f4162de035e2708501693`,
and agreed on 4,610,608,802,847,885,596 executed source opcodes and maximum
cell 4,187,114. Its evidence-manifest SHA-256 is
`031c9c2080d568186f636c00661ea414c3dbe2a8810d7b71a5b674fd3a8e5369`.

The final-model sampling artifact is 21,037,786,589 bytes with SHA-256
`eb4bc38346cf749874684753a0055cc1a94100b6f74b90cde2114fb3ae7b3dd9`.
Both runners emitted the exact 446-byte sample stream with SHA-256
`52a6e06fd5b7092a145ea90d482c9cf0b03e6c7a4c79e2f8286f24cbe0bb482f`,
and agreed on 383,817,053,677,805,678 executed source opcodes and maximum cell
4,187,189. Its evidence-manifest SHA-256 is
`beb9ccc144da6f5b953d971de3c92993f51f7f2f2cf5bdc4d67bd038838d5e19`.

The complete 5,000-step artifact is 210,300,828,662 bytes with SHA-256
`b151069f294f03b002fb2ae9847cb7049d5ed6d208f54dbe1e7b4ad947f9b7a7`.
The generic Linux x86-64 runner emitted the exact 411,790-byte BFT1 stream:
5,000 loss records, the complete 155,509-byte transcript, both canonical
115,576-byte checkpoints, and 20 final samples. The run executed
484,906,588,575,174,327,064 source opcodes, reached maximum cell 4,187,189,
exited zero, and emitted exactly one `TRAINING_FULL_BF=PASS`. The independent
validator passed the stream grammar, transcript, wide checkpoint, F12
checkpoint, and an independent F12 conversion of the emitted wide checkpoint.
Its replayed evidence-manifest SHA-256 is
`5615dfba0f75534d254d044f16380e3d870f23f955c3c0a427b7891cfc9edc0f`.

The frozen current Phase 2 source also computes Pi inside Brainfuck with the
oracle's integer Machin series and passes that value into the CORDIC cosine
schedule. The complete 583-record primitive corpus and all fast integration
gates pass. The exact stop-after-one result is recorded separately above. The
first exact stop-after-20 run failed reproducibly with a pointer underflow on
both independent runners. The failure was mapped to uncleared Adam serial
state overlapping the next forward pass's row-copy controls; the focused fix
now clears that workspace, has a regression test, and passed fresh exact
stop-after-one, stop-after-20, and sampling replays on both runners. The failed
stop-after-20 run is not a PASS. The later complete 5,000-step run passed and
is the final Phase 2 release evidence.

## Canonical models

| File | Purpose | Bytes | SHA-256 |
|---|---|---:|---|
| `model/model-wide.mgw` | Original wide Q16.48 model | 115,576 | `466cfe9dba7b888cdaa23dedf4b10351826795793448c8e95dcb0f7a61ed33eb` |
| `model/uniform-f12.mgw` | Uniform-F12 values in MGW v1 int64 storage | 115,576 | `742cbd6d0b750bf3d164a23d97390171e3fe545ee9d87a2b0e843d3d8d1ae9f4` |
| `model/uniform-f12.mgwi` | Same F12 weights packed as signed int16 | 29,944 | `6f2e5e2e97840e65a4c9edc0a70f48cede5e02f15bd2a0dbe8285b5d9bf81e51` |

The rounded-wide F12 checkpoint comes from
[`int-llm-precision-ladder` commit `7cc4b940`](https://github.com/nmicic/int-llm-precision-ladder/tree/7cc4b9400185b9774a59c3228ab4c8af60ee770b).
The Q16.48 C behavior is pinned to
[`int-llm` commit `0b4b6d0`](https://github.com/nmicic/int-llm/tree/0b4b6d04eb3e9e969d125804a154309eed3be9de).

See `SPEC.md` for the normative implementation contract,
`model/README.md` for container details, and `reference/README.md` for the
oracle corpus.

<a name="related-int-llm-repositories"></a>

## All/Related int-llm repositories

| Repository | Contribution |
| --- | --- |
| [int-llm](https://github.com/nmicic/int-llm) | Provides the Q16.48 C reference for end-to-end MicroGPT training and TinyLlama-1.1B inference. |
| [int-llm-exact-inference](https://github.com/nmicic/int-llm-exact-inference) | CPU and CUDA matched the integer reference’s next-token scores on all 11 tested checkpoints, including Qwen2.5-7B-Instruct. [Benchmarks against PyTorch BF16](https://github.com/nmicic/int-llm-exact-inference/blob/6447d77fa4614942f51670f527c9884ab964458d/docs/MODEL_SUPPORT.md) |
| [int-llm-finetune](https://github.com/nmicic/int-llm-finetune) | Compares fixed-point and floating-point fine-tuning on ten pretrained checkpoints. The Phi-3-mini run trained one feed-forward layer with 75.5 million weights in a 3.82B-parameter model. [Phi-3 measurements](https://github.com/nmicic/int-llm-finetune/blob/b3fd3bd31f48e1ba0ab5e4b195fa41cbf2f9ac85/results/large-model/summary.md) |
| [int-llm-verilog](https://github.com/nmicic/int-llm-verilog) | A physical ULX3S FPGA reproduced all 417 bytes of MicroGPT inference output. In RTL simulation, training matched the quantized C reference after 32 optimizer steps. [Board captures](https://github.com/nmicic/int-llm-verilog/blob/55cfc6f24e0b4fbafa9a50e58d9c864861294169/docs/hardware/ulx3s-12f/README.md) |
| [int-llm-precision-ladder](https://github.com/nmicic/int-llm-precision-ladder) | Converts TinyLlama to mixed F11/F12 two-byte weights and checks its greedy choices against the Q16.48 reference. |
| [int-llm-q16-16](https://github.com/nmicic/int-llm-q16-16) | Measures how narrowing parameters, gradients and Adam moments changes MicroGPT training memory and held-out loss. |
| [int-llm-coordinate-permutation](https://github.com/nmicic/int-llm-coordinate-permutation) | Tests reversible changes to token, neuron, attention-head and residual-coordinate order in Llama checkpoints. |
| [int-llm-sql](https://github.com/nmicic/int-llm-sql) | Runs integer MicroGPT inference inside SQLite and compares the generated output with the C reference. |
| [int-llm-postscript](https://github.com/nmicic/int-llm-postscript) | Trains and samples MicroGPT in PostScript, reproducing the integer C checkpoint and training output byte for byte. |
| [int-llm-brainfuck](https://github.com/nmicic/int-llm-brainfuck) | Generates Brainfuck programs for integer MicroGPT inference and training and records their results against C. |
| [int-llm-viz](https://github.com/nmicic/int-llm-viz) | Shows the weights in a browser and replays all 122 recorded MicroGPT inference steps using BigInt. |

## License

Apache-2.0 © 2026 Nenad Mićić. See `LICENSE`.
