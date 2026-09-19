# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Nenad Mićić

PYTHON ?= python3
CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall -Wextra -Wpedantic
BF ?= microgpt.bf
RUNNER ?= build/bfi
RUNNER_FLAGS ?= --stats
MODEL ?= model/uniform-f12.mgwi
CORRUPT_MODEL ?= tests/fixtures/uniform-f12-corrupt.mgwi
RNG_MUTATED_MODEL ?= tests/fixtures/uniform-f12-rng-mutated.mgwi
MALFORMED_MODEL ?= tests/fixtures/uniform-f12-malformed.mgwi
TRAIN_DATASET ?= input.txt
TRACE_STAGE ?= x0pre
TRACE_TIMEOUT ?= 300
PRIMITIVE_TIMEOUT ?= 21600
PRIMITIVE_JOBS ?= 6
TRAINING_PRIMITIVE_TIMEOUT ?= 21600
TRAINING_PRIMITIVE_JOBS ?= 3
TRAINING_DATASET_TIMEOUT ?= 21600
TRAINING_SHUFFLE_TIMEOUT ?= 21600
TRAINING_TOKENIZER_TIMEOUT ?= 21600
TRAINING_INIT_TIMEOUT ?= 28800
TRAINING_FORWARD_TIMEOUT ?= 21600
TRAINING_BACKWARD_TIMEOUT ?= 86400
TRAINING_UPDATE_TIMEOUT ?= 172800
TRAINING_STOP_TIMEOUT ?= 2592000
TRAINING_SAMPLING_TIMEOUT ?= 604800
TRAINING_FULL_TIMEOUT ?= 31536000
NATIVE_X86_FUZZ_CASES ?= 500
TRACE_STAGES := x0pre x0 xn qkv attention ao xmid xnm h1pre h1relu xout logits aodynamic sample0

.PHONY: all bootstrap test-tools input verify-input phase2-oracle-baseline train-dump-oracle regen-training-fixtures check-training-fixtures training-primitive-oracle regen-training-primitive-fixtures check-training-primitive-fixtures training-primitives-program test-training-primitives-smoke test-training-primitives training-dataset-program test-training-dataset-small test-training-dataset training-shuffle-program test-training-shuffle-small test-training-shuffle-u16 test-training-shuffle training-tokenizer-program test-training-tokenizer-small test-training-tokenizer training-init-program test-training-init-small test-training-init-radix test-training-init training-forward-program test-training-forward-operations test-training-forward training-backward-program test-training-backward-operations test-training-backward training-update-program test-training-update-operations test-training-update training-stop1-program training-stop20-program test-training-stop1 test-training-stop20 test-training-stream-operations test-training-export-operations test-training-sampling-operations training-sampling-program test-training-sampling test-training-selection-operations test-training-queue-operations test-training-preprocess-operations training-full-program test-training-full test-training-stream-splitter phase2-oracle-bootstrap test-runner native-runner test-native-runner fixtures regen-fixtures validation-program test-model-validation decode-program decode-fixture test-model-decode trace-program trace-fixture test-model-trace test-model-traces test-model-name test-attention-position1 test-boundary0 primitives-program primitive-oracle primitive-fixtures test-primitives-smoke test-primitives-reference test-primitives benchmark-primitives boundary-oracle regen-boundary-fixture check-boundary-fixture hardening-oracle regen-hardening-fixture check-hardening-fixture phase1-diagnostics regen verify-generated artifact runner verify-positive verify-negative verify-hardening verify-malformed verify verify-train clean

all: bootstrap

bootstrap:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/bootstrap_check.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest discover -s tests -p 'test_*.py'

test-tools:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest discover -s tests -p 'test_*.py'

input:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/fetch_input.py --output "$(TRAIN_DATASET)"

verify-input:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/fetch_input.py --verify-only --output "$(TRAIN_DATASET)"

build/train_oracle: reference/microgpt_int.c reference/fp_math.h
	@mkdir -p build
	$(CC) $(CFLAGS) -DFP_MATH_WITH_STDIO -DFP_MATH_INT128_ALIASES -o "$@" reference/microgpt_int.c

phase2-oracle-baseline: input build/train_oracle
	@mkdir -p build/phase2-oracle-baseline
	cp "$(TRAIN_DATASET)" build/phase2-oracle-baseline/input.txt
	cd build/phase2-oracle-baseline && ../train_oracle --save model_trained.mgw > train.stdout
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_phase2_baseline.py \
		--actual-transcript build/phase2-oracle-baseline/train.stdout \
		--expected-transcript reference/expected_train_output.txt \
		--actual-checkpoint build/phase2-oracle-baseline/model_trained.mgw \
		--expected-checkpoint model/model-wide.mgw

train-dump-oracle: build/train_dump_oracle

build/train_dump_oracle: reference/train_dump_main.c reference/microgpt_int.c reference/fp_math.h
	@mkdir -p build
	$(CC) $(CFLAGS) -Wno-unused-function -Wno-unused-variable \
		-DFP_MATH_WITH_STDIO -DFP_MATH_INT128_ALIASES -o "$@" \
		reference/train_dump_main.c

regen-training-fixtures: input train-dump-oracle
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_training_fixtures.py \
		--oracle build/train_dump_oracle --input "$(TRAIN_DATASET)" \
		--output-dir reference/training

check-training-fixtures: input train-dump-oracle
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_training_fixtures.py \
		--oracle build/train_dump_oracle --input "$(TRAIN_DATASET)" \
		--output-dir reference/training --check

training-primitive-oracle: build/training_primitive_oracle

build/training_primitive_oracle: tests/primitives/training_oracle.c reference/fp_math.h
	@mkdir -p build
	$(CC) $(CFLAGS) -o "$@" tests/primitives/training_oracle.c

regen-training-primitive-fixtures: training-primitive-oracle
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_training_primitive_fixtures.py \
		--oracle build/training_primitive_oracle --output-dir reference/training

check-training-primitive-fixtures: training-primitive-oracle
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_training_primitive_fixtures.py \
		--oracle build/training_primitive_oracle --output-dir reference/training \
		--check

training-primitives-program: build/training_primitives.bf

build/training_primitives.bf: src/gen_training_primitives.py src/bfops.py src/bfgen.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_training_primitives.py --output "$@"
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

test-training-primitives-smoke: runner training-primitives-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/primitives/test_training_primitives.py \
		--runner "$(RUNNER)" --program build/training_primitives.bf \
		--fixture-dir reference/training --timeout "$(TRAINING_PRIMITIVE_TIMEOUT)"

test-training-primitives: runner training-primitives-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/primitives/test_training_vector_fixture.py \
		--runner "$(RUNNER)" --program build/training_primitives.bf \
		--fixture-dir reference/training --output-dir build/training-primitives \
		--timeout "$(TRAINING_PRIMITIVE_TIMEOUT)" \
		--jobs "$(TRAINING_PRIMITIVE_JOBS)"

test-training-dataset-small: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_dataset.py \
		--runner "$(RUNNER)"

training-dataset-program: build/train_dataset.bf

build/train_dataset.bf: src/gen_train.py src/bfops.py src/bfgen.py src/layout.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_train.py --mode dataset \
		--output "$@" --map build/train_dataset.map
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

test-training-dataset: verify-input runner training-dataset-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_dataset_fixture.py \
		--runner "$(RUNNER)" --program build/train_dataset.bf \
		--dataset "$(TRAIN_DATASET)" --output-dir build/training-dataset \
		--timeout "$(TRAINING_DATASET_TIMEOUT)"

test-training-shuffle-small: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_shuffle.py \
		--runner "$(RUNNER)"

test-training-shuffle-u16: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_shuffle.py \
		--runner "$(RUNNER)" --include-u16

training-shuffle-program: build/train_shuffle.bf

build/train_shuffle.bf: src/gen_train.py src/bfops.py src/bfgen.py src/layout.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_train.py --mode shuffle \
		--output "$@" --map build/train_shuffle.map
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

test-training-shuffle: verify-input runner training-shuffle-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_shuffle_fixture.py \
		--runner "$(RUNNER)" --program build/train_shuffle.bf \
		--dataset "$(TRAIN_DATASET)" --output-dir build/training-shuffle \
		--timeout "$(TRAINING_SHUFFLE_TIMEOUT)"

test-training-tokenizer-small: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_tokenizer.py \
		--runner "$(RUNNER)"

training-tokenizer-program: build/train_tokenizer.bf

build/train_tokenizer.bf: src/gen_train.py src/bfops.py src/bfgen.py src/layout.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_train.py --mode tokenizer \
		--output "$@" --map build/train_tokenizer.map
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

test-training-tokenizer: verify-input runner training-tokenizer-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_tokenizer_fixture.py \
		--runner "$(RUNNER)" --program build/train_tokenizer.bf \
		--dataset "$(TRAIN_DATASET)" --output-dir build/training-tokenizer \
		--timeout "$(TRAINING_TOKENIZER_TIMEOUT)"

test-training-init-small: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_parameter_init.py \
		--runner "$(RUNNER)"

test-training-init-radix: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_parameter_init.py \
		--runner "$(RUNNER)" --include-radix --include-wide-radix

training-init-program: build/train_parameter_init.bf

build/train_parameter_init.bf: src/gen_train_init.py src/trainops.py src/bfops.py src/bfgen.py src/layout.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_train_init.py \
		--output "$@" --map build/train_parameter_init.map
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

test-training-init: runner training-init-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) \
		tests/training/test_parameter_init_fixture.py \
		--runner "$(RUNNER)" --program build/train_parameter_init.bf \
		--snapshot reference/training/first-forward.bfs \
		--output-dir build/training-parameter-init \
		--timeout "$(TRAINING_INIT_TIMEOUT)"

test-training-forward-operations: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) \
		tests/training/test_forward_operations.py --runner "$(RUNNER)"

training-forward-program: build/train_forward.bf

build/train_forward.bf: src/gen_train_forward.py src/train_forward.py \
 src/trainops.py src/modelops.py src/bfops.py src/bfgen.py src/layout.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_train_forward.py \
		--output "$@" --map build/train_forward.map --positions 7
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

test-training-forward: verify-input runner training-forward-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_forward_fixture.py \
		--runner "$(RUNNER)" --program build/train_forward.bf \
		--dataset "$(TRAIN_DATASET)" \
		--snapshot reference/training/first-forward.bfs \
		--output-dir build/training-forward \
		--timeout "$(TRAINING_FORWARD_TIMEOUT)"

test-training-backward-operations: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) \
		tests/training/test_backward_operations.py --runner "$(RUNNER)"

training-backward-program: build/train_backward.bf

build/train_backward.bf: src/gen_train_backward.py src/train_backward.py \
 src/gen_train_forward.py src/train_forward.py src/trainops.py src/modelops.py \
 src/bfops.py src/bfgen.py src/layout.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_train_backward.py \
		--output "$@" --map build/train_backward.map --positions 7
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

test-training-backward: verify-input runner training-backward-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_backward_fixture.py \
		--runner "$(RUNNER)" --program build/train_backward.bf \
		--dataset "$(TRAIN_DATASET)" \
		--snapshot reference/training/first-gradients.bfs \
		--output-dir build/training-backward \
		--timeout "$(TRAINING_BACKWARD_TIMEOUT)"

test-training-update-operations: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) \
		tests/training/test_update_operations.py --runner "$(RUNNER)"

training-update-program: build/train_update.bf

build/train_update.bf: src/gen_train_update.py src/train_update.py \
 src/train_queue.py \
 src/gen_train_backward.py src/train_backward.py src/gen_train_forward.py \
 src/train_forward.py src/trainops.py src/modelops.py src/bfops.py src/bfgen.py \
 src/layout.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_train_update.py \
		--output "$@" --map build/train_update.map --positions 7
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

test-training-update: verify-input runner training-update-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_update_fixture.py \
		--runner "$(RUNNER)" --program build/train_update.bf \
		--dataset "$(TRAIN_DATASET)" \
		--gradient-snapshot reference/training/first-gradients.bfs \
		--post-step-snapshot reference/training/post-step-0001.bfs \
		--output-dir build/training-update \
		--timeout "$(TRAINING_UPDATE_TIMEOUT)"

training-stop1-program: build/train_stop_0001.bf

training-stop20-program: build/train_stop_0020.bf

build/train_stop_0001.bf: src/gen_train_stop.py src/gen_train_full.py \
 src/train_preprocess.py src/train_select.py src/train_queue.py \
 src/gen_train_update.py src/train_update.py src/gen_train_backward.py \
 src/train_backward.py src/gen_train_forward.py src/train_forward.py \
 src/gen_train.py src/trainops.py src/train_stream.py src/modelops.py \
 src/bfops.py src/bfgen.py src/layout.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_train_stop.py \
		--output "$@" --map build/train_stop_0001.map --stop-after 1
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

build/train_stop_0020.bf: src/gen_train_stop.py src/gen_train_full.py \
 src/train_preprocess.py src/train_select.py src/train_queue.py \
 src/gen_train_update.py src/train_update.py src/gen_train_backward.py \
 src/train_backward.py src/gen_train_forward.py src/train_forward.py \
 src/gen_train.py src/trainops.py src/train_stream.py src/modelops.py \
 src/bfops.py src/bfgen.py src/layout.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_train_stop.py \
		--output "$@" --map build/train_stop_0020.map --stop-after 20
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

test-training-stop1: verify-input runner training-stop1-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_stop_fixture.py \
		--runner "$(RUNNER)" --program build/train_stop_0001.bf \
		--dataset "$(TRAIN_DATASET)" \
		--snapshot reference/training/post-step-0001.bfs --stop-after 1 \
		--output-dir build/training-stop-0001 \
		--timeout "$(TRAINING_STOP_TIMEOUT)"

test-training-stop20: verify-input runner training-stop20-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_stop_fixture.py \
		--runner "$(RUNNER)" --program build/train_stop_0020.bf \
		--dataset "$(TRAIN_DATASET)" \
		--snapshot reference/training/post-step-0020.bfs --stop-after 20 \
		--output-dir build/training-stop-0020 \
		--timeout "$(TRAINING_STOP_TIMEOUT)"

test-training-stream-operations: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) \
		tests/training/test_train_stream_operations.py --runner "$(RUNNER)"

test-training-export-operations: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) \
		tests/training/test_export_operations.py --runner "$(RUNNER)"

test-training-sampling-operations: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) \
		tests/training/test_sampling_operations.py --runner "$(RUNNER)"

training-sampling-program: build/train_sample.bf

build/train_sample.bf: src/gen_train_sample.py src/train_sample.py \
 src/gen_train_full.py src/train_preprocess.py src/train_select.py \
 src/train_queue.py src/gen_train.py src/gen_train_update.py src/train_update.py \
 src/gen_train_backward.py src/train_backward.py src/gen_train_forward.py \
 src/train_forward.py src/train_stream.py src/trainops.py src/modelops.py \
 src/bfops.py src/bfgen.py src/layout.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_train_sample.py \
		--output "$@" --map build/train_sample.map
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

test-training-sampling: runner training-sampling-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) \
		tests/training/test_sampling_fixture.py \
		--runner "$(RUNNER)" --program build/train_sample.bf \
		--model model/model-wide.mgw \
		--transcript reference/expected_train_output.txt \
		--output-dir build/training-sampling \
		--timeout "$(TRAINING_SAMPLING_TIMEOUT)"

test-training-selection-operations: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) \
		tests/training/test_selection_operations.py --runner "$(RUNNER)"

test-training-queue-operations: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) \
		tests/training/test_queue_operations.py --runner "$(RUNNER)"

test-training-preprocess-operations: runner
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) \
		tests/training/test_preprocess_operations.py --runner "$(RUNNER)"

training-full-program: microgpt_train.bf

microgpt_train.bf: src/gen_microgpt_train.py src/gen_train_full.py \
 src/train_sample.py src/train_export.py src/train_preprocess.py \
 src/train_select.py src/train_queue.py src/gen_train_update.py \
 src/train_update.py src/gen_train_backward.py src/train_backward.py \
 src/gen_train_forward.py src/train_forward.py src/gen_train.py \
 src/trainops.py src/train_stream.py src/modelops.py src/bfops.py \
 src/bfgen.py src/layout.py
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_microgpt_train.py \
		--output "$@" --map microgpt_train.map
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$@"

test-training-full: verify-input runner training-full-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/training/test_full_fixture.py \
		--runner "$(RUNNER)" --program microgpt_train.bf \
		--dataset "$(TRAIN_DATASET)" \
		--expected-transcript reference/expected_train_output.txt \
		--expected-wide model/model-wide.mgw \
		--expected-f12 model/uniform-f12.mgw \
		--output-dir build/training-full \
		--timeout "$(TRAINING_FULL_TIMEOUT)"

test-training-stream-splitter:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) -m unittest tests.test_split_training_stream

phase2-oracle-bootstrap: bootstrap phase2-oracle-baseline \
 check-training-fixtures check-training-primitive-fixtures \
 test-training-stream-splitter
	@echo "PHASE2_ORACLE_BOOTSTRAP=PASS"

test-runner: runner build/bfi_optimizer_trace build/test_opcode_count
	build/test_opcode_count
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/runner/test_runner.py --runner "$(RUNNER)"
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/runner/test_queue_optimizer.py \
		--runner "$(RUNNER)" --trace-runner build/bfi_optimizer_trace

regen-fixtures:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_fixtures.py

fixtures:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_fixtures.py --check

validation-program: build/model_validate.bf

build/model_validate.bf: src/gen_microgpt.py src/bfgen.py src/layout.py model/uniform-f12.mgwi
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_microgpt.py --mode validation --output "$@" --map build/microgpt.map

test-model-validation: runner fixtures validation-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/model/test_model_validation.py --runner "$(RUNNER)" --program build/model_validate.bf

decode-program: build/model_decode.bf

build/model_decode.bf: src/gen_microgpt.py src/bfops.py src/bfgen.py src/layout.py model/uniform-f12.mgwi
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_microgpt.py --mode decode --output "$@" --map build/model_decode.map

decode-fixture:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_decode_fixture.py --output-dir build/model_decode

test-model-decode: runner decode-program decode-fixture
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/model/test_model_decode.py --runner "$(RUNNER)" --program build/model_decode.bf --model "$(MODEL)" --expected build/model_decode/expected.bin

trace-program: build/trace/$(TRACE_STAGE).bf

build/trace/%.bf: src/gen_microgpt.py src/modelops.py src/bfops.py src/bfgen.py src/layout.py model/uniform-f12.mgwi
	@mkdir -p build/trace
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_microgpt.py --mode trace --stage "$*" --output "$@" --map "build/trace/$*.map"

build/trace/aodynamic1.bf: src/gen_attention_position1.py src/modelops.py src/bfops.py src/bfgen.py src/layout.py reference/trace.txt
	@mkdir -p build/trace
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_attention_position1.py --output "$@" --map build/trace/aodynamic1.map

trace-fixture: build/trace/$(TRACE_STAGE).expected

build/trace/%.expected: tools/make_trace_fixture.py reference/trace.txt
	@mkdir -p build/trace
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_trace_fixture.py --stage "$*" --output "$@"

build/trace/name0.expected: tools/make_name_fixture.py expected_output.txt
	@mkdir -p build/trace
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_name_fixture.py --output "$@"

build/trace/boundary0.expected: reference/expected_boundary0.bin
	@mkdir -p build/trace
	cp "$<" "$@"

test-model-trace: runner trace-program trace-fixture
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/model/test_model_decode.py --runner "$(RUNNER)" --program build/trace/$(TRACE_STAGE).bf --model "$(MODEL)" --expected build/trace/$(TRACE_STAGE).expected --timeout "$(TRACE_TIMEOUT)"

test-model-traces:
	@for stage in $(TRACE_STAGES); do \
		$(MAKE) TRACE_STAGE="$$stage" TRACE_TIMEOUT=600 test-model-trace || exit 1; \
	done

test-model-name:
	$(MAKE) TRACE_STAGE=name0 TRACE_TIMEOUT=3600 test-model-trace

test-attention-position1:
	$(MAKE) TRACE_STAGE=aodynamic1 TRACE_TIMEOUT=300 test-model-trace

test-boundary0: check-boundary-fixture
	$(MAKE) TRACE_STAGE=boundary0 TRACE_TIMEOUT=7200 test-model-trace

primitives-program: build/primitives.bf

build/primitives.bf: src/gen_primitives.py src/bfops.py src/bfgen.py
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_primitives.py --output "$@"

primitive-oracle: build/primitive_oracle

build/primitive_oracle: tests/primitives/oracle.c reference/fp_math.h
	@mkdir -p build
	$(CC) $(CFLAGS) -o "$@" tests/primitives/oracle.c

test-primitives-smoke: runner primitive-oracle primitives-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/primitives/test_primitives.py --runner "$(RUNNER)" --oracle build/primitive_oracle --program build/primitives.bf

test-primitives-reference: runner primitive-oracle primitives-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/primitives/test_primitives.py --runner "$(RUNNER)" --oracle build/primitive_oracle --program build/primitives.bf --reference reference/bfi_ref.py

primitive-fixtures: primitive-oracle
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_primitive_fixtures.py --oracle build/primitive_oracle --output-dir build/primitives

test-primitives: runner primitives-program primitive-fixtures
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/primitives/test_vector_fixture.py --runner "$(RUNNER)" --program build/primitives.bf --fixture-dir build/primitives --timeout "$(PRIMITIVE_TIMEOUT)" --jobs "$(PRIMITIVE_JOBS)"

benchmark-primitives: runner primitive-oracle primitives-program
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/benchmark_primitives.py --runner "$(RUNNER)" --oracle build/primitive_oracle --program build/primitives.bf

boundary-oracle: build/boundary_oracle

build/boundary_oracle: reference/microgpt_int.c reference/fp_math.h reference/boundary_main.c
	@mkdir -p build
	$(CC) $(CFLAGS) -Wno-unused-variable -Wno-unused-function -DMGPT_NO_MAIN -DMGPT_NO_TRAIN -DMGPT_PACKED_F12 -DMGPT_OBSERVE_LOGITS -o "$@" reference/microgpt_int.c reference/boundary_main.c

regen-boundary-fixture: boundary-oracle
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_boundary_fixture.py --oracle build/boundary_oracle

check-boundary-fixture: boundary-oracle
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_boundary_fixture.py --oracle build/boundary_oracle --check

hardening-oracle: build/bf_output_oracle

build/bf_output_oracle: reference/microgpt_int.c reference/fp_math.h reference/bf_output_main.c
	@mkdir -p build
	$(CC) $(CFLAGS) -Wno-unused-variable -Wno-unused-function -DMGPT_NO_MAIN -DMGPT_NO_TRAIN -DMGPT_PACKED_F12 -DMGPT_OBSERVE_LOGITS -o "$@" reference/microgpt_int.c reference/bf_output_main.c

regen-hardening-fixture: fixtures hardening-oracle
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_hardening_fixture.py --oracle build/bf_output_oracle

check-hardening-fixture: fixtures hardening-oracle
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/make_hardening_fixture.py --oracle build/bf_output_oracle --check

phase1-diagnostics: bootstrap test-runner test-model-validation test-model-decode test-primitives test-primitives-reference test-model-traces test-attention-position1 test-model-name test-boundary0 check-hardening-fixture
	@echo "PHASE1_DIAGNOSTICS=PASS"

regen:
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_microgpt.py --mode release --output "$(BF)" --map microgpt.map

verify-generated: artifact
	@mkdir -p build
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) src/gen_microgpt.py --mode release --output build/microgpt.regenerated.bf --map build/microgpt.regenerated.map
	cmp "$(BF)" build/microgpt.regenerated.bf
	cmp microgpt.map build/microgpt.regenerated.map
	@echo "BF_GENERATED=PASS"

artifact:
	@test -f "$(BF)" || { echo "missing $(BF): Phase 1 is not implemented" >&2; exit 1; }
	@test -f microgpt.map || { echo "missing microgpt.map: tape map is not audited" >&2; exit 1; }
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tools/check_bf.py "$(BF)"

runner: $(RUNNER)

build/bfi: runner/bfi.c runner/opcode_count.h
	@mkdir -p build
	$(CC) $(CFLAGS) -o "$@" runner/bfi.c

build/bfi_x86_codegen: runner/bfi_x86_codegen.c runner/bfi.c \
 runner/opcode_count.h
	@mkdir -p build
	$(CC) $(CFLAGS) -o "$@" runner/bfi_x86_codegen.c

build/bfi_x86_runtime.o: runner/bfi_x86_runtime.c
	@mkdir -p build
	$(CC) $(CFLAGS) -fPIC -c -o "$@" runner/bfi_x86_runtime.c

build/bfi_x86: tools/bfi_x86_runner.py build/bfi_x86_codegen \
 build/bfi_x86_runtime.o build/bfi
	@mkdir -p build
	cp tools/bfi_x86_runner.py "$@"
	chmod 0755 "$@"

native-runner: build/bfi_x86

test-native-runner: native-runner
	$(MAKE) --no-print-directory test-runner RUNNER=build/bfi_x86
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/runner/test_bfi_x86_memo.py \
		--baseline build/bfi --candidate build/bfi_x86 \
		--cases "$(NATIVE_X86_FUZZ_CASES)"
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/runner/test_bfi_x86_cache.py \
		--runner build/bfi_x86 --codegen build/bfi_x86_codegen \
		--runtime build/bfi_x86_runtime.o
	PYTHONDONTWRITEBYTECODE=1 $(PYTHON) tests/runner/test_bfi_x86_counter.py \
		--runner build/bfi_x86 --codegen build/bfi_x86_codegen \
		--runtime build/bfi_x86_runtime.o \
		--cache build/bfi_x86_counter_cache

build/bfi_optimizer_trace: runner/bfi.c runner/opcode_count.h
	@mkdir -p build
	$(CC) $(CFLAGS) -DBFI_TRACE_OPTIMIZATIONS -o "$@" runner/bfi.c

build/test_opcode_count: tests/runner/test_opcode_count.c runner/opcode_count.h
	@mkdir -p build
	$(CC) $(CFLAGS) -o "$@" tests/runner/test_opcode_count.c

verify-positive: bootstrap artifact runner
	@mkdir -p build
	$(RUNNER) $(RUNNER_FLAGS) "$(BF)" < "$(MODEL)" > build/actual_output.txt 2> build/positive.stats
	$(PYTHON) tools/check_stats.py build/positive.stats
	cmp expected_output.txt build/actual_output.txt

verify-negative: bootstrap artifact runner
	@mkdir -p build
	$(RUNNER) $(RUNNER_FLAGS) "$(BF)" < "$(CORRUPT_MODEL)" > build/actual_corrupt_output.txt 2> build/negative.stats
	$(PYTHON) tools/check_stats.py build/negative.stats
	cmp reference/expected_corrupt_output.txt build/actual_corrupt_output.txt

verify-hardening: bootstrap artifact runner check-hardening-fixture
	@mkdir -p build
	$(RUNNER) $(RUNNER_FLAGS) "$(BF)" < "$(RNG_MUTATED_MODEL)" > build/actual_rng_mutated_output.txt 2> build/rng_mutated.stats
	$(PYTHON) tools/check_stats.py build/rng_mutated.stats
	cmp reference/expected_rng_mutated_output.txt build/actual_rng_mutated_output.txt

verify-malformed: bootstrap artifact runner fixtures
	@mkdir -p build
	$(RUNNER) $(RUNNER_FLAGS) "$(BF)" < "$(MALFORMED_MODEL)" > build/actual_model_error.txt 2> build/malformed.stats
	$(PYTHON) tools/check_stats.py build/malformed.stats
	cmp reference/expected_model_error.txt build/actual_model_error.txt

verify: phase1-diagnostics verify-generated artifact runner check-hardening-fixture verify-malformed
	$(MAKE) --no-print-directory -j3 verify-positive verify-negative verify-hardening
	@echo "BF_VERIFY=PASS"

# Preserve outputs and statistics, but reclaim each reproducible intermediate
# Brainfuck source only after its exact gate succeeds.  This keeps the strict
# sequence runnable without requiring space for every multi-gigabyte artifact
# at once; a failed artifact remains available for diagnosis.
verify-train:
	$(MAKE) --no-print-directory phase2-oracle-bootstrap
	$(MAKE) --no-print-directory test-training-primitives-smoke
	$(MAKE) --no-print-directory test-training-primitives
	$(RM) build/training_primitives.bf
	$(MAKE) --no-print-directory test-training-dataset-small
	$(MAKE) --no-print-directory test-training-dataset
	$(RM) build/train_dataset.bf build/train_dataset.map
	$(MAKE) --no-print-directory test-training-shuffle-small
	$(MAKE) --no-print-directory test-training-shuffle-u16
	$(MAKE) --no-print-directory test-training-shuffle
	$(RM) build/train_shuffle.bf build/train_shuffle.map
	$(MAKE) --no-print-directory test-training-tokenizer-small
	$(MAKE) --no-print-directory test-training-tokenizer
	$(RM) build/train_tokenizer.bf build/train_tokenizer.map
	$(MAKE) --no-print-directory test-training-init-small
	$(MAKE) --no-print-directory test-training-init-radix
	$(MAKE) --no-print-directory test-training-init
	$(RM) build/train_parameter_init.bf build/train_parameter_init.map
	$(MAKE) --no-print-directory test-training-forward-operations
	$(MAKE) --no-print-directory test-training-forward
	$(RM) build/train_forward.bf build/train_forward.map
	$(MAKE) --no-print-directory test-training-backward-operations
	$(MAKE) --no-print-directory test-training-backward
	$(RM) build/train_backward.bf build/train_backward.map
	$(MAKE) --no-print-directory test-training-update-operations
	$(MAKE) --no-print-directory test-training-update
	$(RM) build/train_update.bf build/train_update.map
	$(MAKE) --no-print-directory test-training-stream-operations
	$(MAKE) --no-print-directory test-training-export-operations
	$(MAKE) --no-print-directory test-training-sampling-operations
	$(MAKE) --no-print-directory test-training-selection-operations
	$(MAKE) --no-print-directory test-training-queue-operations
	$(MAKE) --no-print-directory test-training-preprocess-operations
	$(MAKE) --no-print-directory test-training-stop1
	$(RM) build/train_stop_0001.bf build/train_stop_0001.map
	$(MAKE) --no-print-directory test-training-stop20
	$(RM) build/train_stop_0020.bf build/train_stop_0020.map
	$(MAKE) --no-print-directory test-training-sampling
	$(RM) build/train_sample.bf build/train_sample.map
	$(MAKE) --no-print-directory test-training-full
	@echo "BF_TRAIN_VERIFY=PASS"

clean:
	@rm -rf build
