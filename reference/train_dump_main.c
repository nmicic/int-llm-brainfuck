/*
 * SPDX-License-Identifier: Apache-2.0
 * Copyright (c) 2026 Nenad Mićić
 *
 * Deterministic short-run training snapshot driver.  Including the pinned C
 * implementation keeps every static training primitive in the same
 * translation unit without copying transformer arithmetic into this driver.
 */
#define MGPT_NO_MAIN
#include "microgpt_int.c"

#include <errno.h>

#define SNAPSHOT_VERSION 1U
#define SNAPSHOT_STAGE_FORWARD 1U
#define SNAPSHOT_STAGE_GRADIENTS 2U
#define SNAPSHOT_STAGE_POST_STEP 3U
#define SNAPSHOT_ARRAY_PARAMETER 1U
#define SNAPSHOT_ARRAY_GRADIENT 2U
#define SNAPSHOT_ARRAY_ADAM_M 3U
#define SNAPSHOT_ARRAY_ADAM_V 4U
#define SNAPSHOT_SCHEDULE_STEPS 5000
#define SNAPSHOT_PARAMETER_COUNT 14272

_Static_assert(N_LAYER == 1, "snapshot array order is pinned for one layer");
_Static_assert(MGPT_NUM_WEIGHTS == 9, "snapshot schema requires nine weights");

static int write_u32(FILE *stream, uint32_t value) {
    uint8_t bytes[4];
    for (int i = 0; i < 4; i++) bytes[i] = (uint8_t)(value >> (8 * i));
    return fwrite(bytes, 1, sizeof(bytes), stream) == sizeof(bytes) ? 0 : -1;
}

static int write_u64(FILE *stream, uint64_t value) {
    uint8_t bytes[8];
    for (int i = 0; i < 8; i++) bytes[i] = (uint8_t)(value >> (8 * i));
    return fwrite(bytes, 1, sizeof(bytes), stream) == sizeof(bytes) ? 0 : -1;
}

static int write_array(FILE *stream, uint32_t tensor_index, uint32_t kind,
                       const fixed_t *values, uint64_t count) {
    if (write_u32(stream, tensor_index) != 0 ||
        write_u32(stream, kind) != 0 || write_u64(stream, count) != 0)
        return -1;
    for (uint64_t i = 0; i < count; i++) {
        if (write_u64(stream, (uint64_t)values[i]) != 0) return -1;
    }
    return 0;
}

static int snapshot_arrays(mgpt_tensor_t tensors[MGPT_NUM_WEIGHTS],
                           fixed_t *gradients[MGPT_NUM_WEIGHTS],
                           fixed_t *moments[MGPT_NUM_WEIGHTS],
                           fixed_t *velocities[MGPT_NUM_WEIGHTS]) {
    int count = mgpt_tensor_table(tensors);
    if (count != MGPT_NUM_WEIGHTS) return -1;

    fixed_t *gradient_order[MGPT_NUM_WEIGHTS] = {
        d_wte, d_wpe, d_lm_head, d_attn_wq[0], d_attn_wk[0],
        d_attn_wv[0], d_attn_wo[0], d_mlp_fc1[0], d_mlp_fc2[0],
    };
    fixed_t *moment_order[MGPT_NUM_WEIGHTS] = {
        adam_m_wte, adam_m_wpe, adam_m_lm, adam_m_wq[0], adam_m_wk[0],
        adam_m_wv[0], adam_m_wo[0], adam_m_fc1[0], adam_m_fc2[0],
    };
    fixed_t *velocity_order[MGPT_NUM_WEIGHTS] = {
        adam_v_wte, adam_v_wpe, adam_v_lm, adam_v_wq[0], adam_v_wk[0],
        adam_v_wv[0], adam_v_wo[0], adam_v_fc1[0], adam_v_fc2[0],
    };
    memcpy(gradients, gradient_order, sizeof(gradient_order));
    memcpy(moments, moment_order, sizeof(moment_order));
    memcpy(velocities, velocity_order, sizeof(velocity_order));
    return 0;
}

static int write_snapshot(const char *directory, const char *filename,
                          uint32_t stage, uint32_t completed_steps,
                          uint32_t sequence_length, fixed_t loss,
                          fixed_t beta1_pow, fixed_t beta2_pow,
                          fixed_t learning_rate) {
    char path[1024];
    int path_length = snprintf(path, sizeof(path), "%s/%s", directory, filename);
    if (path_length < 0 || (size_t)path_length >= sizeof(path)) {
        fprintf(stderr, "snapshot path is too long\n");
        return -1;
    }

    mgpt_tensor_t tensors[MGPT_NUM_WEIGHTS];
    fixed_t *gradients[MGPT_NUM_WEIGHTS];
    fixed_t *moments[MGPT_NUM_WEIGHTS];
    fixed_t *velocities[MGPT_NUM_WEIGHTS];
    if (snapshot_arrays(tensors, gradients, moments, velocities) != 0) {
        fprintf(stderr, "snapshot tensor table mismatch\n");
        return -1;
    }
    if (num_params != SNAPSHOT_PARAMETER_COUNT) {
        fprintf(stderr, "snapshot parameter count is %d, expected %d\n",
                num_params, SNAPSHOT_PARAMETER_COUNT);
        return -1;
    }

    FILE *stream = fopen(path, "wb");
    if (!stream) {
        fprintf(stderr, "cannot write %s: %s\n", path, strerror(errno));
        return -1;
    }
    int failed = 0;
    failed |= fwrite("BFS2", 1, 4, stream) != 4;
    failed |= write_u32(stream, SNAPSHOT_VERSION) != 0;
    failed |= write_u32(stream, stage) != 0;
    failed |= write_u32(stream, completed_steps) != 0;
    failed |= write_u32(stream, sequence_length) != 0;
    failed |= write_u32(stream, MGPT_NUM_WEIGHTS) != 0;
    failed |= write_u32(stream, SNAPSHOT_PARAMETER_COUNT) != 0;
    failed |= write_u32(stream, MGPT_NUM_WEIGHTS * 4U) != 0;
    failed |= write_u64(stream, (uint64_t)loss) != 0;
    failed |= write_u64(stream, (uint64_t)fp_rng_state) != 0;
    failed |= write_u64(stream, (uint64_t)beta1_pow) != 0;
    failed |= write_u64(stream, (uint64_t)beta2_pow) != 0;
    failed |= write_u64(stream, (uint64_t)learning_rate) != 0;
    failed |= write_u32(stream, SNAPSHOT_SCHEDULE_STEPS) != 0;
    failed |= write_u32(stream, 0) != 0;

    for (uint32_t tensor = 0; !failed && tensor < MGPT_NUM_WEIGHTS; tensor++) {
        uint64_t elements =
            (uint64_t)tensors[tensor].rows * (uint64_t)tensors[tensor].cols;
        failed |= write_array(stream, tensor, SNAPSHOT_ARRAY_PARAMETER,
                              *tensors[tensor].slot, elements) != 0;
        failed |= write_array(stream, tensor, SNAPSHOT_ARRAY_GRADIENT,
                              gradients[tensor], elements) != 0;
        failed |= write_array(stream, tensor, SNAPSHOT_ARRAY_ADAM_M,
                              moments[tensor], elements) != 0;
        failed |= write_array(stream, tensor, SNAPSHOT_ARRAY_ADAM_V,
                              velocities[tensor], elements) != 0;
    }
    failed |= fclose(stream) != 0;
    if (failed) {
        fprintf(stderr, "write error on %s\n", path);
        return -1;
    }
    return 0;
}

static int prepare_training(const char *input_path) {
    fp_math_init();
    fp_rng_state = 42;
    load_dataset(input_path);
    if (num_docs != 32033) {
        fprintf(stderr, "num_docs is %d, expected 32033\n", num_docs);
        return -1;
    }

    int *doc_order = (int *)malloc((size_t)num_docs * sizeof(int));
    char (*docs_tmp)[MAX_DOC_LEN] =
        malloc((size_t)num_docs * (size_t)MAX_DOC_LEN);
    if (!doc_order || !docs_tmp) {
        fprintf(stderr, "out of memory while shuffling dataset\n");
        free(doc_order);
        free(docs_tmp);
        return -1;
    }
    for (int i = 0; i < num_docs; i++) doc_order[i] = i;
    fp_shuffle_ints(doc_order, num_docs);
    for (int i = 0; i < num_docs; i++)
        memcpy(docs_tmp[i], docs[doc_order[i]], MAX_DOC_LEN);
    memcpy(docs, docs_tmp, (size_t)num_docs * (size_t)MAX_DOC_LEN);
    free(docs_tmp);
    free(doc_order);

    build_tokenizer();
    if (vocab_size != 27 || BOS != 26 || num_uchars != 26) {
        fprintf(stderr, "tokenizer config mismatch\n");
        return -1;
    }
    init_params();
    return num_params == SNAPSHOT_PARAMETER_COUNT ? 0 : -1;
}

static int train_short(int stop_after, const char *output_directory) {
    fixed_t lr = FP_ONE / 100;
    fixed_t b1 = FP_ONE * 9 / 10;
    fixed_t b2 = FP_ONE * 95 / 100;
    fixed_t eps = FP_ONE / 100000000;
    fixed_t beta1_pow = FP_ONE;
    fixed_t beta2_pow = FP_ONE;

    for (int step = 0; step < stop_after; step++) {
        char *doc = docs[step % num_docs];
        int doc_len = (int)strlen(doc);
        int tokens[MAX_DOC_LEN + 2];
        tokens[0] = BOS;
        for (int i = 0; i < doc_len; i++) tokens[i + 1] = char_to_id(doc[i]);
        tokens[doc_len + 1] = BOS;
        int n = BLOCK_SIZE < (doc_len + 1) ? BLOCK_SIZE : (doc_len + 1);

        fixed_t loss = gpt_forward(n, tokens);
        if (step == 0 &&
            write_snapshot(output_directory, "first-forward.bfs",
                           SNAPSHOT_STAGE_FORWARD, 0, (uint32_t)n, loss,
                           beta1_pow, beta2_pow, 0) != 0)
            return -1;

        gpt_backward(n, tokens);
        if (step == 0 &&
            write_snapshot(output_directory, "first-gradients.bfs",
                           SNAPSHOT_STAGE_GRADIENTS, 0, (uint32_t)n, loss,
                           beta1_pow, beta2_pow, 0) != 0)
            return -1;

        beta1_pow = fp_mul(beta1_pow, b1);
        beta2_pow = fp_mul(beta2_pow, b2);
        fixed_t b1c = FP_ONE - beta1_pow;
        fixed_t b2c = FP_ONE - beta2_pow;
        fixed_t inv_b1c = fp_div(FP_ONE, b1c);
        fixed_t inv_b2c = fp_div(FP_ONE, b2c);

        /* stop_after bounds this loop only; the schedule remains 5,000. */
        fixed_t angle = fp_div(fp_mul(FP_PI, fp_from_int(step)),
                               fp_from_int(SNAPSHOT_SCHEDULE_STEPS));
        fixed_t cos_value, sin_value;
        fp_sincos(angle, &cos_value, &sin_value);
        fixed_t lr_t = fp_mul(lr, fp_mul(FP_HALF, FP_ONE + cos_value));

        int es = vocab_size * N_EMBD, ps = BLOCK_SIZE * N_EMBD;
        int as = N_EMBD * N_EMBD, ms = MLP_DIM * N_EMBD;
        adam_update(wte, d_wte, adam_m_wte, adam_v_wte, es,
                    lr_t, b1, b2, eps, inv_b1c, inv_b2c);
        adam_update(wpe, d_wpe, adam_m_wpe, adam_v_wpe, ps,
                    lr_t, b1, b2, eps, inv_b1c, inv_b2c);
        adam_update(lm_head, d_lm_head, adam_m_lm, adam_v_lm, es,
                    lr_t, b1, b2, eps, inv_b1c, inv_b2c);
        adam_update(attn_wq[0], d_attn_wq[0], adam_m_wq[0], adam_v_wq[0], as,
                    lr_t, b1, b2, eps, inv_b1c, inv_b2c);
        adam_update(attn_wk[0], d_attn_wk[0], adam_m_wk[0], adam_v_wk[0], as,
                    lr_t, b1, b2, eps, inv_b1c, inv_b2c);
        adam_update(attn_wv[0], d_attn_wv[0], adam_m_wv[0], adam_v_wv[0], as,
                    lr_t, b1, b2, eps, inv_b1c, inv_b2c);
        adam_update(attn_wo[0], d_attn_wo[0], adam_m_wo[0], adam_v_wo[0], as,
                    lr_t, b1, b2, eps, inv_b1c, inv_b2c);
        adam_update(mlp_fc1[0], d_mlp_fc1[0], adam_m_fc1[0], adam_v_fc1[0], ms,
                    lr_t, b1, b2, eps, inv_b1c, inv_b2c);
        adam_update(mlp_fc2[0], d_mlp_fc2[0], adam_m_fc2[0], adam_v_fc2[0], ms,
                    lr_t, b1, b2, eps, inv_b1c, inv_b2c);

        if (step == 0 &&
            write_snapshot(output_directory, "post-step-0001.bfs",
                           SNAPSHOT_STAGE_POST_STEP, 1, (uint32_t)n, loss,
                           beta1_pow, beta2_pow, lr_t) != 0)
            return -1;
        if (step == 19 &&
            write_snapshot(output_directory, "post-step-0020.bfs",
                           SNAPSHOT_STAGE_POST_STEP, 20, (uint32_t)n, loss,
                           beta1_pow, beta2_pow, lr_t) != 0)
            return -1;
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *input_path = NULL;
    const char *output_directory = NULL;
    int stop_after = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--input") == 0 && i + 1 < argc)
            input_path = argv[++i];
        else if (strcmp(argv[i], "--output-dir") == 0 && i + 1 < argc)
            output_directory = argv[++i];
        else if (strcmp(argv[i], "--stop-after") == 0 && i + 1 < argc)
            stop_after = atoi(argv[++i]);
        else {
            fprintf(stderr,
                    "usage: %s --input PATH --stop-after N --output-dir DIR\n",
                    argv[0]);
            return 2;
        }
    }
    if (!input_path || !output_directory || stop_after < 1 || stop_after > 5000) {
        fprintf(stderr, "input/output-dir and stop-after in [1,5000] are required\n");
        return 2;
    }
    if (prepare_training(input_path) != 0) return 1;
    if (train_short(stop_after, output_directory) != 0) return 1;
    printf("TRAIN_DUMP_RESULT=PASS stop_after=%d schedule_denominator=%d\n",
           stop_after, SNAPSHOT_SCHEDULE_STEPS);
    return 0;
}
