/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Nenad Mićić */
/* Generic strict-BF8 x86-64 native-code runtime. */

#define _POSIX_C_SOURCE 200809L

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define TAPE_CELLS ((size_t)4194304)
#define MEMO_CAPACITY ((size_t)512)
#define MEMO_MAX_SPAN ((size_t)2048)
#define MEMO_WARMUP UINT64_C(8)
#define MEMO_BUDGET ((size_t)256 * 1024 * 1024)

enum {
    JIT_OK = 0,
    JIT_POINTER_UNDERFLOW = 1,
    JIT_POINTER_OVERFLOW = 2,
    JIT_INPUT_ERROR = 3,
    JIT_OUTPUT_ERROR = 4,
    JIT_COUNTER_OVERFLOW = 5,
    JIT_QUEUE_ERROR = 6
};

typedef struct {
    uint8_t *tape;
    uint64_t count_low;
    uint64_t count_high;
    size_t pointer;
    size_t max_cell;
} jit_state;

typedef struct {
    int32_t direction;
    int32_t region_offset;
    uint32_t length;
    uint32_t stride;
    int32_t min_offset;
    int32_t max_offset;
    uint64_t base_opcodes;
    uint64_t clear_iteration_opcodes;
    uint64_t move_iteration_opcodes;
} jit_queue;

typedef struct memo_cache memo_cache;

typedef struct {
    int32_t minimum_offset;
    int32_t maximum_offset;
    uint32_t offset_count;
    uint32_t reserved;
    const int32_t *offsets;
    memo_cache *cache;
    uint64_t calls;
} jit_memo;

struct memo_cache {
    size_t span;
    uint8_t *valid;
    uint64_t *hashes;
    uint64_t *count_low;
    uint64_t *count_high;
    uint8_t *keys;
    uint8_t *values;
};

typedef struct {
    jit_memo *memo;
    size_t base;
    uint64_t count_low;
    uint64_t count_high;
    uint8_t key[MEMO_MAX_SPAN];
} memo_capture;

_Static_assert(offsetof(jit_state, tape) == 0, "jit_state tape offset");
_Static_assert(offsetof(jit_state, count_low) == 8, "jit_state low offset");
_Static_assert(offsetof(jit_state, count_high) == 16, "jit_state high offset");
_Static_assert(offsetof(jit_state, pointer) == 24, "jit_state pointer offset");
_Static_assert(offsetof(jit_state, max_cell) == 32, "jit_state max offset");
_Static_assert(sizeof(jit_queue) == 48, "jit_queue assembly layout");
_Static_assert(offsetof(jit_memo, offsets) == 16, "jit_memo offsets");
_Static_assert(offsetof(jit_memo, cache) == 24, "jit_memo cache");
_Static_assert(offsetof(jit_memo, calls) == 32, "jit_memo calls");
_Static_assert(sizeof(jit_memo) == 40, "jit_memo assembly layout");

extern int bf_execute(jit_state *state);

static size_t memo_allocated;
static memo_capture *memo_captures;
static size_t memo_capture_count;
static size_t memo_capture_capacity;

static int count_add(jit_state *state, uint64_t low, uint64_t high)
{
    uint64_t before = state->count_low;
    state->count_low += low;
    uint64_t carry = state->count_low < before;
    before = state->count_high;
    state->count_high += high;
    if (state->count_high < before) return -1;
    before = state->count_high;
    state->count_high += carry;
    return state->count_high < before ? -1 : 0;
}

static int count_product(jit_state *state, uint64_t left, uint64_t right)
{
    uint64_t left_low = (uint32_t)left, left_high = left >> 32;
    uint64_t right_low = (uint32_t)right, right_high = right >> 32;
    uint64_t p00 = left_low * right_low;
    uint64_t p01 = left_low * right_high;
    uint64_t p10 = left_high * right_low;
    uint64_t p11 = left_high * right_high;
    uint64_t low = p00, before = low;
    low += p01 << 32;
    uint64_t carry_one = low < before;
    before = low;
    low += p10 << 32;
    uint64_t carry_two = low < before;
    uint64_t high = p11 + (p01 >> 32) + (p10 >> 32) +
                    carry_one + carry_two;
    return count_add(state, low, high);
}

static uint64_t memo_hash(const uint8_t *bytes, size_t length)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t index = 0; index < length; ++index) {
        hash ^= bytes[index];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static memo_cache *allocate_memo_cache(size_t span)
{
    if (span == 0 || span > MEMO_MAX_SPAN) return NULL;
    size_t snapshots = MEMO_CAPACITY * span;
    size_t bytes = sizeof(memo_cache) + MEMO_CAPACITY +
                   3 * MEMO_CAPACITY * sizeof(uint64_t) +
                   2 * snapshots;
    if (bytes > MEMO_BUDGET - memo_allocated) return NULL;
    memo_cache *cache = calloc(1, sizeof(*cache));
    if (!cache) return NULL;
    cache->span = span;
    cache->valid = calloc(MEMO_CAPACITY, 1);
    cache->hashes = calloc(MEMO_CAPACITY, sizeof(*cache->hashes));
    cache->count_low = calloc(MEMO_CAPACITY, sizeof(*cache->count_low));
    cache->count_high = calloc(MEMO_CAPACITY, sizeof(*cache->count_high));
    cache->keys = calloc(snapshots, 1);
    cache->values = calloc(snapshots, 1);
    if (!cache->valid || !cache->hashes || !cache->count_low ||
        !cache->count_high || !cache->keys || !cache->values) {
        free(cache->valid);
        free(cache->hashes);
        free(cache->count_low);
        free(cache->count_high);
        free(cache->keys);
        free(cache->values);
        free(cache);
        return NULL;
    }
    memo_allocated += bytes;
    return cache;
}

static int push_memo_capture(memo_capture capture)
{
    if (memo_capture_count == memo_capture_capacity) {
        size_t next = memo_capture_capacity ? memo_capture_capacity * 2 : 16;
        if (next < memo_capture_capacity ||
            next > SIZE_MAX / sizeof(*memo_captures))
            return -1;
        memo_capture *grown = realloc(
            memo_captures, next * sizeof(*memo_captures)
        );
        if (!grown) return -1;
        memo_captures = grown;
        memo_capture_capacity = next;
    }
    memo_captures[memo_capture_count++] = capture;
    return 0;
}

int bf_memo_begin(jit_state *state, jit_memo *memo)
{
    if (!memo || memo->offset_count == 0 ||
        memo->offset_count > MEMO_MAX_SPAN || !memo->offsets)
        return 0;
    ++memo->calls;
    int64_t base = (int64_t)state->pointer;
    int64_t minimum = base + memo->minimum_offset;
    int64_t maximum = base + memo->maximum_offset;
    if (minimum < 0 || maximum >= (int64_t)TAPE_CELLS ||
        (uint64_t)maximum > state->max_cell)
        return 0;
    if (!memo->cache && memo->calls >= MEMO_WARMUP)
        memo->cache = allocate_memo_cache(memo->offset_count);
    memo_cache *cache = memo->cache;
    if (!cache) return 0;

    uint8_t snapshot[MEMO_MAX_SPAN];
    for (size_t index = 0; index < memo->offset_count; ++index)
        snapshot[index] = state->tape[(size_t)(
            base + memo->offsets[index]
        )];
    uint64_t hash = memo_hash(snapshot, cache->span);
    size_t slot = (size_t)hash & (MEMO_CAPACITY - 1);
    size_t offset = slot * cache->span;
    if (cache->valid[slot] && cache->hashes[slot] == hash &&
        memcmp(cache->keys + offset, snapshot, cache->span) == 0) {
        if (count_add(
                state, cache->count_low[slot], cache->count_high[slot]
            ) != 0)
            return -1;
        for (size_t index = 0; index < memo->offset_count; ++index)
            state->tape[(size_t)(base + memo->offsets[index])] =
                cache->values[offset + index];
        return 1;
    }

    memo_capture capture = {0};
    capture.memo = memo;
    capture.base = state->pointer;
    capture.count_low = state->count_low;
    capture.count_high = state->count_high;
    memcpy(capture.key, snapshot, cache->span);
    if (push_memo_capture(capture) != 0) return 0;
    return 0;
}

int bf_memo_finish(jit_state *state, jit_memo *memo)
{
    if (memo_capture_count == 0) return 0;
    memo_capture *capture = &memo_captures[memo_capture_count - 1];
    if (capture->memo != memo) return 0;
    memo_cache *cache = memo->cache;
    if (!cache || state->pointer != capture->base) return 0;
    uint64_t delta_low = state->count_low - capture->count_low;
    uint64_t borrow = state->count_low < capture->count_low;
    uint64_t delta_high = state->count_high -
                          capture->count_high - borrow;
    uint64_t hash = memo_hash(capture->key, cache->span);
    size_t slot = (size_t)hash & (MEMO_CAPACITY - 1);
    size_t offset = slot * cache->span;
    cache->valid[slot] = 1;
    cache->hashes[slot] = hash;
    cache->count_low[slot] = delta_low;
    cache->count_high[slot] = delta_high;
    memcpy(cache->keys + offset, capture->key, cache->span);
    int64_t base = (int64_t)capture->base;
    for (size_t index = 0; index < memo->offset_count; ++index)
        cache->values[offset + index] = state->tape[(size_t)(
            base + memo->offsets[index]
        )];
    --memo_capture_count;
    return 0;
}

int bf_native_input(uint8_t *tape, size_t pointer)
{
    int value = fgetc(stdin);
    if (value == EOF && ferror(stdin)) return JIT_INPUT_ERROR;
    tape[pointer] = value == EOF ? 0 : (uint8_t)value;
    return JIT_OK;
}

int bf_native_output(uint8_t *tape, size_t pointer)
{
    return fputc(tape[pointer], stdout) == EOF
               ? JIT_OUTPUT_ERROR : JIT_OK;
}

int bf_native_queue(jit_state *state, const jit_queue *queue)
{
    if (!queue || (queue->direction != -1 && queue->direction != 1) ||
        queue->stride == 0 || queue->length <= queue->stride)
        return JIT_QUEUE_ERROR;
    int64_t pointer = (int64_t)state->pointer;
    if ((int64_t)queue->min_offset < -pointer)
        return JIT_POINTER_UNDERFLOW;
    if ((int64_t)queue->max_offset >
        (int64_t)(TAPE_CELLS - 1) - pointer)
        return JIT_POINTER_OVERFLOW;
    int64_t region_base = pointer + queue->region_offset;
    if (region_base < 0 ||
        (uint64_t)region_base + queue->length > TAPE_CELLS)
        return JIT_QUEUE_ERROR;

    size_t reached = (size_t)(pointer + queue->max_offset);
    if (reached > state->max_cell) state->max_cell = reached;
    size_t region = (size_t)region_base;
    size_t stride = queue->stride;
    size_t moved = queue->length - stride;
    uint64_t clear_iterations = 0, move_iterations = 0;
    if (queue->direction < 0) {
        for (size_t index = 0; index < stride; ++index)
            clear_iterations += state->tape[region + index];
        for (size_t index = stride; index < queue->length; ++index)
            move_iterations += state->tape[region + index];
    } else {
        for (size_t index = moved; index < queue->length; ++index)
            clear_iterations += state->tape[region + index];
        for (size_t index = 0; index < moved; ++index)
            move_iterations += state->tape[region + index];
    }
    if (count_add(state, queue->base_opcodes, 0) != 0 ||
        count_product(
            state, clear_iterations, queue->clear_iteration_opcodes
        ) != 0 ||
        count_product(
            state, move_iterations, queue->move_iteration_opcodes
        ) != 0)
        return JIT_COUNTER_OVERFLOW;
    if (queue->direction < 0) {
        memmove(
            state->tape + region,
            state->tape + region + stride,
            moved
        );
        memset(state->tape + region + moved, 0, stride);
    } else {
        memmove(
            state->tape + region + stride,
            state->tape + region,
            moved
        );
        memset(state->tape + region, 0, stride);
    }
    return JIT_OK;
}

static void format_count(const jit_state *state, char output[40])
{
    uint32_t limbs[4] = {
        (uint32_t)state->count_low,
        (uint32_t)(state->count_low >> 32),
        (uint32_t)state->count_high,
        (uint32_t)(state->count_high >> 32),
    };
    char reversed[39];
    size_t digits = 0;
    int nonzero;
    do {
        uint64_t remainder = 0;
        nonzero = 0;
        for (size_t index = 4; index-- > 0;) {
            uint64_t current = (remainder << 32) | limbs[index];
            limbs[index] = (uint32_t)(current / 10);
            remainder = current % 10;
            if (limbs[index] != 0) nonzero = 1;
        }
        reversed[digits++] = (char)('0' + remainder);
    } while (nonzero);
    for (size_t index = 0; index < digits; ++index)
        output[index] = reversed[digits - index - 1];
    output[digits] = '\0';
}

static double elapsed_seconds(struct timespec start, struct timespec end)
{
    return (double)(end.tv_sec - start.tv_sec) +
           (double)(end.tv_nsec - start.tv_nsec) / 1000000000.0;
}

static int report_error(int code)
{
    switch (code) {
    case JIT_POINTER_UNDERFLOW:
        fputs("BF_ERROR pointer_underflow: pointer moved before tape\n", stderr);
        return 3;
    case JIT_POINTER_OVERFLOW:
        fputs("BF_ERROR pointer_overflow: pointer moved past tape\n", stderr);
        return 3;
    case JIT_INPUT_ERROR:
        fputs("BF_ERROR io: binary input failed\n", stderr);
        return 4;
    case JIT_OUTPUT_ERROR:
        fputs("BF_ERROR io: binary output failed\n", stderr);
        return 4;
    case JIT_COUNTER_OVERFLOW:
        fputs("BF_ERROR internal: dynamic opcode counter overflow\n", stderr);
        return 5;
    default:
        fputs("BF_ERROR internal: invalid compiled queue shift\n", stderr);
        return 5;
    }
}

int main(void)
{
    jit_state state = {0};
    state.tape = calloc(TAPE_CELLS, 1);
    if (!state.tape) {
        fputs("BF_ERROR internal: cannot allocate exact BF8 tape\n", stderr);
        return 5;
    }
    struct timespec start, end;
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
        free(state.tape);
        fputs("BF_ERROR internal: monotonic clock unavailable\n", stderr);
        return 5;
    }
    int result = bf_execute(&state);
    if (result != JIT_OK) {
        free(state.tape);
        return report_error(result);
    }
    if (fflush(stdout) != 0) {
        free(state.tape);
        fputs("BF_ERROR io: binary output flush failed\n", stderr);
        return 4;
    }
    if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) {
        free(state.tape);
        fputs("BF_ERROR internal: monotonic clock unavailable\n", stderr);
        return 5;
    }
    if (getenv("BF_X86_STATS") != NULL) {
        char count_text[40];
        format_count(&state, count_text);
        fprintf(
            stderr,
            "BF_STATS elapsed_seconds=%.9f executed_opcodes=%s max_cell=%zu\n",
            elapsed_seconds(start, end), count_text, state.max_cell
        );
    }
    free(state.tape);
    return 0;
}
