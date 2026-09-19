/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Nenad Mićić */
/* Generic optimized interpreter for the repository's pinned BF8 machine. */

#define _POSIX_C_SOURCE 200809L

#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "opcode_count.h"

#define TAPE_CELLS ((size_t)4194304)

enum exit_status {
    STATUS_OK = 0,
    STATUS_SOURCE = 2,
    STATUS_POINTER = 3,
    STATUS_IO = 4,
    STATUS_INTERNAL = 5,
    STATUS_USAGE = 64
};

typedef enum {
    OP_CELL,
    OP_MOVE,
    OP_INPUT,
    OP_OUTPUT,
    OP_JZ,
    OP_JNZ,
    OP_TRANSFER,
    OP_QUEUE_SHIFT,
    OP_LINEAR_BLOCK
} op_kind;

typedef struct {
    int32_t offset;
    uint8_t delta;
} transfer_term;

typedef struct {
    int8_t origin_direction;
    int32_t min_offset;
    int32_t max_offset;
    uint64_t body_opcodes;
    size_t term_count;
    transfer_term *terms;
} transfer_loop;

typedef struct {
    int8_t direction;
    int32_t region_offset;
    uint32_t length;
    uint32_t stride;
    int32_t min_offset;
    int32_t max_offset;
    uint64_t base_opcodes;
    uint64_t clear_iteration_opcodes;
    uint64_t move_iteration_opcodes;
} queue_shift;

typedef struct {
    int32_t final_offset;
    int32_t min_offset;
    int32_t max_offset;
    size_t term_count;
    transfer_term *terms;
} linear_block;

typedef struct {
    op_kind kind;
    int64_t argument;
    int64_t min_prefix;
    int64_t max_prefix;
    uint64_t source_opcodes;
    size_t jump;
    transfer_loop *transfer;
    queue_shift *shift;
    linear_block *linear;
} instruction;

typedef struct {
    instruction *items;
    size_t count;
    size_t capacity;
} instruction_array;

typedef struct {
    size_t instruction_index;
    size_t source_offset;
} bracket_entry;

typedef struct {
    bracket_entry *items;
    size_t count;
    size_t capacity;
} bracket_stack;

static void diagnostic(const char *error_class, const char *detail)
{
    fprintf(stderr, "BF_ERROR %s: %s\n", error_class, detail);
}

static int is_command(unsigned char byte)
{
    return byte == '>' || byte == '<' || byte == '+' || byte == '-' ||
           byte == '.' || byte == ',' || byte == '[' || byte == ']';
}

static int append_instruction(instruction_array *array, instruction value)
{
    if (array->count == array->capacity) {
        size_t next = array->capacity ? array->capacity * 2 : 256;
        if (next < array->capacity || next > SIZE_MAX / sizeof(*array->items))
            return -1;
        instruction *grown = realloc(array->items, next * sizeof(*grown));
        if (!grown) return -1;
        array->items = grown;
        array->capacity = next;
    }
    array->items[array->count++] = value;
    return 0;
}

typedef struct {
    int64_t offset;
    int64_t delta;
} pending_term;

static int compare_pending_terms(const void *left, const void *right)
{
    const pending_term *a = left, *b = right;
    return (a->offset > b->offset) - (a->offset < b->offset);
}

static int int64_add_overflows(int64_t left, int64_t right)
{
    if (right > 0) return left > INT64_MAX - right;
    if (right < 0) return left < INT64_MIN - right;
    return 0;
}

static transfer_loop *recognize_compiled_transfer(
    const instruction_array *program, size_t opening, size_t closing)
{
    int64_t relative = 0, minimum = 0, maximum = 0;
    uint64_t body_opcodes = 0;
    size_t candidate_count = 0;
    for (size_t i = opening + 1; i < closing; ++i) {
        const instruction *op = &program->items[i];
        if (UINT64_MAX - body_opcodes < op->source_opcodes) return NULL;
        body_opcodes += op->source_opcodes;
        if (op->kind == OP_MOVE) {
            if (int64_add_overflows(relative, op->min_prefix) ||
                int64_add_overflows(relative, op->max_prefix) ||
                int64_add_overflows(relative, op->argument))
                return NULL;
            int64_t reached_min = relative + op->min_prefix;
            int64_t reached_max = relative + op->max_prefix;
            if (reached_min < minimum) minimum = reached_min;
            if (reached_max > maximum) maximum = reached_max;
            relative += op->argument;
        } else if (op->kind == OP_CELL) {
            ++candidate_count;
        } else {
            return NULL;
        }
        if (minimum < INT32_MIN || maximum > INT32_MAX) return NULL;
    }
    if (relative != 0) return NULL;

    pending_term *pending = calloc(candidate_count ? candidate_count : 1,
                                   sizeof(*pending));
    if (!pending) return NULL;
    relative = 0;
    size_t candidate = 0;
    for (size_t i = opening + 1; i < closing; ++i) {
        const instruction *op = &program->items[i];
        if (op->kind == OP_MOVE) {
            relative += op->argument;
        } else {
            pending[candidate].offset = relative;
            pending[candidate].delta = op->argument;
            ++candidate;
        }
    }
    qsort(pending, candidate_count, sizeof(*pending), compare_pending_terms);
    size_t combined_count = 0;
    for (size_t i = 0; i < candidate_count; ++i) {
        if (combined_count &&
            pending[combined_count - 1].offset == pending[i].offset) {
            pending[combined_count - 1].delta += pending[i].delta;
        } else {
            pending[combined_count++] = pending[i];
        }
    }
    int origin_mod = 0;
    for (size_t i = 0; i < combined_count; ++i)
        if (pending[i].offset == 0)
            origin_mod = (int)(pending[i].delta & 255);
    int direction;
    if (origin_mod == 255) direction = -1;
    else if (origin_mod == 1) direction = 1;
    else { free(pending); return NULL; }

    size_t term_count = 0;
    for (size_t i = 0; i < combined_count; ++i)
        if (pending[i].offset != 0 && (pending[i].delta & 255) != 0)
            ++term_count;
    transfer_loop *loop = calloc(1, sizeof(*loop));
    transfer_term *terms = calloc(term_count ? term_count : 1, sizeof(*terms));
    if (!loop || !terms) {
        free(loop); free(terms); free(pending);
        return NULL;
    }
    size_t term = 0;
    for (size_t i = 0; i < combined_count; ++i) {
        int64_t offset = pending[i].offset;
        int delta = (int)(pending[i].delta & 255);
        if (offset != 0 && delta != 0) {
            terms[term].offset = (int32_t)offset;
            terms[term].delta = (uint8_t)delta;
            ++term;
        }
    }
    free(pending);
    loop->origin_direction = (int8_t)direction;
    loop->min_offset = (int32_t)minimum;
    loop->max_offset = (int32_t)maximum;
    loop->body_opcodes = body_opcodes;
    loop->term_count = term_count;
    loop->terms = terms;
    return loop;
}

static int is_clear_transfer(const instruction *op, uint64_t *factor)
{
    const transfer_loop *loop = op->transfer;
    if (op->kind != OP_TRANSFER || !loop || loop->origin_direction != -1 ||
        loop->min_offset != 0 || loop->max_offset != 0 ||
        loop->term_count != 0 || loop->body_opcodes == UINT64_MAX)
        return 0;
    *factor = loop->body_opcodes + 1;
    return 1;
}

static int is_queue_boundary(const instruction *op)
{
    /* The emitted "+-" identity may coalesce with an adjacent cell run. */
    return op->kind == OP_CELL && op->source_opcodes >= 2;
}

static int is_move_transfer(const instruction *op, int32_t offset,
                            uint64_t *factor)
{
    const transfer_loop *loop = op->transfer;
    int32_t expected_min = offset < 0 ? offset : 0;
    int32_t expected_max = offset > 0 ? offset : 0;
    if (op->kind != OP_TRANSFER || !loop || loop->origin_direction != -1 ||
        loop->min_offset != expected_min ||
        loop->max_offset != expected_max || loop->term_count != 1 ||
        loop->terms[0].offset != offset || loop->terms[0].delta != 1 ||
        loop->body_opcodes == UINT64_MAX)
        return 0;
    *factor = loop->body_opcodes + 1;
    return 1;
}

static int queue_metadata(const instruction_array *program, size_t start,
                          size_t end, queue_shift *shift)
{
    int64_t relative = 0, minimum = 0, maximum = 0;
    uint64_t base_opcodes = 0;
    for (size_t i = start; i < end; ++i) {
        const instruction *op = &program->items[i];
        uint64_t addition;
        if (op->kind == OP_MOVE) {
            if (int64_add_overflows(relative, op->min_prefix) ||
                int64_add_overflows(relative, op->max_prefix) ||
                int64_add_overflows(relative, op->argument))
                return -1;
            int64_t reached_min = relative + op->min_prefix;
            int64_t reached_max = relative + op->max_prefix;
            if (reached_min < minimum) minimum = reached_min;
            if (reached_max > maximum) maximum = reached_max;
            relative += op->argument;
            addition = op->source_opcodes;
        } else if (op->kind == OP_TRANSFER && op->transfer) {
            if (int64_add_overflows(relative,
                                    op->transfer->min_offset) ||
                int64_add_overflows(relative,
                                    op->transfer->max_offset))
                return -1;
            int64_t reached_min = relative + op->transfer->min_offset;
            int64_t reached_max = relative + op->transfer->max_offset;
            if (reached_min < minimum) minimum = reached_min;
            if (reached_max > maximum) maximum = reached_max;
            addition = 1;
        } else {
            return -1;
        }
        if (UINT64_MAX - base_opcodes < addition) return -1;
        base_opcodes += addition;
    }
    if (relative != 0 || minimum < INT32_MIN || maximum > INT32_MAX)
        return -1;
    shift->min_offset = (int32_t)minimum;
    shift->max_offset = (int32_t)maximum;
    shift->base_opcodes = base_opcodes;
    return 0;
}

static queue_shift *recognize_left_shift(const instruction_array *program,
                                         size_t start, size_t *end_out)
{
    if (start + 5 >= program->count ||
        program->items[start].kind != OP_MOVE)
        return NULL;
    size_t cursor = start + 1;
    uint64_t clear_factor, move_factor;
    if (!is_clear_transfer(&program->items[cursor], &clear_factor) ||
        program->items[cursor + 1].kind != OP_MOVE ||
        program->items[cursor + 1].argument < 2 ||
        program->items[cursor + 1].argument > INT32_MAX)
        return NULL;
    uint32_t stride = (uint32_t)program->items[cursor + 1].argument;
    if (program->items[cursor + 1].min_prefix != 0 ||
        program->items[cursor + 1].max_prefix != (int64_t)stride ||
        program->items[cursor + 1].source_opcodes != stride ||
        !is_move_transfer(&program->items[cursor + 2],
                          -(int32_t)stride, &move_factor))
        return NULL;

    uint32_t moved = 0;
    for (;;) {
        uint64_t current_clear, current_move;
        if (cursor + 2 >= program->count ||
            !is_clear_transfer(&program->items[cursor], &current_clear) ||
            current_clear != clear_factor ||
            program->items[cursor + 1].kind != OP_MOVE ||
            program->items[cursor + 1].argument != (int64_t)stride ||
            program->items[cursor + 1].min_prefix != 0 ||
            program->items[cursor + 1].max_prefix != (int64_t)stride ||
            program->items[cursor + 1].source_opcodes != stride ||
            !is_move_transfer(&program->items[cursor + 2],
                              -(int32_t)stride, &current_move) ||
            current_move != move_factor || moved == UINT32_MAX) {
            return NULL;
        }
        ++moved;
        cursor += 3;
        if (cursor >= program->count ||
            program->items[cursor].kind != OP_MOVE ||
            program->items[cursor].argument != -((int64_t)stride - 1))
            return NULL;
        const instruction *between = &program->items[cursor];
        if (between->source_opcodes == (uint64_t)stride + 1 &&
            between->min_prefix == -((int64_t)stride - 1) &&
            between->max_prefix == 1) {
            ++cursor;
            continue;
        }
        if (between->source_opcodes == (uint64_t)stride - 1 &&
            between->min_prefix == -((int64_t)stride - 1) &&
            between->max_prefix == 0) {
            ++cursor;
            break;
        }
        return NULL;
    }

    for (uint32_t offset = 0; offset < stride; ++offset) {
        uint64_t current_clear;
        if (cursor >= program->count ||
            !is_clear_transfer(&program->items[cursor], &current_clear) ||
            current_clear != clear_factor) {
            return NULL;
        }
        ++cursor;
        if (offset + 1 < stride) {
            if (cursor >= program->count ||
                program->items[cursor].kind != OP_MOVE ||
                program->items[cursor].argument != 1 ||
                program->items[cursor].min_prefix != 0 ||
                program->items[cursor].max_prefix != 1 ||
                program->items[cursor].source_opcodes != 1) {
                return NULL;
            }
            ++cursor;
        }
    }
    if (cursor >= program->count ||
        program->items[cursor].kind != OP_MOVE) {
        return NULL;
    }
    ++cursor;
    if (cursor >= program->count ||
        !is_queue_boundary(&program->items[cursor])) {
        return NULL;
    }

    uint64_t length = (uint64_t)moved + stride;
    if (length > UINT32_MAX ||
        program->items[start].argument < INT32_MIN ||
        program->items[start].argument > INT32_MAX) {
        return NULL;
    }
    queue_shift *shift = calloc(1, sizeof(*shift));
    if (!shift) return NULL;
    shift->direction = -1;
    shift->region_offset = (int32_t)program->items[start].argument;
    shift->length = (uint32_t)length;
    shift->stride = stride;
    shift->clear_iteration_opcodes = clear_factor;
    shift->move_iteration_opcodes = move_factor;
    if (queue_metadata(program, start, cursor, shift) != 0) {
        free(shift);
        return NULL;
    }
    *end_out = cursor;
    return shift;
}

static queue_shift *recognize_right_shift(const instruction_array *program,
                                          size_t start, size_t *end_out)
{
    if (start + 4 >= program->count ||
        program->items[start].kind != OP_MOVE)
        return NULL;
    size_t cursor = start + 1;
    uint64_t clear_factor, move_factor;
    if (!is_clear_transfer(&program->items[cursor], &clear_factor) ||
        program->items[cursor + 1].kind != OP_MOVE ||
        program->items[cursor + 1].argument > -2 ||
        program->items[cursor + 1].argument < -(int64_t)INT32_MAX)
        return NULL;
    uint32_t stride = (uint32_t)-program->items[cursor + 1].argument;
    if (program->items[cursor + 1].min_prefix != -(int64_t)stride ||
        program->items[cursor + 1].max_prefix != 0 ||
        program->items[cursor + 1].source_opcodes != stride ||
        !is_move_transfer(&program->items[cursor + 2],
                          (int32_t)stride, &move_factor))
        return NULL;

    uint32_t moved = 0;
    for (;;) {
        uint64_t current_clear, current_move;
        if (cursor + 2 >= program->count ||
            !is_clear_transfer(&program->items[cursor], &current_clear) ||
            current_clear != clear_factor ||
            program->items[cursor + 1].kind != OP_MOVE ||
            program->items[cursor + 1].argument != -(int64_t)stride ||
            program->items[cursor + 1].min_prefix != -(int64_t)stride ||
            program->items[cursor + 1].max_prefix != 0 ||
            program->items[cursor + 1].source_opcodes != stride ||
            !is_move_transfer(&program->items[cursor + 2],
                              (int32_t)stride, &current_move) ||
            current_move != move_factor || moved == UINT32_MAX)
            return NULL;
        ++moved;
        cursor += 3;
        if (cursor < program->count &&
            program->items[cursor].kind == OP_MOVE &&
            program->items[cursor].argument == (int64_t)stride - 1 &&
            program->items[cursor].min_prefix == -1 &&
            program->items[cursor].max_prefix == (int64_t)stride - 1 &&
            program->items[cursor].source_opcodes == (uint64_t)stride + 1) {
            ++cursor;
            continue;
        }
        break;
    }

    for (uint32_t offset = 0; offset < stride; ++offset) {
        uint64_t current_clear;
        if (cursor >= program->count ||
            !is_clear_transfer(&program->items[cursor], &current_clear) ||
            current_clear != clear_factor)
            return NULL;
        ++cursor;
        if (offset + 1 < stride) {
            if (cursor >= program->count ||
                program->items[cursor].kind != OP_MOVE ||
                program->items[cursor].argument != 1 ||
                program->items[cursor].min_prefix != 0 ||
                program->items[cursor].max_prefix != 1 ||
                program->items[cursor].source_opcodes != 1)
                return NULL;
            ++cursor;
        }
    }
    if (cursor >= program->count ||
        program->items[cursor].kind != OP_MOVE)
        return NULL;
    ++cursor;
    if (cursor >= program->count ||
        !is_queue_boundary(&program->items[cursor]))
        return NULL;

    uint64_t length = (uint64_t)moved + stride;
    int64_t region_delta = -((int64_t)length - 1);
    if (length > UINT32_MAX ||
        int64_add_overflows(program->items[start].argument, region_delta))
        return NULL;
    int64_t region_offset = program->items[start].argument + region_delta;
    if (region_offset < INT32_MIN ||
        region_offset > INT32_MAX)
        return NULL;
    queue_shift *shift = calloc(1, sizeof(*shift));
    if (!shift) return NULL;
    shift->direction = 1;
    shift->region_offset = (int32_t)region_offset;
    shift->length = (uint32_t)length;
    shift->stride = stride;
    shift->clear_iteration_opcodes = clear_factor;
    shift->move_iteration_opcodes = move_factor;
    if (queue_metadata(program, start, cursor, shift) != 0) {
        free(shift);
        return NULL;
    }
    *end_out = cursor;
    return shift;
}

static size_t optimize_queue_shifts(instruction_array *program)
{
    size_t recognized = 0;
    for (size_t start = 0; start < program->count;) {
        if (start == 0 ||
            !is_queue_boundary(&program->items[start - 1])) {
            ++start;
            continue;
        }
        size_t end = start;
        queue_shift *shift = recognize_left_shift(program, start, &end);
        if (!shift) shift = recognize_right_shift(program, start, &end);
        if (!shift) {
            ++start;
            continue;
        }
        for (size_t i = start; i < end; ++i) {
            transfer_loop *loop = program->items[i].transfer;
            if (loop) {
                free(loop->terms);
                free(loop);
                program->items[i].transfer = NULL;
            }
        }
        instruction replacement;
        memset(&replacement, 0, sizeof(replacement));
        replacement.kind = OP_QUEUE_SHIFT;
        replacement.jump = end;
        replacement.shift = shift;
        program->items[start] = replacement;
        ++recognized;
        start = end;
    }
    return recognized;
}

static linear_block *recognize_linear_block(
    const instruction_array *program,
    size_t start,
    size_t *end_out,
    uint64_t *source_opcodes_out)
{
    int64_t relative = 0, minimum = 0, maximum = 0;
    uint64_t source_opcodes = 0;
    size_t candidate_count = 0, cursor = start;
    while (cursor < program->count) {
        const instruction *op = &program->items[cursor];
        if (op->kind != OP_CELL && op->kind != OP_MOVE) break;
        if (UINT64_MAX - source_opcodes < op->source_opcodes) return NULL;
        source_opcodes += op->source_opcodes;
        if (op->kind == OP_MOVE) {
            if (int64_add_overflows(relative, op->min_prefix) ||
                int64_add_overflows(relative, op->max_prefix) ||
                int64_add_overflows(relative, op->argument))
                return NULL;
            int64_t reached_min = relative + op->min_prefix;
            int64_t reached_max = relative + op->max_prefix;
            if (reached_min < minimum) minimum = reached_min;
            if (reached_max > maximum) maximum = reached_max;
            relative += op->argument;
        } else {
            ++candidate_count;
        }
        ++cursor;
    }
    if (cursor - start < 2 || relative < INT32_MIN || relative > INT32_MAX ||
        minimum < INT32_MIN || maximum > INT32_MAX)
        return NULL;

    pending_term *pending = calloc(candidate_count ? candidate_count : 1,
                                   sizeof(*pending));
    if (!pending) return NULL;
    relative = 0;
    size_t candidate = 0;
    for (size_t i = start; i < cursor; ++i) {
        const instruction *op = &program->items[i];
        if (op->kind == OP_MOVE) {
            relative += op->argument;
        } else {
            pending[candidate].offset = relative;
            pending[candidate].delta = op->argument & 255;
            ++candidate;
        }
    }
    qsort(pending, candidate_count, sizeof(*pending), compare_pending_terms);
    size_t combined_count = 0;
    for (size_t i = 0; i < candidate_count; ++i) {
        if (combined_count &&
            pending[combined_count - 1].offset == pending[i].offset) {
            pending[combined_count - 1].delta =
                (pending[combined_count - 1].delta + pending[i].delta) & 255;
        } else {
            pending[combined_count++] = pending[i];
        }
    }
    size_t term_count = 0;
    for (size_t i = 0; i < combined_count; ++i)
        if (pending[i].delta != 0) ++term_count;
    linear_block *block = calloc(1, sizeof(*block));
    transfer_term *terms = calloc(term_count ? term_count : 1,
                                  sizeof(*terms));
    if (!block || !terms) {
        free(block);
        free(terms);
        free(pending);
        return NULL;
    }
    size_t term = 0;
    for (size_t i = 0; i < combined_count; ++i) {
        if (pending[i].delta != 0) {
            terms[term].offset = (int32_t)pending[i].offset;
            terms[term].delta = (uint8_t)pending[i].delta;
            ++term;
        }
    }
    free(pending);
    block->final_offset = (int32_t)relative;
    block->min_offset = (int32_t)minimum;
    block->max_offset = (int32_t)maximum;
    block->term_count = term_count;
    block->terms = terms;
    *end_out = cursor;
    *source_opcodes_out = source_opcodes;
    return block;
}

static size_t optimize_linear_blocks(instruction_array *program)
{
    size_t recognized = 0;
    for (size_t start = 0; start < program->count;) {
        size_t end = start;
        uint64_t source_opcodes = 0;
        linear_block *block = recognize_linear_block(
            program, start, &end, &source_opcodes
        );
        if (!block) {
            ++start;
            continue;
        }
        instruction replacement;
        memset(&replacement, 0, sizeof(replacement));
        replacement.kind = OP_LINEAR_BLOCK;
        replacement.source_opcodes = source_opcodes;
        replacement.jump = end;
        replacement.linear = block;
        program->items[start] = replacement;
        ++recognized;
        start = end;
    }
    return recognized;
}

static void free_instructions(instruction_array *program)
{
    for (size_t i = 0; i < program->count; ++i) {
        transfer_loop *loop = program->items[i].transfer;
        if (loop) { free(loop->terms); free(loop); }
        free(program->items[i].shift);
        linear_block *block = program->items[i].linear;
        if (block) { free(block->terms); free(block); }
    }
    free(program->items);
}

static int push_bracket(bracket_stack *stack, bracket_entry entry)
{
    if (stack->count == stack->capacity) {
        size_t next = stack->capacity ? stack->capacity * 2 : 64;
        if (next < stack->capacity || next > SIZE_MAX / sizeof(*stack->items))
            return -1;
        bracket_entry *grown = realloc(stack->items, next * sizeof(*grown));
        if (!grown) return -1;
        stack->items = grown;
        stack->capacity = next;
    }
    stack->items[stack->count++] = entry;
    return 0;
}

static int flush_pending(instruction_array *compiled, instruction *pending,
                         int *has_pending)
{
    if (!*has_pending) return 0;
    if (append_instruction(compiled, *pending) != 0) return -1;
    *has_pending = 0;
    return 0;
}

static int compile_stream(const char *path, int optimize,
                          instruction_array *compiled)
{
    FILE *stream = fopen(path, "rb");
    if (!stream) {
        diagnostic("io", "cannot open program source");
        return STATUS_IO;
    }

    bracket_stack stack = {0};
    instruction pending;
    memset(&pending, 0, sizeof(pending));
    int has_pending = 0;
    size_t source_offset = 0;
    size_t transfer_loops = 0;
    int byte;

    while ((byte = fgetc(stream)) != EOF) {
        size_t current_offset = source_offset++;
        if (byte == '\n') continue;
        if (!is_command((unsigned char)byte)) {
            char detail[96];
            snprintf(detail, sizeof(detail),
                     "forbidden byte 0x%02x at source offset %zu",
                     (unsigned int)(unsigned char)byte, current_offset);
            diagnostic("source_invalid", detail);
            fclose(stream);
            free(stack.items);
            return STATUS_SOURCE;
        }

        if (optimize && (byte == '+' || byte == '-')) {
            if (has_pending && pending.kind != OP_CELL &&
                flush_pending(compiled, &pending, &has_pending) != 0)
                goto out_of_memory;
            if (!has_pending) {
                memset(&pending, 0, sizeof(pending));
                pending.kind = OP_CELL;
                pending.jump = SIZE_MAX;
                has_pending = 1;
            }
            pending.argument += byte == '+' ? 1 : -1;
            ++pending.source_opcodes;
            continue;
        }
        if (optimize && (byte == '>' || byte == '<')) {
            if (has_pending && pending.kind != OP_MOVE &&
                flush_pending(compiled, &pending, &has_pending) != 0)
                goto out_of_memory;
            if (!has_pending) {
                memset(&pending, 0, sizeof(pending));
                pending.kind = OP_MOVE;
                pending.jump = SIZE_MAX;
                has_pending = 1;
            }
            pending.argument += byte == '>' ? 1 : -1;
            if (pending.argument < pending.min_prefix)
                pending.min_prefix = pending.argument;
            if (pending.argument > pending.max_prefix)
                pending.max_prefix = pending.argument;
            ++pending.source_opcodes;
            continue;
        }
        if (flush_pending(compiled, &pending, &has_pending) != 0)
            goto out_of_memory;

        instruction op;
        memset(&op, 0, sizeof(op));
        op.source_opcodes = 1;
        op.jump = SIZE_MAX;
        switch (byte) {
        case '+': op.kind = OP_CELL; op.argument = 1; break;
        case '-': op.kind = OP_CELL; op.argument = -1; break;
        case '>':
            op.kind = OP_MOVE; op.argument = 1;
            op.max_prefix = 1; break;
        case '<':
            op.kind = OP_MOVE; op.argument = -1;
            op.min_prefix = -1; break;
        case ',': op.kind = OP_INPUT; break;
        case '.': op.kind = OP_OUTPUT; break;
        case '[': op.kind = OP_JZ; break;
        case ']': op.kind = OP_JNZ; break;
        default: goto internal_error;
        }

        if (op.kind == OP_JNZ && stack.count == 0) {
            char detail[80];
            snprintf(detail, sizeof(detail),
                     "unmatched ] at source offset %zu", current_offset);
            diagnostic("bracket_mismatch", detail);
            fclose(stream);
            free(stack.items);
            return STATUS_SOURCE;
        }
        size_t index = compiled->count;
        if (append_instruction(compiled, op) != 0) goto out_of_memory;
        if (op.kind == OP_JZ) {
            bracket_entry entry = {index, current_offset};
            if (push_bracket(&stack, entry) != 0) goto out_of_memory;
        } else if (op.kind == OP_JNZ) {
            bracket_entry entry = stack.items[--stack.count];
            size_t opening = entry.instruction_index;
            compiled->items[opening].jump = index;
            compiled->items[index].jump = opening;

            if (optimize) {
                transfer_loop *loop =
                    recognize_compiled_transfer(compiled, opening, index);
                if (loop) {
                    compiled->count = opening;
                    instruction replacement;
                    memset(&replacement, 0, sizeof(replacement));
                    replacement.kind = OP_TRANSFER;
                    replacement.source_opcodes = 1;
                    replacement.jump = SIZE_MAX;
                    replacement.transfer = loop;
                    if (append_instruction(compiled, replacement) != 0) {
                        free(loop->terms);
                        free(loop);
                        goto out_of_memory;
                    }
                    ++transfer_loops;
                }
            }
        }
    }

    if (ferror(stream)) {
        diagnostic("io", "program source read failed");
        fclose(stream);
        free(stack.items);
        return STATUS_IO;
    }
    if (flush_pending(compiled, &pending, &has_pending) != 0)
        goto out_of_memory;
    if (stack.count != 0) {
        char detail[80];
        snprintf(detail, sizeof(detail),
                 "unmatched [ at source offset %zu",
                 stack.items[stack.count - 1].source_offset);
        diagnostic("bracket_mismatch", detail);
        fclose(stream);
        free(stack.items);
        return STATUS_SOURCE;
    }
    size_t queue_shifts = optimize ? optimize_queue_shifts(compiled) : 0;
    size_t linear_blocks = optimize ? optimize_linear_blocks(compiled) : 0;
#ifdef BFI_TRACE_OPTIMIZATIONS
    fprintf(stderr,
            "BF_OPT transfer_loops=%zu queue_shifts=%zu linear_blocks=%zu\n",
            transfer_loops, queue_shifts, linear_blocks);
#else
    (void)transfer_loops;
    (void)queue_shifts;
    (void)linear_blocks;
#endif
    fclose(stream);
    free(stack.items);
    return STATUS_OK;

out_of_memory:
    diagnostic("internal", "cannot compile program source");
internal_error:
    fclose(stream);
    free(stack.items);
    return STATUS_INTERNAL;
}

static int run_program(const instruction_array *program, uint8_t *tape,
                       opcode_count *executed_out, size_t *max_cell_out)
{
    size_t pointer = 0, pc = 0, max_cell = 0;
    opcode_count executed = 0;
    while (pc < program->count) {
        const instruction *op = &program->items[pc];
        if (op->kind != OP_TRANSFER && op->kind != OP_QUEUE_SHIFT &&
            opcode_count_add(&executed, op->source_opcodes) != 0) {
            diagnostic("internal", "dynamic opcode counter overflow");
            return STATUS_INTERNAL;
        }
        switch (op->kind) {
        case OP_CELL:
            tape[pointer] = (uint8_t)(tape[pointer] + op->argument);
            ++pc;
            break;
        case OP_MOVE: {
            int64_t base = (int64_t)pointer;
            if (op->min_prefix < -base) {
                diagnostic("pointer_underflow", "pointer moved before tape");
                return STATUS_POINTER;
            }
            if (op->max_prefix > (int64_t)(TAPE_CELLS - 1) - base) {
                diagnostic("pointer_overflow", "pointer moved past tape");
                return STATUS_POINTER;
            }
            size_t reached = (size_t)(base + op->max_prefix);
            if (reached > max_cell) max_cell = reached;
            pointer = (size_t)(base + op->argument);
            ++pc;
            break;
        }
        case OP_LINEAR_BLOCK: {
            const linear_block *block = op->linear;
            int64_t base = (int64_t)pointer;
            if (!block) {
                diagnostic("internal", "invalid compiled linear block");
                return STATUS_INTERNAL;
            }
            if ((int64_t)block->min_offset < -base) {
                diagnostic("pointer_underflow", "pointer moved before tape");
                return STATUS_POINTER;
            }
            if ((int64_t)block->max_offset >
                (int64_t)(TAPE_CELLS - 1) - base) {
                diagnostic("pointer_overflow", "pointer moved past tape");
                return STATUS_POINTER;
            }
            size_t reached = (size_t)(base + block->max_offset);
            if (reached > max_cell) max_cell = reached;
            for (size_t i = 0; i < block->term_count; ++i) {
                size_t target = (size_t)(base + block->terms[i].offset);
                tape[target] = (uint8_t)(tape[target] +
                                         block->terms[i].delta);
            }
            pointer = (size_t)(base + block->final_offset);
            pc = op->jump;
            break;
        }
        case OP_INPUT: {
            int value = fgetc(stdin);
            if (value == EOF) {
                if (ferror(stdin)) {
                    diagnostic("io", "binary input failed");
                    return STATUS_IO;
                }
                value = 0;
            }
            tape[pointer] = (uint8_t)value;
            ++pc;
            break;
        }
        case OP_OUTPUT:
            if (fputc(tape[pointer], stdout) == EOF) {
                diagnostic("io", "binary output failed");
                return STATUS_IO;
            }
            ++pc;
            break;
        case OP_JZ:
            pc = tape[pointer] == 0 ? op->jump + 1 : pc + 1;
            break;
        case OP_JNZ:
            pc = tape[pointer] != 0 ? op->jump + 1 : pc + 1;
            break;
        case OP_TRANSFER: {
            transfer_loop *loop = op->transfer;
            if (opcode_count_add(&executed, 1) != 0) {
                diagnostic("internal", "dynamic opcode counter overflow");
                return STATUS_INTERNAL;
            }
            uint8_t initial = tape[pointer];
            if (initial != 0) {
                int64_t base = (int64_t)pointer;
                if ((int64_t)loop->min_offset < -base) {
                    diagnostic("pointer_underflow", "pointer moved before tape");
                    return STATUS_POINTER;
                }
                if ((int64_t)loop->max_offset >
                    (int64_t)(TAPE_CELLS - 1) - base) {
                    diagnostic("pointer_overflow", "pointer moved past tape");
                    return STATUS_POINTER;
                }
                size_t reached = (size_t)(base + loop->max_offset);
                if (reached > max_cell) max_cell = reached;
                uint64_t iterations = loop->origin_direction < 0
                                      ? initial : 256u - initial;
                if (loop->body_opcodes == UINT64_MAX ||
                    opcode_count_add(
                        &executed,
                        (opcode_count)iterations *
                            ((opcode_count)loop->body_opcodes + 1)) != 0) {
                    diagnostic("internal", "dynamic opcode counter overflow");
                    return STATUS_INTERNAL;
                }
                for (size_t i = 0; i < loop->term_count; ++i) {
                    size_t target = (size_t)(base + loop->terms[i].offset);
                    tape[target] = (uint8_t)(tape[target] +
                        (uint64_t)loop->terms[i].delta * iterations);
                }
                tape[pointer] = 0;
            }
            ++pc;
            break;
        }
        case OP_QUEUE_SHIFT: {
            const queue_shift *shift = op->shift;
            int64_t base = (int64_t)pointer;
            if (!shift || (shift->direction != -1 && shift->direction != 1) ||
                shift->length <= shift->stride || shift->stride == 0) {
                diagnostic("internal", "invalid compiled queue shift");
                return STATUS_INTERNAL;
            }
            if ((int64_t)shift->min_offset < -base) {
                diagnostic("pointer_underflow", "pointer moved before tape");
                return STATUS_POINTER;
            }
            if ((int64_t)shift->max_offset >
                (int64_t)(TAPE_CELLS - 1) - base) {
                diagnostic("pointer_overflow", "pointer moved past tape");
                return STATUS_POINTER;
            }
            int64_t region_base = base + shift->region_offset;
            if (region_base < 0 ||
                (uint64_t)region_base + shift->length > TAPE_CELLS) {
                diagnostic("internal", "queue shift region is outside tape");
                return STATUS_INTERNAL;
            }
            size_t region = (size_t)region_base;
            size_t stride = shift->stride;
            size_t moved = shift->length - stride;
            uint64_t clear_iterations = 0, move_iterations = 0;
            if (shift->direction < 0) {
                for (size_t i = 0; i < stride; ++i)
                    clear_iterations += tape[region + i];
                for (size_t i = stride; i < shift->length; ++i)
                    move_iterations += tape[region + i];
            } else {
                for (size_t i = moved; i < shift->length; ++i)
                    clear_iterations += tape[region + i];
                for (size_t i = 0; i < moved; ++i)
                    move_iterations += tape[region + i];
            }
            opcode_count dynamic =
                (opcode_count)clear_iterations *
                    shift->clear_iteration_opcodes +
                (opcode_count)move_iterations *
                    shift->move_iteration_opcodes;
            if (opcode_count_add(&executed, shift->base_opcodes) != 0 ||
                opcode_count_add(&executed, dynamic) != 0) {
                diagnostic("internal", "dynamic opcode counter overflow");
                return STATUS_INTERNAL;
            }
            size_t reached = (size_t)(base + shift->max_offset);
            if (reached > max_cell) max_cell = reached;
            if (shift->direction < 0) {
                memmove(tape + region, tape + region + stride, moved);
                memset(tape + region + moved, 0, stride);
            } else {
                memmove(tape + region + stride, tape + region, moved);
                memset(tape + region, 0, stride);
            }
            pc = op->jump;
            break;
        }
        }
    }
    if (fflush(stdout) != 0) {
        diagnostic("io", "binary output flush failed");
        return STATUS_IO;
    }
    *executed_out = executed;
    *max_cell_out = max_cell;
    return STATUS_OK;
}

static double seconds_between(struct timespec start, struct timespec end)
{
    return (double)(end.tv_sec - start.tv_sec) +
           (double)(end.tv_nsec - start.tv_nsec) / 1000000000.0;
}

static void usage(void)
{
    diagnostic("usage", "usage: bfi [--stats] [--no-opt] PROGRAM");
}

int main(int argc, char **argv)
{
    int stats = 0, optimize = 1;
    const char *path = NULL;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--stats") == 0) stats = 1;
        else if (strcmp(argv[i], "--no-opt") == 0) optimize = 0;
        else if (argv[i][0] == '-' || path != NULL) {
            usage();
            return STATUS_USAGE;
        } else path = argv[i];
    }
    if (!path) {
        usage();
        return STATUS_USAGE;
    }

    instruction_array program = {0};
    int status = compile_stream(path, optimize, &program);
    if (status != STATUS_OK) {
        free_instructions(&program);
        return status;
    }

    uint8_t *tape = calloc(TAPE_CELLS, 1);
    if (!tape) {
        diagnostic("internal", "cannot allocate exact BF8 tape");
        free_instructions(&program);
        return STATUS_INTERNAL;
    }
    struct timespec start, end;
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
        diagnostic("internal", "monotonic clock unavailable");
        free(tape); free_instructions(&program);
        return STATUS_INTERNAL;
    }
    opcode_count executed = 0;
    size_t max_cell = 0;
    status = run_program(&program, tape, &executed, &max_cell);
    if (clock_gettime(CLOCK_MONOTONIC, &end) != 0 && status == STATUS_OK) {
        diagnostic("internal", "monotonic clock unavailable");
        status = STATUS_INTERNAL;
    }
    if (status == STATUS_OK && stats) {
        char executed_text[40];
        opcode_count_format(executed, executed_text);
        fprintf(stderr,
                "BF_STATS elapsed_seconds=%.9f executed_opcodes=%s"
                " max_cell=%zu\n",
                seconds_between(start, end), executed_text, max_cell);
    }
    free(tape);
    free_instructions(&program);
    return status;
}
