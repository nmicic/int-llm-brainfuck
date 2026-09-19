/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Nenad Mićić */
/* Generic strict-BF8 x86-64 assembly code generator. */

#define main bfi_embedded_main
#include "bfi.c"
#undef main

#include <inttypes.h>
#include <stdarg.h>

#ifndef X86_MEMO_MAX_SPAN
#define X86_MEMO_MAX_SPAN ((size_t)2048)
#endif
#ifndef X86_MEMO_MIN_IR_SPAN
#define X86_MEMO_MIN_IR_SPAN ((size_t)32)
#endif
#ifndef X86_MEMO_MAX_IR_SPAN
#define X86_MEMO_MAX_IR_SPAN ((size_t)65536)
#endif
#ifndef X86_MEMO_MAX_NESTING
#define X86_MEMO_MAX_NESTING ((size_t)256)
#endif

typedef struct {
    int candidate;
    int32_t minimum_offset;
    int32_t maximum_offset;
    size_t offset_count;
    int32_t *offsets;
} x86_memo;

static int update_bound(int64_t value, int64_t *minimum, int64_t *maximum)
{
    if (value < *minimum) *minimum = value;
    if (value > *maximum) *maximum = value;
    return value >= INT32_MIN && value <= INT32_MAX ? 0 : -1;
}

static int analyze_memo_range(const instruction_array *program,
                              size_t start, size_t end,
                              int64_t initial_pointer,
                              size_t nesting,
                              int64_t *final_pointer,
                              int64_t *minimum_out,
                              int64_t *maximum_out)
{
    if (nesting > X86_MEMO_MAX_NESTING) return -1;
    int64_t pointer = initial_pointer;
    int64_t minimum = pointer, maximum = pointer;
    size_t pc = start;
    while (pc < end) {
        const instruction *op = &program->items[pc];
        switch (op->kind) {
        case OP_CELL:
            if (update_bound(pointer, &minimum, &maximum) != 0) return -1;
            ++pc;
            break;
        case OP_MOVE: {
            if (int64_add_overflows(pointer, op->min_prefix) ||
                int64_add_overflows(pointer, op->max_prefix) ||
                int64_add_overflows(pointer, op->argument))
                return -1;
            int64_t lower = pointer + op->min_prefix;
            int64_t upper = pointer + op->max_prefix;
            if (update_bound(lower, &minimum, &maximum) != 0 ||
                update_bound(upper, &minimum, &maximum) != 0)
                return -1;
            pointer += op->argument;
            ++pc;
            break;
        }
        case OP_TRANSFER:
            if (!op->transfer ||
                int64_add_overflows(pointer, op->transfer->min_offset) ||
                int64_add_overflows(pointer, op->transfer->max_offset) ||
                update_bound(
                    pointer + op->transfer->min_offset,
                    &minimum, &maximum
                ) != 0 ||
                update_bound(
                    pointer + op->transfer->max_offset,
                    &minimum, &maximum
                ) != 0)
                return -1;
            ++pc;
            break;
        case OP_LINEAR_BLOCK:
            if (!op->linear || op->jump <= pc || op->jump > end ||
                int64_add_overflows(pointer, op->linear->min_offset) ||
                int64_add_overflows(pointer, op->linear->max_offset) ||
                int64_add_overflows(pointer, op->linear->final_offset) ||
                update_bound(
                    pointer + op->linear->min_offset,
                    &minimum, &maximum
                ) != 0 ||
                update_bound(
                    pointer + op->linear->max_offset,
                    &minimum, &maximum
                ) != 0)
                return -1;
            pointer += op->linear->final_offset;
            pc = op->jump;
            break;
        case OP_JZ: {
            if (op->jump <= pc || op->jump >= end ||
                program->items[op->jump].kind != OP_JNZ ||
                update_bound(pointer, &minimum, &maximum) != 0)
                return -1;
            int64_t nested_final, nested_minimum, nested_maximum;
            if (analyze_memo_range(
                    program, pc + 1, op->jump, pointer,
                    nesting + 1,
                    &nested_final, &nested_minimum, &nested_maximum
                ) != 0 || nested_final != pointer ||
                update_bound(nested_minimum, &minimum, &maximum) != 0 ||
                update_bound(nested_maximum, &minimum, &maximum) != 0)
                return -1;
            pc = op->jump + 1;
            break;
        }
        case OP_JNZ:
        case OP_INPUT:
        case OP_OUTPUT:
        case OP_QUEUE_SHIFT:
            return -1;
        }
    }
    *final_pointer = pointer;
    *minimum_out = minimum;
    *maximum_out = maximum;
    return 0;
}

static int add_memo_offset(int32_t *offsets, size_t *count, int64_t offset)
{
    if (offset < INT32_MIN || offset > INT32_MAX) return -1;
    for (size_t index = 0; index < *count; ++index)
        if (offsets[index] == (int32_t)offset) return 0;
    if (*count == X86_MEMO_MAX_SPAN) return -1;
    offsets[(*count)++] = (int32_t)offset;
    return 0;
}

static int collect_memo_offsets(const instruction_array *program,
                                size_t start, size_t end,
                                int64_t initial_pointer,
                                size_t nesting,
                                int64_t *final_pointer,
                                int32_t *offsets, size_t *count)
{
    if (nesting > X86_MEMO_MAX_NESTING) return -1;
    int64_t pointer = initial_pointer;
    size_t pc = start;
    while (pc < end) {
        const instruction *op = &program->items[pc];
        switch (op->kind) {
        case OP_CELL:
            if (add_memo_offset(offsets, count, pointer) != 0) return -1;
            ++pc;
            break;
        case OP_MOVE:
            if (int64_add_overflows(pointer, op->argument)) return -1;
            pointer += op->argument;
            ++pc;
            break;
        case OP_TRANSFER:
            if (!op->transfer ||
                add_memo_offset(offsets, count, pointer) != 0)
                return -1;
            for (size_t term = 0; term < op->transfer->term_count; ++term) {
                if (int64_add_overflows(
                        pointer, op->transfer->terms[term].offset
                    ) || add_memo_offset(
                        offsets, count,
                        pointer + op->transfer->terms[term].offset
                    ) != 0)
                    return -1;
            }
            ++pc;
            break;
        case OP_LINEAR_BLOCK:
            if (!op->linear || op->jump <= pc || op->jump > end)
                return -1;
            for (size_t term = 0; term < op->linear->term_count; ++term) {
                if (int64_add_overflows(
                        pointer, op->linear->terms[term].offset
                    ) || add_memo_offset(
                        offsets, count,
                        pointer + op->linear->terms[term].offset
                    ) != 0)
                    return -1;
            }
            if (int64_add_overflows(
                    pointer, op->linear->final_offset
                ))
                return -1;
            pointer += op->linear->final_offset;
            pc = op->jump;
            break;
        case OP_JZ: {
            if (op->jump <= pc || op->jump >= end ||
                program->items[op->jump].kind != OP_JNZ ||
                add_memo_offset(offsets, count, pointer) != 0)
                return -1;
            int64_t nested_final;
            if (collect_memo_offsets(
                    program, pc + 1, op->jump, pointer,
                    nesting + 1,
                    &nested_final, offsets, count
                ) != 0 || nested_final != pointer)
                return -1;
            pc = op->jump + 1;
            break;
        }
        case OP_JNZ:
        case OP_INPUT:
        case OP_OUTPUT:
        case OP_QUEUE_SHIFT:
            return -1;
        }
    }
    *final_pointer = pointer;
    return 0;
}

static x86_memo *analyze_memos(const instruction_array *program,
                               size_t *candidate_count)
{
    x86_memo *memos = calloc(
        program->count ? program->count : 1, sizeof(*memos)
    );
    if (!memos) return NULL;
    *candidate_count = 0;
    for (size_t opening = 0; opening < program->count; ++opening) {
        const instruction *op = &program->items[opening];
        if (op->kind != OP_JZ || op->jump <= opening ||
            op->jump >= program->count ||
            op->jump - opening - 1 < X86_MEMO_MIN_IR_SPAN ||
            op->jump - opening - 1 > X86_MEMO_MAX_IR_SPAN)
            continue;
        int64_t final_pointer, minimum, maximum, offsets_final;
        int32_t offsets[X86_MEMO_MAX_SPAN];
        size_t offset_count = 0;
        if (analyze_memo_range(
                program, opening + 1, op->jump, 0,
                0,
                &final_pointer, &minimum, &maximum
            ) != 0 || final_pointer != 0 || minimum > 0 || maximum < 0 ||
            add_memo_offset(offsets, &offset_count, 0) != 0 ||
            collect_memo_offsets(
                program, opening + 1, op->jump, 0,
                0,
                &offsets_final, offsets, &offset_count
            ) != 0 || offsets_final != 0)
            continue;
        memos[opening].offsets = malloc(
            offset_count * sizeof(*memos[opening].offsets)
        );
        if (!memos[opening].offsets) {
            for (size_t index = 0; index < program->count; ++index)
                free(memos[index].offsets);
            free(memos);
            return NULL;
        }
        memcpy(
            memos[opening].offsets, offsets,
            offset_count * sizeof(*offsets)
        );
        memos[opening].candidate = 1;
        memos[opening].minimum_offset = (int32_t)minimum;
        memos[opening].maximum_offset = (int32_t)maximum;
        memos[opening].offset_count = offset_count;
        ++*candidate_count;
    }
    return memos;
}

static void free_memos(x86_memo *memos, size_t count)
{
    if (!memos) return;
    for (size_t index = 0; index < count; ++index)
        free(memos[index].offsets);
    free(memos);
}

static int line(FILE *output, const char *format, ...)
{
    va_list arguments;
    va_start(arguments, format);
    int result = vfprintf(output, format, arguments);
    va_end(arguments);
    return result < 0 ? -1 : 0;
}

static int emit_count(FILE *output, uint64_t count)
{
    if (count <= INT32_MAX) {
        if (line(output, "\taddq $%" PRIu64 ", %%r12\n", count) != 0)
            return -1;
    } else {
        if (line(output, "\tmovabsq $%" PRIu64 ", %%rax\n", count) != 0 ||
            line(output, "\taddq %%rax, %%r12\n") != 0)
            return -1;
    }
    return line(
        output,
        "\tadcq $0, %%rbx\n"
        "\tjc .Lcounter_overflow\n"
    );
}

static int emit_bounds(FILE *output, int64_t minimum, int64_t maximum)
{
    if (minimum < 0) {
        uint64_t magnitude = (uint64_t)(-(minimum + 1)) + 1;
        if (magnitude > TAPE_CELLS - 1) {
            if (line(output, "\tjmp .Lpointer_underflow\n") != 0)
                return -1;
        } else if (line(
                       output,
                       "\tcmpq $%" PRIu64 ", %%r13\n"
                       "\tjb .Lpointer_underflow\n",
                       magnitude
                   ) != 0) {
            return -1;
        }
    }
    if (maximum > 0) {
        if ((uint64_t)maximum > TAPE_CELLS - 1) {
            if (line(output, "\tjmp .Lpointer_overflow\n") != 0)
                return -1;
        } else {
            uint64_t limit = TAPE_CELLS - 1 - (uint64_t)maximum;
            if (line(
                    output,
                    "\tcmpq $%" PRIu64 ", %%r13\n"
                    "\tja .Lpointer_overflow\n",
                    limit
                ) != 0)
                return -1;
        }
    }
    return 0;
}

static int emit_maximum(FILE *output, int64_t maximum)
{
    if (maximum == 0)
        return line(
            output,
            "\tcmpq %%rbp, %%r13\n"
            "\tcmovaq %%r13, %%rbp\n"
        );
    if (maximum >= INT32_MIN && maximum <= INT32_MAX)
        return line(
            output,
            "\tleaq %" PRId64 "(%%r13), %%rax\n"
            "\tcmpq %%rbp, %%rax\n"
            "\tcmovaq %%rax, %%rbp\n",
            maximum
        );
    return line(
        output,
        "\tmovabsq $%" PRId64 ", %%rax\n"
        "\taddq %%r13, %%rax\n"
        "\tcmpq %%rbp, %%rax\n"
        "\tcmovaq %%rax, %%rbp\n",
        maximum
    );
}

static int emit_pointer_delta(FILE *output, int64_t delta)
{
    if (delta == 0) return 0;
    if (delta >= INT32_MIN && delta <= INT32_MAX)
        return line(output, "\taddq $%" PRId64 ", %%r13\n", delta);
    return line(
        output,
        "\tmovabsq $%" PRId64 ", %%rax\n"
        "\taddq %%rax, %%r13\n",
        delta
    );
}

static int emit_byte_add(FILE *output, int32_t offset, uint8_t delta)
{
    if (delta == 0) return 0;
    return line(
        output,
        "\taddb $%" PRIu8 ", %" PRId32 "(%%r14,%%r13)\n",
        delta, offset
    );
}

static int emit_state_store(FILE *output)
{
    return line(
        output,
        "\tmovq %%r12, 8(%%r15)\n"
        "\tmovq %%rbx, 16(%%r15)\n"
        "\tmovq %%r13, 24(%%r15)\n"
        "\tmovq %%rbp, 32(%%r15)\n"
    );
}

static int emit_state_load(FILE *output)
{
    return line(
        output,
        "\tmovq 8(%%r15), %%r12\n"
        "\tmovq 16(%%r15), %%rbx\n"
        "\tmovq 24(%%r15), %%r13\n"
        "\tmovq 32(%%r15), %%rbp\n"
    );
}

static int emit_transfer(FILE *output, const transfer_loop *loop, size_t pc)
{
    if (!loop || loop->body_opcodes == UINT64_MAX) return -1;
    if (emit_count(output, 1) != 0 ||
        line(
            output,
            "\tmovzbl (%%r14,%%r13), %%eax\n"
            "\ttestb %%al, %%al\n"
            "\tjz .Ltransfer_done_%zu\n"
            "\tmovq %%rax, %%r8\n",
            pc
        ) != 0 ||
        emit_bounds(output, loop->min_offset, loop->max_offset) != 0 ||
        emit_maximum(output, loop->max_offset) != 0)
        return -1;
    if (loop->origin_direction > 0 && line(
                   output,
                   "\tnegq %%r8\n"
                   "\taddq $256, %%r8\n"
               ) != 0) {
        return -1;
    }
    if (line(
            output,
            "\tmovq %%r8, %%rax\n"
            "\tmovabsq $%" PRIu64 ", %%rcx\n"
            "\tmulq %%rcx\n"
            "\taddq %%rax, %%r12\n"
            "\tadcq %%rdx, %%rbx\n"
            "\tjc .Lcounter_overflow\n",
            loop->body_opcodes + 1
        ) != 0)
        return -1;
    for (size_t term = 0; term < loop->term_count; ++term) {
        if (line(
                output,
                "\timulq $%" PRIu8 ", %%r8, %%rax\n"
                "\taddb %%al, %" PRId32 "(%%r14,%%r13)\n",
                loop->terms[term].delta,
                loop->terms[term].offset
            ) != 0)
            return -1;
    }
    return line(
        output,
        "\tmovb $0, (%%r14,%%r13)\n"
        ".Ltransfer_done_%zu:\n",
        pc
    );
}

static int emit_queue(FILE *output, size_t pc)
{
    if (emit_state_store(output) != 0 ||
        line(
            output,
            "\tmovq %%r15, %%rdi\n"
            "\tleaq .Lqueue_%zu(%%rip), %%rsi\n"
            "\tcall bf_native_queue@PLT\n",
            pc
        ) != 0 ||
        emit_state_load(output) != 0)
        return -1;
    return line(
        output,
        "\ttestl %%eax, %%eax\n"
        "\tjne .Lreturn\n"
    );
}

static int emit_program(FILE *output, const instruction_array *program,
                        const x86_memo *memos)
{
    if (line(
            output,
            "\t.text\n"
            "\t.globl bf_execute\n"
            "\t.type bf_execute, @function\n"
            "bf_execute:\n"
            "\tpushq %%rbp\n"
            "\tpushq %%rbx\n"
            "\tpushq %%r12\n"
            "\tpushq %%r13\n"
            "\tpushq %%r14\n"
            "\tpushq %%r15\n"
            "\tsubq $8, %%rsp\n"
            "\tmovq %%rdi, %%r15\n"
            "\tmovq (%%r15), %%r14\n"
        ) != 0 || emit_state_load(output) != 0)
        return -1;

    size_t pc = 0;
    while (pc < program->count) {
        const instruction *op = &program->items[pc];
        if (line(output, ".Lpc_%zu:\n", pc) != 0) return -1;
        switch (op->kind) {
        case OP_CELL:
            if (emit_count(output, op->source_opcodes) != 0 ||
                emit_byte_add(output, 0, (uint8_t)op->argument) != 0)
                return -1;
            ++pc;
            break;
        case OP_MOVE:
            if (emit_count(output, op->source_opcodes) != 0 ||
                emit_bounds(output, op->min_prefix, op->max_prefix) != 0 ||
                emit_maximum(output, op->max_prefix) != 0 ||
                emit_pointer_delta(output, op->argument) != 0)
                return -1;
            ++pc;
            break;
        case OP_INPUT:
            if (emit_count(output, op->source_opcodes) != 0 ||
                line(
                    output,
                    "\tmovq %%r14, %%rdi\n"
                    "\tmovq %%r13, %%rsi\n"
                    "\tcall bf_native_input@PLT\n"
                    "\ttestl %%eax, %%eax\n"
                    "\tjne .Lreturn\n"
                ) != 0)
                return -1;
            ++pc;
            break;
        case OP_OUTPUT:
            if (emit_count(output, op->source_opcodes) != 0 ||
                line(
                    output,
                    "\tmovq %%r14, %%rdi\n"
                    "\tmovq %%r13, %%rsi\n"
                    "\tcall bf_native_output@PLT\n"
                    "\ttestl %%eax, %%eax\n"
                    "\tjne .Lreturn\n"
                ) != 0)
                return -1;
            ++pc;
            break;
        case OP_JZ:
            if (op->jump <= pc || op->jump >= program->count ||
                program->items[op->jump].kind != OP_JNZ ||
                emit_count(output, op->source_opcodes) != 0 ||
                line(
                    output,
                    "\tcmpb $0, (%%r14,%%r13)\n"
                    "\tje .Lpc_%zu\n",
                    op->jump + 1
                ) != 0)
                return -1;
            if (memos[pc].candidate &&
                (emit_state_store(output) != 0 ||
                 line(
                     output,
                     "\tmovq %%r15, %%rdi\n"
                     "\tleaq .Lmemo_%zu(%%rip), %%rsi\n"
                     "\tcall bf_memo_begin@PLT\n",
                     pc
                 ) != 0 ||
                 emit_state_load(output) != 0 ||
                 line(
                     output,
                     "\tcmpl $1, %%eax\n"
                     "\tje .Lpc_%zu\n"
                     "\ttestl %%eax, %%eax\n"
                     "\tjs .Lmemo_error\n",
                     op->jump + 1
                 ) != 0))
                return -1;
            ++pc;
            break;
        case OP_JNZ:
            if (op->jump >= pc ||
                emit_count(output, op->source_opcodes) != 0 ||
                line(
                    output,
                    "\tcmpb $0, (%%r14,%%r13)\n"
                    "\tjne .Lpc_%zu\n",
                    op->jump + 1
                ) != 0)
                return -1;
            if (memos[op->jump].candidate &&
                (emit_state_store(output) != 0 ||
                 line(
                     output,
                     "\tmovq %%r15, %%rdi\n"
                     "\tleaq .Lmemo_%zu(%%rip), %%rsi\n"
                     "\tcall bf_memo_finish@PLT\n",
                     op->jump
                 ) != 0 ||
                 emit_state_load(output) != 0 ||
                 line(
                     output,
                     "\ttestl %%eax, %%eax\n"
                     "\tjs .Lmemo_error\n"
                 ) != 0))
                return -1;
            ++pc;
            break;
        case OP_TRANSFER:
            if (emit_transfer(output, op->transfer, pc) != 0) return -1;
            ++pc;
            break;
        case OP_LINEAR_BLOCK:
            if (!op->linear || op->jump <= pc ||
                op->jump > program->count ||
                emit_count(output, op->source_opcodes) != 0 ||
                emit_bounds(
                    output, op->linear->min_offset,
                    op->linear->max_offset
                ) != 0 ||
                emit_maximum(output, op->linear->max_offset) != 0)
                return -1;
            for (size_t term = 0; term < op->linear->term_count; ++term)
                if (emit_byte_add(
                        output, op->linear->terms[term].offset,
                        op->linear->terms[term].delta
                    ) != 0)
                    return -1;
            if (emit_pointer_delta(
                    output, op->linear->final_offset
                ) != 0)
                return -1;
            pc = op->jump;
            break;
        case OP_QUEUE_SHIFT:
            if (!op->shift || op->jump <= pc ||
                op->jump > program->count || emit_queue(output, pc) != 0)
                return -1;
            pc = op->jump;
            break;
        }
    }
    if (line(output, ".Lpc_%zu:\n\txorl %%eax, %%eax\n", program->count) != 0 ||
        emit_state_store(output) != 0 ||
        line(
            output,
            "\tjmp .Lepilogue\n"
            ".Lpointer_underflow:\n"
            "\tmovl $1, %%eax\n"
            "\tjmp .Lreturn\n"
            ".Lpointer_overflow:\n"
            "\tmovl $2, %%eax\n"
            "\tjmp .Lreturn\n"
            ".Lcounter_overflow:\n"
            "\tmovl $5, %%eax\n"
            "\tjmp .Lreturn\n"
            ".Lmemo_error:\n"
            "\tmovl $5, %%eax\n"
            ".Lreturn:\n"
        ) != 0 ||
        emit_state_store(output) != 0 ||
        line(
            output,
            ".Lepilogue:\n"
            "\taddq $8, %%rsp\n"
            "\tpopq %%r15\n"
            "\tpopq %%r14\n"
            "\tpopq %%r13\n"
            "\tpopq %%r12\n"
            "\tpopq %%rbx\n"
            "\tpopq %%rbp\n"
            "\tret\n"
            "\t.size bf_execute, .-bf_execute\n"
        ) != 0)
        return -1;

    for (size_t index = 0; index < program->count;) {
        const instruction *op = &program->items[index];
        if (op->kind == OP_QUEUE_SHIFT) {
            const queue_shift *shift = op->shift;
            if (!shift || line(
                    output,
                    "\t.section .rodata\n"
                    "\t.p2align 3\n"
                    ".Lqueue_%zu:\n"
                    "\t.long %" PRId8 "\n"
                    "\t.long %" PRId32 "\n"
                    "\t.long %" PRIu32 "\n"
                    "\t.long %" PRIu32 "\n"
                    "\t.long %" PRId32 "\n"
                    "\t.long %" PRId32 "\n"
                    "\t.quad %" PRIu64 "\n"
                    "\t.quad %" PRIu64 "\n"
                    "\t.quad %" PRIu64 "\n",
                    index, shift->direction, shift->region_offset,
                    shift->length, shift->stride, shift->min_offset,
                    shift->max_offset, shift->base_opcodes,
                    shift->clear_iteration_opcodes,
                    shift->move_iteration_opcodes
                ) != 0)
                return -1;
            index = op->jump;
        } else if (op->kind == OP_LINEAR_BLOCK) {
            index = op->jump;
        } else {
            ++index;
        }
    }
    for (size_t opening = 0; opening < program->count; ++opening) {
        const x86_memo *memo = &memos[opening];
        if (!memo->candidate) continue;
        if (line(
                output,
                "\t.section .data\n"
                "\t.p2align 3\n"
                ".Lmemo_%zu:\n"
                "\t.long %" PRId32 "\n"
                "\t.long %" PRId32 "\n"
                "\t.long %zu\n"
                "\t.long 0\n"
                "\t.quad .Lmemo_offsets_%zu\n"
                "\t.quad 0\n"
                "\t.quad 0\n"
                ".Lmemo_offsets_%zu:\n",
                opening, memo->minimum_offset, memo->maximum_offset,
                memo->offset_count, opening, opening
            ) != 0)
            return -1;
        for (size_t index = 0; index < memo->offset_count; ++index)
            if (line(
                    output, "\t.long %" PRId32 "\n",
                    memo->offsets[index]
                ) != 0)
                return -1;
    }
    return line(output, "\t.section .note.GNU-stack,\"\",@progbits\n");
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        diagnostic(
            "usage",
            "usage: bfi_x86_codegen PROGRAM OUTPUT_ASSEMBLY"
        );
        return STATUS_USAGE;
    }
    instruction_array program = {0};
    int status = compile_stream(argv[1], 1, &program);
    if (status != STATUS_OK) {
        free_instructions(&program);
        return status;
    }
    size_t candidates = 0;
    x86_memo *memos = analyze_memos(&program, &candidates);
    if (!memos) {
        diagnostic("internal", "cannot analyze x86 memo loops");
        free_instructions(&program);
        return STATUS_INTERNAL;
    }
    FILE *output = fopen(argv[2], "wb");
    if (!output) {
        diagnostic("io", "cannot open assembly output");
        free_memos(memos, program.count);
        free_instructions(&program);
        return STATUS_IO;
    }
    int emitted = emit_program(output, &program, memos);
    if (fclose(output) != 0) emitted = -1;
    if (emitted != 0) {
        diagnostic("internal", "cannot emit x86-64 assembly");
        free_memos(memos, program.count);
        free_instructions(&program);
        return STATUS_INTERNAL;
    }
    fprintf(
        stderr,
        "BF_X86_CODEGEN=PASS instructions=%zu memo_candidates=%zu\n",
        program.count, candidates
    );
    free_memos(memos, program.count);
    free_instructions(&program);
    return STATUS_OK;
}
