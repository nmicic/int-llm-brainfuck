/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Nenad Mićić */
/* Exact wide counter used for dynamic Brainfuck source-opcode statistics. */

#ifndef BFI_OPCODE_COUNT_H
#define BFI_OPCODE_COUNT_H

#include <limits.h>
#include <stddef.h>

/* A complete 5,000-step training run exceeds UINT64_MAX source opcodes. */
__extension__ typedef unsigned __int128 opcode_count;

_Static_assert(sizeof(opcode_count) * CHAR_BIT >= 128,
               "dynamic opcode counter must hold at least 128 bits");

static int opcode_count_add(opcode_count *count, opcode_count addition)
{
    opcode_count maximum = (opcode_count)-1;
    if (maximum - *count < addition) return -1;
    *count += addition;
    return 0;
}

static void opcode_count_format(opcode_count value, char output[40])
{
    char reversed[39];
    size_t digits = 0;
    do {
        reversed[digits++] = (char)('0' + value % 10);
        value /= 10;
    } while (value != 0);
    for (size_t i = 0; i < digits; ++i)
        output[i] = reversed[digits - i - 1];
    output[digits] = '\0';
}

#endif
