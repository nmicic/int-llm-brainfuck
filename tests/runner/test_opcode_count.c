/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Nenad Mićić */
/* Boundary gate for the runner's exact 128-bit dynamic opcode counter. */

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../runner/opcode_count.h"

static int check(opcode_count value, const char *expected)
{
    char actual[40];
    opcode_count_format(value, actual);
    if (strcmp(actual, expected) != 0) {
        fprintf(stderr, "counter mismatch: %s != %s\n", actual, expected);
        return 1;
    }
    return 0;
}

int main(void)
{
    opcode_count value = 0;
    if (check(value, "0") != 0) return 1;
    if (opcode_count_add(&value, UINT64_MAX) != 0 ||
        check(value, "18446744073709551615") != 0)
        return 1;
    if (opcode_count_add(&value, 1) != 0 ||
        check(value, "18446744073709551616") != 0)
        return 1;
    value = (opcode_count)-1;
    if (check(value, "340282366920938463463374607431768211455") != 0)
        return 1;
    if (opcode_count_add(&value, 1) == 0) {
        fputs("counter overflow was accepted\n", stderr);
        return 1;
    }
    puts("BF_COUNTER_TEST=PASS");
    return 0;
}
