/* SPDX-License-Identifier: Apache-2.0 */
/* C oracle for the fixed-size Phase 2 primitive binary protocol. */

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../reference/fp_math.h"

#define OP_SAFE_LOG 24
#define OP_SQRT_FAST 25
#define OP_SINCOS 26
#define OP_GAUSSIAN 27
#define OP_SHUFFLE8 28
#define OP_LOSS_TEXT 29
#define OP_ROUND_F12 30
#define OP_COMPUTE_PI 31

static uint64_t load_u64(const unsigned char *bytes)
{
    uint64_t value = 0;
    for (int index = 7; index >= 0; index--) value = (value << 8) | bytes[index];
    return value;
}

static void store_u64(uint64_t value, unsigned char *bytes)
{
    for (int index = 0; index < 8; index++) {
        bytes[index] = (unsigned char)value;
        value >>= 8;
    }
}

static int64_t round_f12(int64_t value, int *saturated)
{
    const uint64_t quantum = UINT64_C(1) << 36;
    const uint64_t half = quantum >> 1;
    uint64_t magnitude = value < 0 ? UINT64_C(0) - (uint64_t)value
                                   : (uint64_t)value;
    uint64_t rounded_magnitude = ((magnitude + half) / quantum) * quantum;
    *saturated = 0;
    if (value >= 0) {
        if (rounded_magnitude >= (UINT64_C(1) << 63)) {
            *saturated = 1;
            return INT64_MAX;
        }
        return (int64_t)rounded_magnitude;
    }
    if (rounded_magnitude == (UINT64_C(1) << 63)) return INT64_MIN;
    return -(int64_t)rounded_magnitude;
}

int main(void)
{
    int operation;
    unsigned char operands[32], result[32];
    fp_math_init();
    while ((operation = fgetc(stdin)) != EOF) {
        if (fread(operands, 1, sizeof(operands), stdin) != sizeof(operands)) {
            fprintf(stderr, "truncated Phase 2 primitive record\n");
            return 2;
        }
        int64_t a = (int64_t)load_u64(operands);
        int64_t b = (int64_t)load_u64(operands + 8);
        int64_t c = (int64_t)load_u64(operands + 16);
        memset(result, 0, sizeof(result));
        switch (operation) {
        case OP_SAFE_LOG:
            store_u64((uint64_t)fp_safe_log(a), result);
            break;
        case OP_SQRT_FAST:
            store_u64((uint64_t)fp_sqrt_fast(a), result);
            break;
        case OP_SINCOS: {
            fixed_t cosine, sine;
            fp_sincos(a, &cosine, &sine);
            store_u64((uint64_t)cosine, result);
            store_u64((uint64_t)sine, result + 8);
            break;
        }
        case OP_GAUSSIAN:
            fp_rng_state = (uint64_t)a;
            store_u64((uint64_t)fp_gaussian(b, c), result + 8);
            store_u64((uint64_t)fp_rng_state, result);
            break;
        case OP_SHUFFLE8: {
            if (b < 0 || b > 8) {
                fprintf(stderr, "shuffle length outside [0,8]\n");
                return 2;
            }
            int values[8] = {0, 1, 2, 3, 4, 5, 6, 7};
            fp_rng_state = (uint64_t)a;
            fp_shuffle_ints(values, (int)b);
            store_u64((uint64_t)fp_rng_state, result);
            for (int index = 0; index < 8; index++)
                result[8 + index] = (unsigned char)values[index];
            result[16] = (unsigned char)b;
            break;
        }
        case OP_LOSS_TEXT: {
            char text[31];
            int length = snprintf(text, sizeof(text), "%.4f", fp_to_double(a));
            if (length < 0 || length >= (int)sizeof(text)) return 2;
            result[0] = (unsigned char)length;
            memcpy(result + 1, text, (size_t)length);
            break;
        }
        case OP_ROUND_F12: {
            int saturated;
            int64_t rounded = round_f12(a, &saturated);
            store_u64((uint64_t)rounded, result);
            result[8] = (unsigned char)saturated;
            break;
        }
        case OP_COMPUTE_PI:
            store_u64((uint64_t)fp_compute_pi(), result);
            break;
        default:
            fprintf(stderr, "unknown Phase 2 primitive operation %d\n", operation);
            return 2;
        }
        if (fwrite(result, 1, sizeof(result), stdout) != sizeof(result)) return 2;
    }
    return ferror(stdin) || fflush(stdout) != 0 ? 2 : 0;
}
