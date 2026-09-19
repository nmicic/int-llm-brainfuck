/* SPDX-License-Identifier: Apache-2.0 */
/* C oracle for the Brainfuck primitive binary protocol. */

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../../reference/fp_math.h"

static uint64_t load_u64(const unsigned char *bytes)
{
    uint64_t value = 0;
    for (int i = 7; i >= 0; --i) value = (value << 8) | bytes[i];
    return value;
}

static int16_t load_i16(const unsigned char *bytes)
{
    return (int16_t)((uint16_t)bytes[0] | (uint16_t)bytes[1] << 8);
}

static void store_u64(uint64_t value, unsigned char *bytes)
{
    for (int i = 0; i < 8; ++i) {
        bytes[i] = (unsigned char)value;
        value >>= 8;
    }
}

static void store_u128(fp_u128 value, unsigned char *bytes)
{
    for (int i = 0; i < 16; ++i) {
        bytes[i] = (unsigned char)value;
        value >>= 8;
    }
}

static uint64_t xorshift(uint64_t value)
{
    value ^= value << 13;
    value ^= value >> 7;
    value ^= value << 17;
    return value;
}

int main(void)
{
    int operation;
    unsigned char operands[16], result[32];
    while ((operation = fgetc(stdin)) != EOF) {
        if (fread(operands, 1, sizeof(operands), stdin) != sizeof(operands)) {
            fprintf(stderr, "truncated primitive record\n");
            return 2;
        }
        uint64_t ua = load_u64(operands);
        uint64_t ub = load_u64(operands + 8);
        int64_t a = (int64_t)ua, b = (int64_t)ub;
        size_t output_size = 0;
        memset(result, 0, sizeof(result));
        switch (operation) {
        case 1: store_u64(ua + ub, result); output_size = 8; break;
        case 2: store_u64(ua - ub, result); output_size = 8; break;
        case 3: store_u64(0 - ua, result); output_size = 8; break;
        case 4: result[0] = ua == ub; output_size = 1; break;
        case 5: result[0] = ua < ub; output_size = 1; break;
        case 6: result[0] = a < b; output_size = 1; break;
        case 7:
            store_u64(ub >= 64 ? 0 : ua << ub, result); output_size = 8; break;
        case 8:
            store_u64(ub >= 64 ? 0 : ua >> ub, result); output_size = 8; break;
        case 9:
            store_u64(ub >= 64 ? (a < 0 ? UINT64_MAX : 0) :
                      (uint64_t)(a >> ub), result); output_size = 8; break;
        case 10:
            result[0] = ua ? (unsigned char)__builtin_clzll(ua) : 64;
            output_size = 1; break;
        case 11: store_u64(ua ^ ub, result); output_size = 8; break;
        case 12: store_u64(xorshift(ua), result); output_size = 8; break;
        case 13:
            store_u128((fp_u128)((fp_i128)a * (fp_i128)b), result);
            output_size = 16; break;
        case 14: {
            int16_t q = load_i16(operands + 8);
            fp_i128 product = (fp_i128)a * q;
            store_u64((uint64_t)(int64_t)(product >> 12), result);
            output_size = 8; break;
        }
        case 15: store_u64((uint64_t)fp_mul(a, b), result); output_size = 8; break;
        case 16:
            if (b == 0) { fprintf(stderr, "division by zero record\n"); return 2; }
            store_u64((uint64_t)fp_div(a, b), result); output_size = 8; break;
        case 17: store_u64((uint64_t)fp_inv_sqrt(a), result); output_size = 8; break;
        case 18: store_u64((uint64_t)fp_safe_exp(a), result); output_size = 8; break;
        case 19: {
            uint64_t hash = ua ^ (uint8_t)ub;
            store_u64(hash * UINT64_C(1099511628211), result);
            output_size = 8; break;
        }
        case 20: {
            uint64_t next = xorshift(ua);
            store_u64(next, result);
            store_u64(next >> 16, result + 8);
            output_size = 16; break;
        }
        case 21: {
            char text[32];
            int length = snprintf(text, sizeof(text), "%" PRIu64, ua);
            result[0] = (unsigned char)length;
            memcpy(result + 1, text, (size_t)length);
            output_size = 21; break;
        }
        case 22:
            snprintf((char *)result, 17, "%016" PRIx64, ua);
            output_size = 16; break;
        case 23: {
            int64_t expanded = (int64_t)load_i16(operands) * INT64_C(68719476736);
            store_u64((uint64_t)expanded, result);
            output_size = 8; break;
        }
        default:
            fprintf(stderr, "unknown primitive operation %d\n", operation);
            return 2;
        }
        if (fwrite(result, 1, output_size, stdout) != output_size) return 2;
    }
    return ferror(stdin) || fflush(stdout) != 0 ? 2 : 0;
}
