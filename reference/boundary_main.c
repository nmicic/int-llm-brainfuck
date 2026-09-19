/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Nenad Mićić */
/* One-sample zero-RNG oracle for the eight-position Phase 1 boundary. */

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MODEL_BYTES 29944
#define RNG_OFFSET 29936
#define SAMPLE_BYTES 9
#define FNV64_OFFSET UINT64_C(14695981039346656037)
#define FNV64_PRIME UINT64_C(1099511628211)

int mgpt_load_mem(const void *buffer, size_t length);
int mgpt_generate_sample(char output[SAMPLE_BYTES]);
void mgpt_observer_reset(void);
uint64_t mgpt_observer_hash(void);
uint32_t mgpt_observer_steps_count(void);

static int read_file(const char *path, void **buffer_out, size_t *length_out)
{
    FILE *stream = fopen(path, "rb");
    if (!stream || fseek(stream, 0, SEEK_END) != 0) return -1;
    long length = ftell(stream);
    if (length <= 0 || fseek(stream, 0, SEEK_SET) != 0) {
        fclose(stream);
        return -1;
    }
    void *buffer = malloc((size_t)length);
    if (!buffer || fread(buffer, 1, (size_t)length, stream) !=
                       (size_t)length) {
        free(buffer);
        fclose(stream);
        return -1;
    }
    fclose(stream);
    *buffer_out = buffer;
    *length_out = (size_t)length;
    return 0;
}

static uint64_t observe_sample(uint64_t hash, const char *sample)
{
    while (*sample != '\0') {
        hash ^= (uint8_t)*sample++;
        hash *= FNV64_PRIME;
    }
    hash ^= (uint8_t)'\n';
    return hash * FNV64_PRIME;
}

static int emit_u64(uint64_t value)
{
    for (int byte = 0; byte < 8; ++byte)
        if (fputc((int)(value >> (8 * byte)) & 0xff, stdout) == EOF)
            return -1;
    return 0;
}

static int emit_u32(uint32_t value)
{
    for (int byte = 0; byte < 4; ++byte)
        if (fputc((int)(value >> (8 * byte)) & 0xff, stdout) == EOF)
            return -1;
    return 0;
}

int main(int argc, char **argv)
{
    static const uint8_t canonical_rng[8] = {
        0x4c, 0xbf, 0xd2, 0x0a, 0x86, 0x8e, 0x29, 0xdb,
    };
    if (argc != 2) {
        fprintf(stderr, "usage: %s MODEL.mgwi\n", argv[0]);
        return 2;
    }
    void *buffer = NULL;
    size_t length = 0;
    if (read_file(argv[1], &buffer, &length) != 0 ||
        length != MODEL_BYTES ||
        memcmp((uint8_t *)buffer + RNG_OFFSET, canonical_rng,
               sizeof(canonical_rng)) != 0) {
        fprintf(stderr, "cannot load canonical %s\n", argv[1]);
        free(buffer);
        return 2;
    }
    memset((uint8_t *)buffer + RNG_OFFSET, 0, sizeof(canonical_rng));
    if (mgpt_load_mem(buffer, length) != 0) {
        fprintf(stderr, "cannot decode %s\n", argv[1]);
        free(buffer);
        return 2;
    }

    char sample[SAMPLE_BYTES] = {0};
    mgpt_observer_reset();
    int sample_length = mgpt_generate_sample(sample);
    uint64_t sample_hash = observe_sample(FNV64_OFFSET, sample);
    uint64_t logit_hash = mgpt_observer_hash();
    uint32_t steps = mgpt_observer_steps_count();
    if (sample_length != 8 || steps != 8 ||
        memcmp(sample, "aaaaaaaa", 8) != 0) {
        fprintf(stderr, "zero-RNG boundary precondition failed\n");
        free(buffer);
        return 1;
    }

    if (fwrite("BFBD", 1, 4, stdout) != 4 ||
        emit_u64(sample_hash) != 0 || emit_u64(logit_hash) != 0 ||
        emit_u32(steps) != 0 || fputc(sample_length, stdout) == EOF ||
        fwrite(sample, 1, 8, stdout) != 8 || fflush(stdout) != 0) {
        fprintf(stderr, "boundary oracle output failed\n");
        free(buffer);
        return 1;
    }
    free(buffer);
    return 0;
}
