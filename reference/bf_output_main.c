/* SPDX-License-Identifier: Apache-2.0 */
/* Copyright (c) 2026 Nenad Mićić */
/* Host oracle for the exact Phase 1 Brainfuck transcript contract. */

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define SAMPLE_COUNT 20
#define SAMPLE_BYTES 9
#define FNV64_OFFSET UINT64_C(14695981039346656037)
#define FNV64_PRIME UINT64_C(1099511628211)
#define EXPECTED_SAMPLE_HASH UINT64_C(0x0f6b22da7c9b715b)
#define EXPECTED_LOGIT_HASH UINT64_C(0x0610f72f01c199cb)
#define EXPECTED_STEPS UINT32_C(122)

int mgpt_load_mem(const void *buffer, size_t length);
int mgpt_generate_sample(char output[SAMPLE_BYTES]);
void mgpt_observer_reset(void);
uint64_t mgpt_observer_hash(void);
uint32_t mgpt_observer_steps_count(void);

static uint64_t observe_sample(uint64_t hash, const char *sample)
{
    while (*sample != '\0') {
        hash ^= (uint8_t)*sample++;
        hash *= FNV64_PRIME;
    }
    hash ^= (uint8_t)'\n';
    return hash * FNV64_PRIME;
}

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

int main(int argc, char **argv)
{
    if (argc != 2) {
        fprintf(stderr, "usage: %s MODEL.mgwi\n", argv[0]);
        return 2;
    }
    void *buffer = NULL;
    size_t length = 0;
    if (read_file(argv[1], &buffer, &length) != 0 ||
        mgpt_load_mem(buffer, length) != 0) {
        fprintf(stderr, "cannot load %s\n", argv[1]);
        free(buffer);
        return 2;
    }

    char samples[SAMPLE_COUNT][SAMPLE_BYTES] = {{0}};
    uint64_t sample_hash = FNV64_OFFSET;
    mgpt_observer_reset();
    for (int sample = 0; sample < SAMPLE_COUNT; ++sample) {
        mgpt_generate_sample(samples[sample]);
        sample_hash = observe_sample(sample_hash, samples[sample]);
    }
    uint64_t logit_hash = mgpt_observer_hash();
    uint32_t steps = mgpt_observer_steps_count();
    int pass = sample_hash == EXPECTED_SAMPLE_HASH &&
               logit_hash == EXPECTED_LOGIT_HASH &&
               steps == EXPECTED_STEPS;

    printf("LANE brainfuck sample_hash=%016" PRIx64
           " logits_hash=%016" PRIx64 " steps=%" PRIu32 "\n",
           sample_hash, logit_hash, steps);
    for (int sample = 0; sample < SAMPLE_COUNT; ++sample)
        printf("SAMPLE %02d %s\n", sample + 1, samples[sample]);
    printf("BF_GATE=%s\n\n", pass ? "PASS" : "FAIL");
    free(buffer);
    return 0;
}
