/*
 * xoshiro256++ 1.0 implementation for AiRng
 *
 * Original xoshiro256++ algorithm and reference design by:
 *   David Blackman (blackman@acm.org)
 *   Sebastiano Vigna (vigna@acm.org)
 *
 * Original reference implementations are released by the authors under
 * CC0 1.0 Universal (Public Domain Dedication):
 *   https://creativecommons.org/publicdomain/zero/1.0/
 *
 * STB-style single-header library:
 *   In ONE .c file, define AIRNG_IMPLEMENTATION before #include "ai_rng.h".
 *   Optionally define AIRNG_DEF (e.g., `static` or `extern`) to control linkage.
 */

#ifndef AI_RNG_H
#define AI_RNG_H

#include <stdint.h>

#ifndef AIRNG_DEF
#define AIRNG_DEF
#endif

typedef struct {
    uint64_t s[4];
} AiRng;

AIRNG_DEF void ai_rng_seed(AiRng *state, uint64_t seed);
AIRNG_DEF uint64_t ai_rng_u64(AiRng *state);
AIRNG_DEF uint32_t ai_rng_bound(AiRng *state, uint32_t bound);
AIRNG_DEF float ai_rng_float(AiRng *state);
AIRNG_DEF float ai_rng_range(AiRng *state, float min, float max);
AIRNG_DEF float ai_rng_normal(AiRng *state);
AIRNG_DEF void ai_rng_jump(AiRng *state);

#endif // AI_RNG_H

#ifdef AIRNG_IMPLEMENTATION

#include <math.h>

static inline uint64_t ai_rng__rotl(uint64_t x, int k) {
    k &= 63;
    return (x << k) | (x >> ((64 - k) & 63));
}

// 1. Seed safely via SplitMix64 (ensures valid non-zero state)
AIRNG_DEF void ai_rng_seed(AiRng *state, uint64_t seed) {
    for (int i = 0; i < 4; i++) {
        uint64_t z = (seed += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        state->s[i] = z ^ (z >> 31);
    }
    // Fallback if seed happened to produce all zeros
    if ((state->s[0] | state->s[1] | state->s[2] | state->s[3]) == 0) {
        state->s[0] = 0x123456789ABCDEF0ULL;
    }
}

// 2. Core xoshiro256++ 64-bit generator
AIRNG_DEF uint64_t ai_rng_u64(AiRng *state) {
    const uint64_t result = ai_rng__rotl(state->s[0] + state->s[3], 23) + state->s[0];
    const uint64_t t = state->s[1] << 17;

    state->s[2] ^= state->s[0];
    state->s[3] ^= state->s[1];
    state->s[1] ^= state->s[2];
    state->s[0] ^= state->s[3];

    state->s[2] ^= t;
    state->s[3] = ai_rng__rotl(state->s[3], 45);

    return result;
}

// 3. Unbiased integer in [0, bound) using Lemire's method
AIRNG_DEF uint32_t ai_rng_bound(AiRng *state, uint32_t bound) {
    uint32_t x = (uint32_t)ai_rng_u64(state);
    uint64_t m = (uint64_t)x * (uint64_t)bound;
    uint32_t l = (uint32_t)m;
    if (l < bound) {
        uint32_t t = (0u - bound) % bound;
        while (l < t) {
            x = (uint32_t)ai_rng_u64(state);
            m = (uint64_t)x * (uint64_t)bound;
            l = (uint32_t)m;
        }
    }
    return (uint32_t)(m >> 32);
}

// 4. Uniform float in [0.0f, 1.0f)
AIRNG_DEF float ai_rng_float(AiRng *state) { return (ai_rng_u64(state) >> 40) * 0x1.0p-24f; }

// 5. Uniform float in [min, max)
AIRNG_DEF float ai_rng_range(AiRng *state, float min, float max) {
    return min + ai_rng_float(state) * (max - min);
}

// 6. Standard Normal distribution (mean 0.0, std 1.0)
AIRNG_DEF float ai_rng_normal(AiRng *state) {
    float u1 = ai_rng_float(state);
    float u2 = ai_rng_float(state);
    if (u1 < 1e-7f) {
        u1 = 1e-7f;
    }
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530718f * u2);
}

// 7. Jump function: advances state by 2^128 steps (ideal for multi-threading)
AIRNG_DEF void ai_rng_jump(AiRng *state) {
    static const uint64_t JUMP[] = {0x180ec6d33cfd0abaULL, 0xd5a61266f0c9392cULL,
                                    0xa9582618e03fc9aaULL, 0x39abdc4529b1661cULL};
    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    for (int i = 0; i < 4; i++) {
        for (int b = 0; b < 64; b++) {
            if (JUMP[i] & (1ULL << b)) {
                s0 ^= state->s[0];
                s1 ^= state->s[1];
                s2 ^= state->s[2];
                s3 ^= state->s[3];
            }
            ai_rng_u64(state);
        }
    }
    state->s[0] = s0;
    state->s[1] = s1;
    state->s[2] = s2;
    state->s[3] = s3;
}

#endif // AIRNG_IMPLEMENTATION
