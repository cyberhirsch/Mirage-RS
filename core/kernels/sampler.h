// Owen-scrambled, index-shuffled Sobol samples (Burley 2020, "Practical Hash-based
// Owen Scrambling"). Each path vertex takes 4D groups; every group has its own seed,
// so groups are decorrelated by padding rather than by higher Sobol dimensions.
#pragma once

#include "vec_math.h"

// Direction numbers for Sobol dimensions 2 and 3 (Joe-Kuo). Dimensions 0 and 1 are
// computed directly. Global, not __constant__: lanes read different entries, which
// constant memory would serialise.
__device__ const unsigned int kSobolDirections[2][32] = {
    {0x80000000u, 0xc0000000u, 0x60000000u, 0x90000000u, 0xe8000000u, 0x5c000000u, 0x8e000000u, 0xc5000000u,
     0x68800000u, 0x9cc00000u, 0xee600000u, 0x55900000u, 0x80680000u, 0xc09c0000u, 0x60ee0000u, 0x90550000u,
     0xe8808000u, 0x5cc0c000u, 0x8e606000u, 0xc5909000u, 0x6868e800u, 0x9c9c5c00u, 0xeeee8e00u, 0x5555c500u,
     0x8000e880u, 0xc0005cc0u, 0x60008e60u, 0x9000c590u, 0xe8006868u, 0x5c009c9cu, 0x8e00eeeeu, 0xc5005555u},
    {0x80000000u, 0xc0000000u, 0x20000000u, 0x50000000u, 0xf8000000u, 0x74000000u, 0xa2000000u, 0x93000000u,
     0xd8800000u, 0x25400000u, 0x59e00000u, 0xe6d00000u, 0x78080000u, 0xb40c0000u, 0x82020000u, 0xc3050000u,
     0x208f8000u, 0x51474000u, 0xfbea2000u, 0x75d93000u, 0xa0858800u, 0x914e5400u, 0xdbe79e00u, 0x25db6d00u,
     0x58800080u, 0xe54000c0u, 0x79e00020u, 0xb6d00050u, 0x800800f8u, 0xc00c0074u, 0x200200a2u, 0x50050093u},
};

TLX_FN unsigned int sobol(unsigned int index, int dim)
{
    if (dim == 0)
        return __brev(index);  // van der Corput
    unsigned int x = 0;
    if (dim == 1) {  // Pascal matrix: each direction number is the previous one xor itself >> 1
        for (unsigned int v = 0x80000000u; index != 0; index >>= 1, v ^= v >> 1)
            if (index & 1u)
                x ^= v;
        return x;
    }
    const unsigned int* directions = kSobolDirections[dim - 2];
    while (index != 0) {
        const int bit = __ffs(index) - 1;
        x ^= directions[bit];
        index &= index - 1;
    }
    return x;
}

TLX_FN unsigned int laineKarrasPermutation(unsigned int x, unsigned int seed)
{
    x += seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}

TLX_FN unsigned int nestedUniformScramble(unsigned int x, unsigned int seed)
{
    return __brev(laineKarrasPermutation(__brev(x), seed));
}

TLX_FN unsigned int hashCombine(unsigned int seed, unsigned int v)
{
    return seed ^ (v + (seed << 6) + (seed >> 2));
}

TLX_FN unsigned int mixHash(unsigned int v)  // lowbias32 (Wellons)
{
    v ^= v >> 16;
    v *= 0x7feb352du;
    v ^= v >> 15;
    v *= 0x846ca68bu;
    v ^= v >> 16;
    return v;
}

TLX_FN float toUnitFloat(unsigned int x)
{
    return (x >> 8) * (1.0f / 16777216.0f);
}

// One pixel's sample stream: sample index within the render, seed from pixel and render seed.
struct Sampler {
    unsigned int index;
    unsigned int seed;

    // Group ids name what the four numbers are for; see the path loop.
    __forceinline__ __device__ float4 get4(unsigned int group) const
    {
        const unsigned int s = mixHash(hashCombine(seed, group));
        const unsigned int i = nestedUniformScramble(index, s);
        return make_float4(toUnitFloat(nestedUniformScramble(sobol(i, 0), mixHash(hashCombine(s, 0)))),
                           toUnitFloat(nestedUniformScramble(sobol(i, 1), mixHash(hashCombine(s, 1)))),
                           toUnitFloat(nestedUniformScramble(sobol(i, 2), mixHash(hashCombine(s, 2)))),
                           toUnitFloat(nestedUniformScramble(sobol(i, 3), mixHash(hashCombine(s, 3)))));
    }
};
