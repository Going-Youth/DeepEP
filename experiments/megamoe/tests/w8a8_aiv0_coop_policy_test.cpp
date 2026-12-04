// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "common/mega_moe_combine_policy.hpp"

namespace {

using namespace MegaMoeImpl;

inline void Require(bool cond, const char* expr, int line)
{
    if (!cond) {
        std::fprintf(stderr, "Check failed at line %d: %s\n", line, expr);
        std::abort();
    }
}

#define CHECK_TRUE(expr) Require(static_cast<bool>(expr), #expr, __LINE__)

void TestCombineOwnershipPartition()
{
    CHECK_TRUE(CountCombineTilesForCore(7U, 0U, 0U, 0U) == 0U);
    for (uint32_t waveTiles = 0U; waveTiles <= 64U; ++waveTiles) {
        const uint32_t aiv0Count = CountAiv0CombineTiles(waveTiles);
#if DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP == 0
        CHECK_TRUE(aiv0Count == 0U);
#else
        CHECK_TRUE(aiv0Count == std::min(waveTiles / 2U, COMBINE_PREFIX_MAX_AIV0_TILES));
#endif
        for (uint32_t ordinal = 0U; ordinal < aiv0Count; ++ordinal) {
            CHECK_TRUE(CombinePrefixOwner(ordinal, waveTiles) == 0U);
        }
        for (uint32_t ordinal = aiv0Count; ordinal < waveTiles; ++ordinal) {
            CHECK_TRUE(CombinePrefixOwner(ordinal, waveTiles) == 1U);
        }
    }
}

void TestMultiExpertWaveTileCountAndSequenceLockstep()
{
    const uint32_t cores = 24U;
    struct WaveSpec {
        std::vector<uint32_t> expertTiles;
        bool hotExpertFallback;
    };
    const std::vector<WaveSpec> waves = {
        {{16U, 32U}, false},      // 2 tiles per core -> active (k0=1) when enabled
        {{160U, 32U}, false},     // 8 tiles per core -> active (k0=4) when enabled
        {{16U}, false},           // 0 or 1 tile per core -> inactive (k0=0)
        {{192U}, true},           // hot-expert wave -> effectiveWaveTiles=0 fallback, sequence still advances by rawWaveTiles
        {{144U, 48U, 16U}, false} // 8 or 9 tiles per core -> active again after hot fallback
    };
    for (uint32_t core = 0U; core < cores; ++core) {
        uint32_t start = 7U % cores;
        int32_t aicSeq = 0;
        int32_t aiv0Seq = 0;
        int32_t aiv1Seq = 0;
        for (const auto& wave : waves) {
            uint32_t totalTiles = 0U;
            for (uint32_t t : wave.expertTiles) {
                totalTiles += t;
            }
            const uint32_t rawWaveTiles = CountCombineTilesForCore(totalTiles, start, core, cores);
            const uint32_t effectiveWaveTiles = wave.hotExpertFallback ? 0U : rawWaveTiles;
            const bool aiv0Active = CountAiv0CombineTiles(effectiveWaveTiles) > 0U;
            uint32_t ordinalAiv0 = 0U;
            uint32_t ordinalAiv1 = 0U;
            uint32_t curStart = start;
            uint32_t countedTiles = 0U;
            uint32_t ownedBy0 = 0U;
            uint32_t ownedBy1 = 0U;
            for (uint32_t expertTiles : wave.expertTiles) {
                const uint32_t first = (core + cores - curStart) % cores;
                for (uint32_t loopIdx = first; loopIdx < expertTiles; loopIdx += cores) {
                    ++countedTiles;
                    ++aicSeq;
                    ++aiv1Seq;
                    if (aiv0Active) {
                        if (CombinePrefixOwner(ordinalAiv1++, effectiveWaveTiles) == 1U) {
                            ++ownedBy1;
                        }
                        ++aiv0Seq;
                        if (CombinePrefixOwner(ordinalAiv0++, effectiveWaveTiles) == 0U) {
                            ++ownedBy0;
                        }
                    } else {
                        ++ownedBy1;
                    }
                }
                curStart = (curStart + expertTiles) % cores;
            }
            if (!aiv0Active) {
                aiv0Seq += static_cast<int32_t>(rawWaveTiles);
            }
            CHECK_TRUE(countedTiles == rawWaveTiles);
            CHECK_TRUE(ownedBy0 + ownedBy1 == rawWaveTiles);
            CHECK_TRUE(aicSeq == aiv0Seq);
            CHECK_TRUE(aicSeq == aiv1Seq);
            start = curStart;
        }
    }
}

void TestAdmissionAndHalfWaveGate()
{
    CHECK_TRUE(!HasReachableAiv0CoopWork(0U, 8U, 6U, 8U, 0U, 24U, 16U, 36U));
    CHECK_TRUE(!HasReachableAiv0CoopWork(1024U, 8U, 6U, 2U, 0U, 36U, 16U, 36U));
    CHECK_TRUE(!HasReachableAiv0CoopWork(4095U, 8U, 6U, 2U, 0U, 36U, 16U, 36U));
    CHECK_TRUE(!HasReachableAiv0CoopWork(4096U, 8U, 6U, 8U, 0U, 6U, 6U, 36U));   // 36 <= 36 (T <= 1)
    CHECK_TRUE(!HasReachableAiv0CoopWork(8192U, 8U, 6U, 2U, 0U, 18U, 16U, 36U)); // R06: seg/wave = 0.67 > 0.5
    CHECK_TRUE(!HasReachableAiv0CoopWork(8192U, 8U, 6U, 1U, 0U, 18U, 16U, 36U)); // E06: seg/wave = 1.33 > 0.5
    CHECK_TRUE(!HasReachableAiv0CoopWork(UINT64_MAX, 2U, UINT64_MAX, 1U, 0U, 4U, 16U, 36U));

    const bool e01 = HasReachableAiv0CoopWork(4096U, 8U, 6U, 2U, 0U, 18U, 28U, 36U);  // seg/wave = 0.33 <= 0.5
    const bool e04 = HasReachableAiv0CoopWork(4096U, 8U, 6U, 2U, 0U, 12U, 16U, 36U);  // seg/wave = 0.50 <= 0.5
    const bool cappedOverflow = HasReachableAiv0CoopWork(4096U, UINT64_MAX, UINT64_MAX, 1U, 100U, 4U, 16U, 36U);
#if DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP == 0
    CHECK_TRUE(!e01);
    CHECK_TRUE(!e04);
    CHECK_TRUE(!cappedOverflow);
    CHECK_TRUE(!UsesA8W8Gmm2Lag(4096U));
#else
    CHECK_TRUE(e01);
    CHECK_TRUE(e04);
    CHECK_TRUE(cappedOverflow);
    CHECK_TRUE(!UsesA8W8Gmm2Lag(4095U));
    CHECK_TRUE(UsesA8W8Gmm2Lag(4096U));
#endif
}

}  // namespace

int main()
{
    TestCombineOwnershipPartition();
    TestMultiExpertWaveTileCountAndSequenceLockstep();
    TestAdmissionAndHalfWaveGate();
    std::printf("PASS w8a8_aiv0_coop_policy (enabled=%d)\n", DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP);
    return 0;
}
