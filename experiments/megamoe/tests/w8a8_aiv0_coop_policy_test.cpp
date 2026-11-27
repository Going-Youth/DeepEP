// Copyright (c) 2026 Huawei Technologies Co., Ltd.
// Licensed under CANN Open Software License Agreement Version 2.0.

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "common/mega_moe_combine_policy.hpp"

namespace {

using namespace MegaMoeImpl;

void TestCombineOwnershipPartition()
{
    for (uint32_t waveTiles = 0U; waveTiles <= 64U; ++waveTiles) {
        const uint32_t aiv0Count = CountAiv0CombineTiles(waveTiles);
#if DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP == 0
        assert(aiv0Count == 0U);
#else
        if (waveTiles <= COMBINE_PREFIX_MIN_AIV1_TILES) {
            assert(aiv0Count == 0U);
        } else {
            assert(aiv0Count >= 1U);
            assert(aiv0Count <= waveTiles / 2U);
            assert(waveTiles - aiv0Count >= COMBINE_PREFIX_MIN_AIV1_TILES);
        }
#endif
        uint32_t seen0 = 0U;
        uint32_t seen1 = 0U;
        for (uint32_t ordinal = 0U; ordinal < waveTiles; ++ordinal) {
            const uint16_t owner = CombinePrefixOwner(ordinal, waveTiles);
            assert(owner == 0U || owner == 1U);
            if (ordinal == 0U) {
                assert(owner == 1U);  // Lead tile always stays on AIV1
            }
            if (aiv0Count > 0U && ordinal >= waveTiles - (COMBINE_PREFIX_MIN_AIV1_TILES - 1U)) {
                assert(owner == 1U);  // Final >= 4 tail tiles always stay on AIV1
            }
            if (owner == 0U) {
                ++seen0;
            } else {
                ++seen1;
            }
        }
        assert(seen0 == aiv0Count);
        assert(seen0 + seen1 == waveTiles);
    }
}

void TestMultiExpertWaveTileCountAndSequenceLockstep()
{
    const uint32_t cores = 24U;
    const std::vector<std::vector<uint32_t>> waveExpertTiles = {
        {16U, 32U},      // 48 tiles total -> 2 per core (skipped)
        {160U, 32U},     // 192 tiles total -> 8 per core (active when enabled)
        {16U},           // 16 tiles total -> 0 or 1 per core (skipped)
        {144U, 48U, 16U} // 208 tiles total -> 8 or 9 per core (active when enabled)
    };
    for (uint32_t core = 0U; core < cores; ++core) {
        uint32_t start = 7U % cores;
        int32_t aicSeq = 0;
        int32_t aiv0Seq = 0;
        int32_t aiv1Seq = 0;
        for (const auto& experts : waveExpertTiles) {
            uint32_t totalTiles = 0U;
            for (uint32_t t : experts) {
                totalTiles += t;
            }
            const uint32_t rawWaveTiles = CountCombineTilesForCore(totalTiles, start, core, cores);
            const bool aiv0Active = CountAiv0CombineTiles(rawWaveTiles) > 0U;
            uint32_t ordinalAiv0 = 0U;
            uint32_t ordinalAiv1 = 0U;
            uint32_t curStart = start;
            uint32_t countedTiles = 0U;
            for (uint32_t expertTiles : experts) {
                const uint32_t first = (core + cores - curStart) % cores;
                for (uint32_t loopIdx = first; loopIdx < expertTiles; loopIdx += cores) {
                    ++countedTiles;
                    ++aicSeq;
                    ++aiv1Seq;
                    if (aiv0Active) {
                        (void)CombinePrefixOwner(ordinalAiv1++, rawWaveTiles);
                        ++aiv0Seq;
                        (void)CombinePrefixOwner(ordinalAiv0++, rawWaveTiles);
                    }
                }
                curStart = (curStart + expertTiles) % cores;
            }
            if (!aiv0Active) {
                aiv0Seq += static_cast<int32_t>(rawWaveTiles);
            }
            assert(countedTiles == rawWaveTiles);
            assert(aicSeq == aiv0Seq);
            assert(aicSeq == aiv1Seq);
            start = curStart;
        }
    }
}

void TestDispatchAssistPartition()
{
    for (uint32_t begin = 0U; begin <= 512U; begin += 37U) {
        for (uint32_t len = 0U; len <= 512U; len += 29U) {
            const uint32_t end = begin + len;
            for (uint32_t firstEnd : {0U, begin, begin + len / 3U, begin + len / 2U, end, end + 128U}) {
                const DispatchAssistRows d = GetDispatchAssistRows(begin, end, firstEnd);
                assert(d.begin == begin);
                assert(d.end >= d.begin && d.end <= end);
#if DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP == 0
                assert(d.end == d.begin);
#else
                if (firstEnd <= begin || len == 0U) {
                    assert(d.end == d.begin);
                } else {
                    const uint32_t stop = end < firstEnd ? end : firstEnd;
                    assert(d.end - d.begin == (stop - begin) / 2U);
                }
#endif
                // AIV0 covers [d.begin, d.end); AIV1 covers [begin, d.begin) U [d.end, end)
                const uint32_t totalCovered = (d.begin - begin) + (d.end - d.begin) + (end - d.end);
                assert(totalCovered == len);
            }
        }
    }
}

void TestStartupGroupAndReachability()
{
    // Under GemmIdentityBlockSwizzle<3, 0>, nTiles = 4, cores = 24:
    // band 0 (groups 0,1,2) has first tasks 0,1,2 < 24 -> true
    // band 1 (groups 3,4,5) has first tasks 12,13,14 < 24 -> true
    // band 2 (groups 6,7,8) has first tasks 24,25,26 >= 24 -> false
    for (uint32_t g = 0U; g < 6U; ++g) {
        assert(IsStartupGmm1Group(g, 9U, 4U, 0U, 24U));
    }
    for (uint32_t g = 6U; g < 9U; ++g) {
        assert(!IsStartupGmm1Group(g, 9U, 4U, 0U, 24U));
    }

    // Truly unreachable Decode (BS=4, EP=8, topK=6 => maxRankRows=192 < minWaveMGroups(8)*32=256)
    const bool unreachableDecode = HasReachableAiv0CoopWork(4U, 8U, 6U, 8U, 4U * 8U * 6U, 12U, 16U, 24U);
    assert(!unreachableDecode);
    // Low H/I shape where mGroupsPerWave(6) < minWaveMGroups(8) and BS < 4096 => unreachable
    const bool unreachableLowRatio = HasReachableAiv0CoopWork(1024U, 8U, 6U, 8U, 1024U * 8U * 6U, 6U, 16U, 24U);
    assert(!unreachableLowRatio);
    const bool largePrefill = HasReachableAiv0CoopWork(4096U, 8U, 6U, 8U, 4096U * 8U * 6U, 12U, 16U, 24U);
    const bool midPrefillHighRatio = HasReachableAiv0CoopWork(1024U, 8U, 6U, 8U, 1024U * 8U * 6U, 12U, 16U, 24U);
#if DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP == 0
    assert(!largePrefill);
    assert(!midPrefillHighRatio);
    assert(!UsesA8W8Gmm2Lag(4096U));
    assert(!UsesA8W8DispatchAssistAtRuntime(4096U));
#else
    assert(largePrefill);
    assert(midPrefillHighRatio);
    assert(!UsesA8W8Gmm2Lag(4095U));
    assert(UsesA8W8Gmm2Lag(4096U));
    assert(!UsesA8W8DispatchAssistAtRuntime(4095U));
    assert(UsesA8W8DispatchAssistAtRuntime(4096U));
#endif
}

}  // namespace

int main()
{
    TestCombineOwnershipPartition();
    TestMultiExpertWaveTileCountAndSequenceLockstep();
    TestDispatchAssistPartition();
    TestStartupGroupAndReachability();
    std::printf("PASS w8a8_aiv0_coop_policy (enabled=%d)\n", DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP);
    return 0;
}
