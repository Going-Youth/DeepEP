/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See third-party/cann.LICENSE for the full text of the License.
 */

#ifndef MEGA_MOE_COMBINE_POLICY_H
#define MEGA_MOE_COMBINE_POLICY_H

#include <cstdint>

#if defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#define MEGA_MOE_POLICY_INLINE __forceinline__[aicore]
#else
#define MEGA_MOE_POLICY_INLINE inline
#endif

// Compile-time toggle for Arch35 (Ascend950) W8A8 AIV0-to-AIV1 cooperative scheduling.
// Set -DDEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP=0 to compare directly against the unmodified baseline.
#ifndef DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP
#define DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP 1
#endif
static_assert(DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP == 0 || DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP == 1,
              "DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP must be 0 or 1");

namespace MegaMoeImpl {

// Arch35 (Ascend950) A8W8 thresholds aligned with ops-transformer mega-moe-20261109.
constexpr uint32_t ARCH35_A8W8_GMM2_LAG_MIN_TOKENS_PER_RANK = 4096U;
// Reserve 1 lead tile on AIV1 (immediate launch while AIV0 finishes SwiGLU) and
// 4 tail tiles on AIV1 so AIV0 finishes its UB release barrier ahead of GMM1(w+1).
constexpr uint32_t COMBINE_PREFIX_MIN_AIV1_TILES = 5U;
// Require at least 32 valid rows per 256-row M-group (1/8 tile fill) so sparse
// Decode waves (hidden under Cube weight loads) skip AIV0 handshake overhead.
constexpr uint32_t COMBINE_PREFIX_MIN_AVG_ROWS_PER_GROUP = 32U;

MEGA_MOE_POLICY_INLINE bool UsesA8W8Aiv0Coop()
{
    return DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP == 1;
}

MEGA_MOE_POLICY_INLINE bool UsesA8W8Gmm2Lag(uint64_t tokenNum)
{
    return UsesA8W8Aiv0Coop() && tokenNum >= ARCH35_A8W8_GMM2_LAG_MIN_TOKENS_PER_RANK;
}

MEGA_MOE_POLICY_INLINE bool UsesA8W8DispatchAssistAtRuntime(uint64_t tokenNum)
{
    return UsesA8W8Aiv0Coop() && tokenNum >= ARCH35_A8W8_GMM2_LAG_MIN_TOKENS_PER_RANK;
}

struct DispatchAssistRows {
    uint32_t begin;
    uint32_t end;
};

MEGA_MOE_POLICY_INLINE DispatchAssistRows GetDispatchAssistRows(uint32_t begin, uint32_t end, uint32_t firstGroupEnd)
{
    if (!UsesA8W8Aiv0Coop() || end <= begin) {
        return {begin, begin};
    }
    const uint32_t stop = end < firstGroupEnd ? end : firstGroupEnd;
    return {begin, begin + (stop > begin ? (stop - begin) / 2U : 0U)};
}

MEGA_MOE_POLICY_INLINE uint32_t CountCombineTilesForCore(uint32_t tiles, uint32_t start, uint32_t core, uint32_t cores)
{
    if (cores == 0U) {
        return 0U;
    }
    const uint32_t first = (core + cores - start) % cores;
    return first < tiles ? 1U + (tiles - 1U - first) / cores : 0U;
}

MEGA_MOE_POLICY_INLINE uint32_t CountAiv0CombineTiles(uint32_t waveTiles)
{
    if (!UsesA8W8Aiv0Coop() || waveTiles <= COMBINE_PREFIX_MIN_AIV1_TILES) {
        return 0U;
    }
    const uint32_t tailLimited = waveTiles - COMBINE_PREFIX_MIN_AIV1_TILES;
    const uint32_t half = waveTiles / 2U;
    return tailLimited < half ? tailLimited : half;
}

// Ordinal 0 stays on AIV1 for zero-wait startup; ordinals [1, aiv0Tiles] go to AIV0;
// the final >= 4 tiles stay on AIV1 so AIV0 releases UB ahead of the next wave's GMM1.
MEGA_MOE_POLICY_INLINE uint16_t CombinePrefixOwner(uint32_t ordinal, uint32_t waveTiles)
{
    const uint32_t aiv0Tiles = CountAiv0CombineTiles(waveTiles);
    return (ordinal >= 1U && ordinal <= aiv0Tiles) ? 0U : 1U;
}

MEGA_MOE_POLICY_INLINE uint64_t SaturatingMulU64(uint64_t a, uint64_t b)
{
    return (a == 0U || b <= UINT64_MAX / a) ? a * b : UINT64_MAX;
}

// Exact algebraic reachability check: returns false only when neither Wave-0
// DispatchAssist nor Combine AIV0 tile ownership can be non-zero on any wave.
MEGA_MOE_POLICY_INLINE bool HasReachableAiv0CoopWork(uint64_t tokenNum, uint64_t epWorldSize, uint64_t topK,
                                                     uint64_t moeExpertPerRank, uint64_t maxOutputSize,
                                                     uint64_t mGroupsPerWave, uint64_t gmm2TilesPerMGroup,
                                                     uint32_t aicNum)
{
    if (!UsesA8W8Aiv0Coop()) {
        return false;
    }
    if (UsesA8W8DispatchAssistAtRuntime(tokenNum)) {
        return true;
    }
    if (tokenNum == 0U || epWorldSize == 0U || topK == 0U || moeExpertPerRank == 0U || mGroupsPerWave == 0U ||
        gmm2TilesPerMGroup == 0U || aicNum == 0U) {
        return false;
    }
    const uint64_t maxRowsPerExpert = SaturatingMulU64(tokenNum, epWorldSize);
    const uint64_t localHitsPerToken = topK < moeExpertPerRank ? topK : moeExpertPerRank;
    uint64_t maxRankRows = SaturatingMulU64(maxRowsPerExpert, localHitsPerToken);
    if (maxOutputSize > 0U && maxRankRows > maxOutputSize) {
        maxRankRows = maxOutputSize;
    }
    const uint64_t minWaveMGroups =
        (static_cast<uint64_t>(COMBINE_PREFIX_MIN_AIV1_TILES) * static_cast<uint64_t>(aicNum)) / gmm2TilesPerMGroup +
        1U;
    if (mGroupsPerWave < minWaveMGroups || maxRowsPerExpert < COMBINE_PREFIX_MIN_AVG_ROWS_PER_GROUP ||
        maxRankRows < SaturatingMulU64(minWaveMGroups, COMBINE_PREFIX_MIN_AVG_ROWS_PER_GROUP)) {
        return false;
    }
    const uint64_t maxGroupsPerExpert = maxRowsPerExpert / 256U + (maxRowsPerExpert % 256U != 0U ? 1U : 0U);
    const uint64_t maxNonEmptyExperts = moeExpertPerRank < maxRankRows ? moeExpertPerRank : maxRankRows;
    uint64_t maxRankMGroups =
        maxNonEmptyExperts == 0U ? 0U : (maxRankRows - maxNonEmptyExperts) / 256U + maxNonEmptyExperts;
    const uint64_t perExpertCap = SaturatingMulU64(moeExpertPerRank, maxGroupsPerExpert);
    if (maxRankMGroups > perExpertCap) {
        maxRankMGroups = perExpertCap;
    }
    return maxRankMGroups >= minWaveMGroups;
}

// The first task of an M group under GemmIdentityBlockSwizzle<3, 0>.
// First-wave expert tasks are concatenated; only the first `cores` tasks
// can be the first task on their respective AIC.
MEGA_MOE_POLICY_INLINE bool IsStartupGmm1Group(uint32_t group, uint32_t groups, uint32_t nTiles,
                                               uint64_t precedingTiles, uint32_t cores)
{
    const uint32_t first = group / 3U * 3U;
    return precedingTiles + static_cast<uint64_t>(first) * nTiles + group - first < cores && group < groups;
}

}  // namespace MegaMoeImpl

#undef MEGA_MOE_POLICY_INLINE
#endif  // MEGA_MOE_COMBINE_POLICY_H
