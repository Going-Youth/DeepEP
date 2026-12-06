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

#if defined(__CCE_AICORE__) || defined(__NPU_ARCH__) || defined(__DAV_C310_CUBE__) || defined(__DAV_C310_VEC__)
#define MEGA_MOE_POLICY_INLINE __aicore__ inline
#define MEGA_MOE_POLICY_DEVICE_BUILD 1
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

constexpr uint32_t ARCH35_A8W8_GMM2_LAG_MIN_TOKENS_PER_RANK = 4096U;
// Cap AIV0 Combine tiles per wave at 15, aligned with ops-transformer CombinePrefix policy.
constexpr uint32_t COMBINE_PREFIX_MAX_AIV0_TILES = 15U;

MEGA_MOE_POLICY_INLINE bool UsesA8W8Aiv0Coop()
{
    return DEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP == 1;
}

MEGA_MOE_POLICY_INLINE bool UsesA8W8Gmm2Lag(uint64_t tokenNum)
{
    return UsesA8W8Aiv0Coop() && tokenNum >= ARCH35_A8W8_GMM2_LAG_MIN_TOKENS_PER_RANK;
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
    if (!UsesA8W8Aiv0Coop()) {
        return 0U;
    }
    const uint32_t half = waveTiles / 2U;
    return half < COMBINE_PREFIX_MAX_AIV0_TILES ? half : COMBINE_PREFIX_MAX_AIV0_TILES;
}

MEGA_MOE_POLICY_INLINE uint16_t CombinePrefixOwner(uint32_t ordinal, uint32_t waveTiles)
{
    return ordinal < CountAiv0CombineTiles(waveTiles) ? 0U : 1U;
}

MEGA_MOE_POLICY_INLINE uint64_t SaturatingMulU64(uint64_t a, uint64_t b)
{
    return (a == 0U || b <= UINT64_MAX / a) ? a * b : UINT64_MAX;
}

// Enable CombinePrefix on lagged multi-wave calls when a full wave gives at least one core >= 2 tiles
// and the expected contiguous per-(expert, source_rank) segment does not exceed half a wave.
MEGA_MOE_POLICY_INLINE bool HasReachableAiv0CoopWork(uint64_t tokenNum, uint64_t epWorldSize, uint64_t topK,
                                                     uint64_t moeExpertPerRank, uint64_t maxOutputSize,
                                                     uint64_t mGroupsPerWave, uint64_t gmm2TilesPerMGroup,
                                                     uint32_t aicNum)
{
    if (!UsesA8W8Aiv0Coop() || tokenNum < ARCH35_A8W8_GMM2_LAG_MIN_TOKENS_PER_RANK || epWorldSize == 0U ||
        topK == 0U || moeExpertPerRank == 0U || mGroupsPerWave == 0U || gmm2TilesPerMGroup == 0U || aicNum == 0U) {
        return false;
    }
    if (SaturatingMulU64(mGroupsPerWave, gmm2TilesPerMGroup) <= static_cast<uint64_t>(aicNum)) {
        return false;
    }
    if (epWorldSize > 1U) {
#if defined(__SIZEOF_INT128__) && !defined(MEGA_MOE_POLICY_DEVICE_BUILD)
        unsigned __int128 expectedRankRows =
            static_cast<unsigned __int128>(tokenNum) * static_cast<unsigned __int128>(topK);
        if (maxOutputSize > 0U && expectedRankRows > static_cast<unsigned __int128>(maxOutputSize)) {
            expectedRankRows = static_cast<unsigned __int128>(maxOutputSize);
        }
        if ((expectedRankRows - 1U) / epWorldSize / moeExpertPerRank / mGroupsPerWave >= 128U) {
            return false;
        }
#else
        if (maxOutputSize == 0U && topK > UINT64_MAX / tokenNum) {
            return false;
        }
        uint64_t expectedRankRows = SaturatingMulU64(tokenNum, topK);
        if (maxOutputSize > 0U && expectedRankRows > maxOutputSize) {
            expectedRankRows = maxOutputSize;
        }
        if ((expectedRankRows - 1U) / epWorldSize / moeExpertPerRank / mGroupsPerWave >= 128U) {
            return false;
        }
#endif
    }
    return true;
}

}  // namespace MegaMoeImpl

#undef MEGA_MOE_POLICY_DEVICE_BUILD
#undef MEGA_MOE_POLICY_INLINE
#endif  // MEGA_MOE_COMBINE_POLICY_H
