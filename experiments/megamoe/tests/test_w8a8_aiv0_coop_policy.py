# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.

from pathlib import Path
import shutil
import subprocess

import pytest


@pytest.mark.parametrize("enabled", [0, 1])
def test_w8a8_aiv0_coop_policy(tmp_path, enabled):
    compiler = shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("C++17 compiler is required")
    root = Path(__file__).resolve().parents[3]
    output = tmp_path / f"w8a8_aiv0_coop_policy_{enabled}"
    subprocess.run(
        [
            compiler,
            "-std=c++17",
            "-O2",
            f"-DDEEPEP_MEGAMOE_W8A8_ENABLE_AIV0_COOP={enabled}",
            f"-iquote{root / 'experiments/megamoe/csrc/kernels/mega_moe'}",
            str(Path(__file__).with_name("w8a8_aiv0_coop_policy_test.cpp")),
            "-o",
            str(output),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=90,
    )
    result = subprocess.run([str(output)], check=True, capture_output=True, text=True, timeout=90)
    assert f"PASS w8a8_aiv0_coop_policy (enabled={enabled})" in result.stdout
