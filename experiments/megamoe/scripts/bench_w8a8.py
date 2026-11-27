#!/usr/bin/env python3
# Copyright (c) 2026 Huawei Technologies Co., Ltd.
# Licensed under CANN Open Software License Agreement Version 2.0.

"""Standalone Ascend950 W8A8 (fp8xfp8) accuracy and latency benchmark for MegaMoE.

Launch with torchrun on 2..128 NPUs, e.g.:
  torchrun --standalone --nproc-per-node=8 experiments/megamoe/scripts/bench_w8a8.py \
      --bs 4096 --hidden 4096 --intermediate 1024 --experts-per-rank 8 --topk 6 --input bf16
"""

import argparse
import os
import statistics


def _build_routing(bs: int, topk: int, num_experts: int, mode: str, rank: int, seed: int):
    import torch

    if mode == "balanced":
        flat = torch.arange(bs * topk, dtype=torch.int64)
        idx = ((flat + rank * topk) % num_experts).view(bs, topk).to(torch.int32)
        return idx
    gen = torch.Generator().manual_seed(seed + rank)
    scores = torch.rand((bs, num_experts), generator=gen)
    if mode == "skewed":
        scores[:, : max(1, num_experts // 8)] += 2.0
    return torch.topk(scores, k=topk, dim=1).indices.to(torch.int32)


def _cpu_reference(x_fp8, x_sf_u8, topk_idx, topk_weights, w1_fp8, w1_sf_u8, w2_fp8, w2_sf_u8, ep_group):
    import torch
    import torch.distributed as dist

    def dequant_mx(data_fp8, sf_u8):
        # data: [..., K], sf_u8: [..., ceil(K/32)] E8M0 unsigned biased exponent (bias=127)
        x = data_fp8.to(torch.float32)
        exp = sf_u8.to(torch.int32) - 127
        scale = torch.where(sf_u8 == 0, torch.zeros_like(exp, dtype=torch.float32), torch.ldexp(torch.ones_like(exp, dtype=torch.float32), exp))
        scale = scale.repeat_interleave(32, dim=-1)[..., : x.shape[-1]]
        return x * scale

    world = dist.get_world_size(ep_group)
    rank = dist.get_rank(ep_group)
    local_e = w1_fp8.shape[0]
    bs, h = x_fp8.shape
    inter = w2_fp8.shape[2]
    topk = topk_idx.shape[1]

    x_f32 = dequant_mx(x_fp8.cpu(), x_sf_u8.cpu())
    w1_f32 = dequant_mx(w1_fp8.cpu(), w1_sf_u8.cpu().reshape(local_e, 2 * inter, -1))
    w2_f32 = dequant_mx(w2_fp8.cpu(), w2_sf_u8.cpu().reshape(local_e, h, -1))

    # Gather inputs & routing across ranks for exact local reference.
    all_x = [torch.empty_like(x_f32) for _ in range(world)]
    all_idx = [torch.empty_like(topk_idx.cpu()) for _ in range(world)]
    all_w = [torch.empty_like(topk_weights.cpu()) for _ in range(world)]
    all_w1 = [torch.empty_like(w1_f32) for _ in range(world)]
    all_w2 = [torch.empty_like(w2_f32) for _ in range(world)]
    dist.all_gather_object(all_x, x_f32, group=ep_group)
    dist.all_gather_object(all_idx, topk_idx.cpu(), group=ep_group)
    dist.all_gather_object(all_w, topk_weights.cpu(), group=ep_group)
    dist.all_gather_object(all_w1, w1_f32, group=ep_group)
    dist.all_gather_object(all_w2, w2_f32, group=ep_group)

    global_w1 = torch.cat(all_w1, dim=0)
    global_w2 = torch.cat(all_w2, dim=0)
    idx_local = all_idx[rank]
    w_local = all_w[rank].to(torch.float32)
    x_local = all_x[rank]

    expected_counts = torch.zeros(local_e, dtype=torch.int32)
    expert_base = rank * local_e
    for r in range(world):
        mask = (all_idx[r] >= expert_base) & (all_idx[r] < expert_base + local_e)
        hits = all_idx[r][mask] - expert_base
        if hits.numel() > 0:
            expected_counts += torch.bincount(hits.to(torch.int64), minlength=local_e).to(torch.int32)

    out = torch.zeros((bs, h), dtype=torch.float32)
    for k in range(topk):
        e_ids = idx_local[:, k]
        for e in e_ids.unique().tolist():
            rows = (e_ids == e).nonzero(as_tuple=False).squeeze(1)
            g_u = x_local[rows] @ global_w1[e].t()
            gate, up = g_u[:, :inter], g_u[:, inter:]
            act = torch.nn.functional.silu(gate) * up
            y_e = act @ global_w2[e].t()
            out[rows] += y_e * w_local[rows, k : k + 1]
    return out.to(torch.bfloat16), expected_counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bs", type=int, default=4096)
    parser.add_argument("--hidden", type=int, default=4096)
    parser.add_argument("--intermediate", type=int, default=1024)
    parser.add_argument("--experts-per-rank", type=int, default=8)
    parser.add_argument("--topk", type=int, default=6)
    parser.add_argument("--input", choices=("fp8", "bf16"), default="bf16")
    parser.add_argument("--routing", choices=("balanced", "random", "skewed"), default="balanced")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--blocks", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261126)
    parser.add_argument("--check-ref", action="store_true", help="Run slow CPU FP32 reference check (use small BS)")
    args = parser.parse_args()

    import torch
    import torch.distributed as dist
    import torch_npu  # noqa: F401
    from deep_ep_experimental.megamoe import (
        StoreGroup,
        SymmBuffer,
        fp8_fp4_mega_moe,
        transform_weights_for_mega_moe,
    )

    local_rank = int(os.environ["LOCAL_RANK"])
    local_world = int(os.environ["LOCAL_WORLD_SIZE"])
    torch.npu.set_device(local_rank)
    group = StoreGroup.from_env()
    rank, world = group.rank(), group.size()
    num_experts = world * args.experts_per_rank

    buffer = None
    try:
        buffer = SymmBuffer(
            group,
            num_experts=num_experts,
            num_max_tokens_per_rank=args.bs,
            num_topk=args.topk,
            hidden=args.hidden,
            intermediate_hidden=args.intermediate,
            num_shared_experts=0,
            mma_type="fp8xfp8",
            activation="swiglu",
            ranks_per_node=local_world,
        )
        torch.manual_seed(args.seed + rank)
        w1_raw = (
            (torch.randn((args.experts_per_rank, 2 * args.intermediate, args.hidden)) * 0.25)
            .to(torch.float8_e4m3fn)
            .npu(),
            torch.full((args.experts_per_rank, 2 * args.intermediate, args.hidden // 64, 2), 127, dtype=torch.uint8)
            .npu()
            .view(torch.float8_e8m0fnu),
        )
        w2_raw = (
            (torch.randn((args.experts_per_rank, args.hidden, args.intermediate)) * 0.25)
            .to(torch.float8_e4m3fn)
            .npu(),
            torch.full((args.experts_per_rank, args.hidden, args.intermediate // 64, 2), 127, dtype=torch.uint8)
            .npu()
            .view(torch.float8_e8m0fnu),
        )
        w1, w2 = transform_weights_for_mega_moe(w1_raw, w2_raw)

        x_bf16 = (torch.randn((args.bs, args.hidden)) * 0.5).to(torch.bfloat16).npu()
        topk_idx = _build_routing(args.bs, args.topk, num_experts, args.routing, rank, args.seed).npu()
        topk_weights = torch.full((args.bs, args.topk), 1.0 / args.topk, dtype=torch.float32, device="npu")
        buffer.topk_idx[: args.bs].copy_(topk_idx)
        buffer.topk_weights[: args.bs].copy_(topk_weights)

        x_arg = None
        if args.input == "fp8":
            buffer.x[: args.bs].copy_(x_bf16.to(torch.float8_e4m3fn))
            buffer.x_sf[: args.bs].view(torch.uint8).fill_(127)
        else:
            x_arg = x_bf16

        buffer.validate_inputs(args.bs, x=x_arg)
        buffer.prepare(args.bs)

        y = torch.empty((args.bs, args.hidden), dtype=torch.bfloat16, device="npu")
        stats = torch.zeros(args.experts_per_rank, dtype=torch.int32, device="npu")
        fp8_fp4_mega_moe(y, w1, w2, buffer, cumulative_local_expert_recv_stats=stats, x=x_arg)
        torch.npu.synchronize()
        if not bool(torch.isfinite(y).all().item()):
            raise RuntimeError(f"rank={rank}: non-finite output detected")

        if args.check_ref:
            dist.init_process_group(backend="gloo")
            ref_x = buffer.x[: args.bs] if args.input == "fp8" else x_bf16.to(torch.float8_e4m3fn)
            ref_sf = (
                buffer.x_sf[: args.bs].view(torch.uint8)
                if args.input == "fp8"
                else torch.full((args.bs, args.hidden // 32), 127, dtype=torch.uint8, device="npu")
            )
            ref_y, ref_counts = _cpu_reference(
                ref_x,
                ref_sf,
                topk_idx,
                topk_weights,
                w1_raw[0],
                w1_raw[1].view(torch.uint8),
                w2_raw[0],
                w2_raw[1].view(torch.uint8),
                dist.group.WORLD,
            )
            counts_ok = torch.equal(stats.cpu(), ref_counts)
            diff = (y.cpu().float() - ref_y.float()).abs()
            rel = diff.norm() / (ref_y.float().norm() + 1e-6)
            if rank == 0:
                print(
                    f"[ACC] counts_exact={counts_ok} max_abs={diff.max().item():.4e} rel_l2={rel.item():.4e}",
                    flush=True,
                )
            if not counts_ok:
                raise RuntimeError(f"rank={rank}: expert counts mismatch: got {stats.cpu()} vs {ref_counts}")
            dist.destroy_process_group()

        for _ in range(args.warmup):
            fp8_fp4_mega_moe(y, w1, w2, buffer, x=x_arg)
        torch.npu.synchronize()

        block_us = []
        for _ in range(args.blocks):
            group.barrier("bench block start")
            start_ev = torch.npu.Event(enable_timing=True)
            end_ev = torch.npu.Event(enable_timing=True)
            start_ev.record()
            for _ in range(args.iters):
                fp8_fp4_mega_moe(y, w1, w2, buffer, x=x_arg)
            end_ev.record()
            torch.npu.synchronize()
            avg_us = start_ev.elapsed_time(end_ev) * 1000.0 / args.iters
            block_us.append(avg_us)

        med_us = statistics.median(block_us)
        print(
            f"[PERF] rank={rank} bs={args.bs} H={args.hidden} I={args.intermediate} "
            f"EP={world} E_local={args.experts_per_rank} K={args.topk} input={args.input} "
            f"routing={args.routing} blocks_us={[round(v, 2) for v in block_us]} median_us={med_us:.2f}",
            flush=True,
        )
        group.barrier("before teardown")
        buffer.destroy()
        group.close()
    except BaseException as err:
        group.abort(f"bench_w8a8: {type(err).__name__}: {err}")
        raise


if __name__ == "__main__":
    main()
