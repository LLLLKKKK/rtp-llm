# -*- coding: utf-8 -*-
"""CPU-JAX tests for GLM-5.3 vectorized decode host-meta packer, single-buffer H2D layout, and bucket ladder."""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import make_synth_glm53_ckpt, runner_cfg
from rtp_llm.tpu.worker.models.glm53.config import (
    BindingError,
    Glm53Geometry,
    PAGE_SIZE,
    build_step_meta,
    pack_step_meta,
    resolve_glm53_spmd_plan,
)
from rtp_llm.tpu.worker.models.glm53.decode_contracts import HostStepView, resolve_decode_tuning
from rtp_llm.tpu.worker.models.glm53.decode_meta import (
    NumpyDecodeMetaPacker,
    apply_decode_bucket_ladder,
    pack_dp_verify_batch,
    packed_decode_layout,
    resolve_dp_step_stateless,
)
from rtp_llm.tpu.worker.models.glm53.exec_spmd_meta import _pack_tok_meta, _slotted_step_for_pack
from rtp_llm.tpu.worker.runtime.async_chain import PreEnqueueError

_REPO_ROOT = Path(__file__).resolve().parents[4]


def _make_dp_plan(tmp_path: Path, dp: int, buckets: list[int]) -> object:
    ckpt = make_synth_glm53_ckpt(tmp_path / f"ckpt_dp{dp}", form="mixed")
    cfg = runner_cfg(
        ckpt,
        prefill_parallel_mode="single",
        decode_parallel_mode="single" if dp == 1 else "dp_ep",
        dp_size=dp,
        ep_size=dp,
        kv_pool_layout="replicated" if dp == 1 else "page_sharded",
        decode_buckets=buckets,
        prefill_token_buckets=[16, 32, 64, 128],
        kv_groups={"mla_kv": max(16, dp * 4), "indexer_kv": max(16, dp * 4)},
    )
    return resolve_glm53_spmd_plan(cfg, Glm53Geometry(), visible_devices=dp)


def test_packer_bitexact_vs_legacy_and_layout_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    for dp in (1, 2, 4, 8):
        total_pages = max(16, dp * 4)
        ppr = total_pages // dp
        buckets = [dp, 2 * dp, 4 * dp]
        plan = _make_dp_plan(tmp_path, dp, buckets)
        num_blocks = {"mla_kv": total_pages, "indexer_kv": total_pages}
        packer = NumpyDecodeMetaPacker(num_blocks, decode_buckets=buckets)

        for q_len in (1, 4):
            # Pick n_seq fitting inside buckets and test imbalanced rank assignment
            n_seq = max(1, min(2 * dp, buckets[-1]))
            per_r_cap = buckets[-1] // dp
            ranks = [int((i * 3) % dp) for i in range(n_seq)]
            # Keep per-rank count <= per_r_cap
            counts = [0] * dp
            adj_ranks = []
            for r in ranks:
                while counts[r] >= per_r_cap:
                    r = (r + 1) % dp
                counts[r] += 1
                adj_ranks.append(r)

            bts = [[int(r * ppr + (k % ppr))] for k, r in enumerate(adj_ranks)]
            q_lens = [q_len] * n_seq
            cu_q = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
            total = int(cu_q[-1])
            kv_ends = np.full((n_seq,), q_len, dtype=np.int32)
            tok_ids = rng.integers(1, 200, size=total, dtype=np.int32)
            positions = np.arange(total, dtype=np.int32)
            bt_mat = np.full((n_seq, 2), -1, dtype=np.int32)
            for i, rlist in enumerate(bts):
                bt_mat[i, : len(rlist)] = rlist

            lt_in = [int(cu_q[i + 1] - 1) for i in range(n_seq)]
            view = HostStepView(
                ring_idx=0, total_tokens=total, num_seqs=n_seq, page_size=PAGE_SIZE,
                token_ids=tok_ids, positions=positions, cu_q=cu_q, kv_ends=kv_ends, block_table=bt_mat, p_act=2,
            )
            packed = packer.pack(view, plan, slot_indices=None, last_token_indices=lt_in, verify=(q_len > 1))

            # Compare against exact legacy path
            step_leg = build_step_meta(
                {"cu_seqlens": cu_q.tolist(), "kv_lens": kv_ends.tolist(), "block_tables": bts},
                num_blocks=num_blocks, page_size=PAGE_SIZE,
            )
            t_b_l, s_b_l, p_b_l = plan.bucket_decode_shape(n_seq, step_leg.pages_per_seq)
            eff_step, ord_slots, seq_order, s_b_l, _ = resolve_dp_step_stateless(
                plan, "decode", step_leg, s_b_l, total_pages, decode_buckets=buckets,
            )
            if total <= s_b_l:
                t_b_l = max(t_b_l, s_b_l)
            dst_idx_l = None
            tok_meta_l = None
            if dp <= 1:
                if total > t_b_l:
                    t_b_l = plan.decode_verify_token_bucket(total, allow_raise=True)
            else:
                t_v, tok_meta_l, dst_idx_l = pack_dp_verify_batch(
                    eff_step, tok_ids.tolist(), positions.tolist(), s_b_l, n_seq, dp, plan,
                    slot_indices=ord_slots, seq_order=seq_order, orig_cu_q=step_leg.cu_q_lens, allow_raise=True,
                )
                if t_v is not None:
                    t_b_l = t_v
            meta_l = pack_step_meta(t_b_l, s_b_l, p_b_l, _slotted_step_for_pack(eff_step, ord_slots, s_b_l), tok_ids.tolist(), positions.tolist())
            if tok_meta_l is None:
                tok_meta_l = _pack_tok_meta(tok_ids.tolist(), positions.tolist(), eff_step, t_b_l, uses_cp=False, cp_size=dp, cp_zigzag=False)

            assert (packed.t_b, packed.s_b, packed.p_b) == (t_b_l, s_b_l, p_b_l)
            assert packed.ord_slots == tuple(ord_slots)
            assert packed.seq_order == tuple(seq_order)
            assert packed.dst_idx == (None if dst_idx_l is None else tuple(dst_idx_l))

            m0, m1 = packed.layout["meta"]
            t0, t1 = packed.layout["tok_meta"]
            l0, l1 = packed.layout["last_tok"]
            assert m0 == 0 and m1 == t0 and t1 == l0 and l1 == len(packed.buf)
            assert packed_decode_layout(t_b_l, s_b_l, p_b_l)["_total"][1] == len(packed.buf)
            np.testing.assert_array_equal(packed.buf[m0:m1], meta_l)
            np.testing.assert_array_equal(packed.buf[t0:t1].reshape(t_b_l, 4), tok_meta_l)


def test_packer_raises_same_errors(tmp_path: Path) -> None:
    plan = _make_dp_plan(tmp_path, 4, [4])
    packer = NumpyDecodeMetaPacker({"mla_kv": 16, "indexer_kv": 16}, decode_buckets=[4])

    # Mixed DP ranks within one sequence -> PreEnqueueError
    hv_span = HostStepView(
        ring_idx=0, total_tokens=1, num_seqs=1, page_size=PAGE_SIZE,
        token_ids=np.array([5], np.int32), positions=np.array([1024], np.int32),
        cu_q=np.array([0, 1], np.int32), kv_ends=np.array([1025], np.int32),
        block_table=np.array([[0, 4]], np.int32), p_act=2,
    )
    with pytest.raises(PreEnqueueError, match="multiple DP ranks"):
        packer.pack(hv_span, plan, slot_indices=None, last_token_indices=None, verify=False)

    # Overflow rank bucket (2 seqs on rank 0 while s_loc = 1) -> PreEnqueueError
    hv_over = HostStepView(
        ring_idx=0, total_tokens=2, num_seqs=2, page_size=PAGE_SIZE,
        token_ids=np.array([5, 6], np.int32), positions=np.array([0, 0], np.int32),
        cu_q=np.array([0, 1, 2], np.int32), kv_ends=np.array([1, 1], np.int32),
        block_table=np.array([[0], [1]], np.int32), p_act=1,
    )
    with pytest.raises(PreEnqueueError, match="exceeds bucket="):
        packer.pack(hv_over, plan, slot_indices=None, last_token_indices=None, verify=False)

    # Out-of-range block id -> BindingError
    hv_oob = HostStepView(
        ring_idx=0, total_tokens=1, num_seqs=1, page_size=PAGE_SIZE,
        token_ids=np.array([5], np.int32), positions=np.array([0], np.int32),
        cu_q=np.array([0, 1], np.int32), kv_ends=np.array([1], np.int32),
        block_table=np.array([[99]], np.int32), p_act=1,
    )
    with pytest.raises(BindingError):
        packer.pack(hv_oob, plan, slot_indices=None, last_token_indices=None, verify=False)


def test_bucket_ladder_dp_aligned_and_no_extra_executable_keys(tmp_path: Path) -> None:
    ckpt = make_synth_glm53_ckpt(tmp_path / "ckpt_dk", form="mixed")
    plan = _make_dp_plan(tmp_path, 4, [4, 8, 16])
    tuning_ok = resolve_decode_tuning({"glm53_decode_bucket_ladder": [4, 8, 12, 16], "dp_size": 4})
    assert apply_decode_bucket_ladder(plan, tuning_ok) == (4, 8, 12, 16)
    with pytest.raises(ValueError, match="divisible by dp_size=4"):
        resolve_decode_tuning({"glm53_decode_bucket_ladder": [4, 10, 16], "dp_size": 4})

    # Verify fast_meta preserves exact warmup executable key set
    script = f"""
from pathlib import Path
from rtp_llm.tpu.tests.worker.glm53_spmd_ckpt_helper import runner_cfg
from rtp_llm.tpu.worker.models.glm53.runner import Glm53Runner

base = runner_cfg(
    Path({str(ckpt)!r}),
    prefill_parallel_mode="single", cp_size=1, tp_size=1,
    decode_parallel_mode="dp_ep", kv_pool_layout="page_sharded", dp_size=4, ep_size=4,
    decode_buckets=[4, 8], prefill_token_buckets=[16],
)
r0 = Glm53Runner(base)
r0.init()
r0._jax_trunk.warmup(phases=("decode",))
k0 = sorted(tuple(x) for x in r0._jax_trunk.state()["compiled_keys"])

r1 = Glm53Runner(dict(base, glm53_decode_fast_meta=True, glm53_decode_packed_h2d=True))
r1.init()
r1._jax_trunk.warmup(phases=("decode",))
k1 = sorted(tuple(x) for x in r1._jax_trunk.state()["compiled_keys"])
assert k0 == k1, f"{{k0}} != {{k1}}"
"""
    env = dict(os.environ, PYTHONPATH=str(_REPO_ROOT), XLA_FLAGS="--xla_force_host_platform_device_count=4")
    proc = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"
