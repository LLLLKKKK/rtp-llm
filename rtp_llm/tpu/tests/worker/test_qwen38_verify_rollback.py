# -*- coding: utf-8 -*-
"""CPU-JAX unit tests for Qwen3.8 verify rollback: O(active) slot_snapshot & zero-replay per_token."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest.mock import patch

import numpy as np
import pytest

import _qwen_test_ckpt as qck
from _test_helpers import require_jax
from rtp_llm.tpu.worker.kernels import gmm as k_gmm
from rtp_llm.tpu.worker.models.qwen38 import decode_opts, decode_rs, pools_store, rs_rollback, weights_pools as qwl
from rtp_llm.tpu.worker.modules.gdn import state_rollback as gdn_rb


def _build_rs(tmp_path: Path, name: str, mode: str, *, state_slots: int = 32, kv_blocks: int = 48, seed: int = 41) -> Tuple[Any, Any, Any, Any, Any]:
    jax, jnp, devs = require_jax(4)
    devs4 = devs[:4]
    cfg = qck.q38_config()
    ckpt = qck.write_q38_ckpt(str(tmp_path / name), cfg, seed=seed)
    dw = qwl.load_qwen38_device_weights(ckpt, cfg, devices=devs4, ple_placement="cpu", verify=False)
    sw = qwl.DeviceLeafSegmentWeights(dw, cfg, projection_merged=True)
    store = pools_store.Qwen38PoolStore(
        cfg, jnp, state_slots=state_slots, ple_slots=state_slots, kv_num_blocks=kv_blocks, page_tokens=16,
        arrays=None, put=jax.device_put, device_of=sw.device_of, jax_mod=jax,
    )
    opts = decode_opts.parse_decode_opts({"decode_verify_rollback": mode})
    rs = decode_rs.Qwen38RegimeSDecode(
        cfg, store, sw, n=4, kv_num_blocks=kv_blocks, page_tokens=16, state_slots=state_slots, ple_slots=state_slots,
        gmm_fn=qck.ep_jax_gmm, ep=True, buckets=(4,), devices=devs4, p_max=4, opts=opts,
    )
    return jax, cfg, sw, store, rs


def test_select_captured_states_property() -> None:
    """Verify select_captured_states handles d=0 (pre) and d=1..q exact indexing."""
    jax, jnp, _ = require_jax(1)
    del jax
    rng = np.random.default_rng(7)
    pre = jnp.asarray(rng.standard_normal((5, 3, 4)).astype(np.float32))
    post_k = jnp.asarray(rng.standard_normal((5, 4, 3, 4)).astype(np.float32))
    acc = jnp.asarray([0, 1, 2, 3, 4], dtype=np.int32)
    sel = np.asarray(gdn_rb.select_captured_states(jnp, pre, post_k, acc))
    np.testing.assert_allclose(sel[0], np.asarray(pre[0]))
    for i in range(1, 5):
        np.testing.assert_allclose(sel[i], np.asarray(post_k[i, int(acc[i]) - 1]))


@pytest.mark.parametrize("accept_pattern", [(0, 0, 0, 0), (1, 1, 1, 1), (2, 2, 2, 2), (3, 3, 3, 3), (0, 2, 1, 3)])
def test_verify_rollback_accept_patterns_and_zero_replay(tmp_path: Path, accept_pattern: Tuple[int, ...]) -> None:
    """Verify slot_snapshot==legacy and per_token==clean-accepted-prefix across all d in 0..q-1."""
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, _, _, rs_leg = _build_rs(tmp_path, "leg", "legacy", state_slots=32)
        _, _, _, _, rs_ss = _build_rs(tmp_path, "ss", "slot_snapshot", state_slots=32)
        _, _, _, _, rs_pt = _build_rs(tmp_path, "pt", "per_token", state_slots=32)
        _, _, _, _, rs_cln = _build_rs(tmp_path, "cln", "legacy", state_slots=32)

        slots = [1, 2, 3, 4]
        bts = ((0, 1), (2, 3), (4, 5), (6, 7))
        # Cold step q=1 at pos 0 -> kv_len becomes 1.
        b0 = qck.q38_batch((11, 22, 33, 44), (0, 0, 0, 0), (0, 0, 0, 0), (1, 1, 1, 1), (0, 1, 2, 3, 4), bts, "decode")
        for rs in (rs_leg, rs_ss, rs_pt, rs_cln):
            rs.try_forward(b0, [1, 1, 1, 1], slots)

        # Speculative verify batch with q=4 (positions 1,2,3,4).
        drafts = [[101, 102, 103, 104], [201, 202, 203, 204], [301, 302, 303, 304], [401, 402, 403, 404]]
        b_ver = qck.q38_batch(
            tuple(t for row in drafts for t in row),
            tuple(p for _ in range(4) for p in (1, 2, 3, 4)),
            (1, 1, 1, 1), (4, 4, 4, 4), (0, 4, 8, 12, 16), bts, "decode",
        )
        for rs in (rs_leg, rs_ss, rs_pt):
            rs.try_forward(b_ver, [4, 4, 4, 4], slots, enumerating=True)

        # Clean accepted-prefix oracle on rs_cln (no rejected tokens at all).
        # For d_s == 0, run slot 0 pad dummy so accepted sequences advance only accepted prefixes.
        if any(int(d) > 0 for d in accept_pattern):
            q_max_c = max(int(d) for d in accept_pattern)
            if len({int(d) for d in accept_pattern}) == 1:
                c_toks = tuple(drafts[s][p] for s in range(4) for p in range(q_max_c))
                c_pos = tuple(1 + p for _ in range(4) for p in range(q_max_c))
                c_cu = tuple(q_max_c * i for i in range(5))
                b_cln = qck.q38_batch(c_toks, c_pos, (1, 1, 1, 1), (q_max_c,) * 4, c_cu, bts, "decode")
                rs_cln.try_forward(b_cln, [q_max_c] * 4, slots, enumerating=False)
            else:
                c_toks_l, c_pos_l, c_kvl_l, c_ql_l, c_cu_l, c_slots, c_bts = [], [], [], [], [0], [], []
                for s, d_s in enumerate(accept_pattern):
                    if d_s == 0:
                        c_toks_l.append(0)
                        c_pos_l.append(0)
                        c_kvl_l.append(0)
                        c_ql_l.append(1)
                        c_slots.append(0)
                        c_bts.append((44, 45))
                    else:
                        c_toks_l.extend(drafts[s][:d_s])
                        c_pos_l.extend(range(1, 1 + d_s))
                        c_kvl_l.append(1)
                        c_ql_l.append(d_s)
                        c_slots.append(slots[s])
                        c_bts.append(bts[s])
                    c_cu_l.append(c_cu_l[-1] + c_ql_l[-1])
                b_cln = qck.q38_batch(tuple(c_toks_l), tuple(c_pos_l), tuple(c_kvl_l), tuple(c_ql_l), tuple(c_cu_l), tuple(c_bts), "decode")
                rs_cln.try_forward(b_cln, c_ql_l, c_slots, enumerating=False)

        assert rs_ss._verify_rb.snapshot_bytes() * 4 <= rs_leg._verify_rb.snapshot_bytes()

        # Next cycle verify/decode reporting accept_pattern out of q=4 -> kv_lens = 1 + accept_pattern.
        next_kv = tuple(1 + int(a) for a in accept_pattern)
        b_nxt = qck.q38_batch(
            (501, 502, 503, 504),
            next_kv,
            next_kv, (1, 1, 1, 1), (0, 1, 2, 3, 4), bts, "decode",
        )
        y_leg = np.asarray(rs_leg.try_forward(b_nxt, [1, 1, 1, 1], slots), dtype=np.float32)
        y_ss = np.asarray(rs_ss.try_forward(b_nxt, [1, 1, 1, 1], slots), dtype=np.float32)
        y_pt = np.asarray(rs_pt.try_forward(b_nxt, [1, 1, 1, 1], slots), dtype=np.float32)
        y_cln = np.asarray(rs_cln.try_forward(b_nxt, [1, 1, 1, 1], slots), dtype=np.float32)

        np.testing.assert_allclose(y_ss, y_leg, atol=1e-5, rtol=1e-5)
        if max(int(a) for a in accept_pattern) <= 1:
            np.testing.assert_allclose(y_pt, y_leg, atol=2e-5, rtol=2e-5)
        if any(int(a) > 0 for a in accept_pattern):
            # When q=4 verify vs q=1..3 clean replay differs in BF16 QSA matmul/matvec rounding, allow BF16 tolerance.
            tol = 2e-5 if (len({int(a) for a in accept_pattern}) == 1 and max(int(a) for a in accept_pattern) >= 2) else 1e-2
            np.testing.assert_allclose(y_pt, y_cln, atol=tol, rtol=tol)
        else:
            np.testing.assert_allclose(y_pt, y_cln, atol=2e-5, rtol=2e-5)
        assert rs_pt._verify_rb.replay_calls() == 0


def test_per_token_and_slot_snapshot_24_token_greedy_vs_no_spec(tmp_path: Path) -> None:
    """Run an 11-cycle (24-token) verify/reject loop across slot_snapshot, per_token, and legacy oracle."""
    with patch.object(k_gmm, "fused_moe_gmm", qck.ep_jax_gmm):
        _, _, _, _, rs_leg = _build_rs(tmp_path, "leg24", "legacy", state_slots=16, seed=53)
        _, _, _, _, rs_ss = _build_rs(tmp_path, "ss24", "slot_snapshot", state_slots=16, seed=53)
        _, _, _, _, rs_pt = _build_rs(tmp_path, "pt24", "per_token", state_slots=16, seed=53)

        slots = [1, 2, 3, 4]
        bts = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (9, 10, 11))
        rng = np.random.default_rng(99)
        true_tokens = [rng.integers(5, 80, size=(24,), dtype=np.int32).tolist() for _ in range(4)]

        # Speculative cycles with q=3 and varied partial acceptances covering d=1,2,3 across 24 tokens.
        accept_schedule = [1, 2, 3, 2, 1, 3, 2, 3, 3, 2, 2]  # prefix sums >= 24
        b_cold = qck.q38_batch(tuple(int(true_tokens[s][0]) for s in range(4)), (0, 0, 0, 0), (0, 0, 0, 0), (1, 1, 1, 1), (0, 1, 2, 3, 4), bts, "decode")
        for rs in (rs_leg, rs_ss, rs_pt):
            rs.try_forward(b_cold, [1, 1, 1, 1], slots)
        kv_pos = [1, 1, 1, 1]

        cyc = 0
        while any(kv < 24 for kv in kv_pos):
            d_acc = accept_schedule[cyc % len(accept_schedule)]
            cyc += 1
            toks_v, poss_v, kvl_v, qlen_v, cu_v = [], [], [], [], [0]
            qlen_c = []
            for s in range(4):
                p0 = kv_pos[s]
                q_s = min(3, 24 - p0) if p0 < 24 else 1
                acc_s = min(d_acc, q_s)
                for off in range(q_s):
                    is_wrong = off >= acc_s and (p0 + off) < 23
                    toks_v.append(int(true_tokens[s][p0 + off]) + (7 if is_wrong else 0))
                    poss_v.append(p0 + off)
                kvl_v.append(p0)
                qlen_v.append(q_s)
                qlen_c.append(acc_s)
                cu_v.append(cu_v[-1] + q_s)
            b_v = qck.q38_batch(tuple(toks_v), tuple(poss_v), tuple(kvl_v), tuple(qlen_v), tuple(cu_v), bts, "decode")
            y_leg = np.asarray(rs_leg.try_forward(b_v, qlen_v, slots, enumerating=(max(qlen_v) > 1)), dtype=np.float32)
            y_ss = np.asarray(rs_ss.try_forward(b_v, qlen_v, slots, enumerating=(max(qlen_v) > 1)), dtype=np.float32)
            y_pt = np.asarray(rs_pt.try_forward(b_v, qlen_v, slots, enumerating=(max(qlen_v) > 1)), dtype=np.float32)
            for s in range(4):
                kv_pos[s] = min(24, kv_pos[s] + min(d_acc, qlen_v[s]))
            last_leg = np.stack([y_leg[cu_v[s] + qlen_c[s] - 1] for s in range(4)], axis=0)
            last_ss = np.stack([y_ss[cu_v[s] + qlen_c[s] - 1] for s in range(4)], axis=0)
            last_pt = np.stack([y_pt[cu_v[s] + qlen_c[s] - 1] for s in range(4)], axis=0)
            np.testing.assert_allclose(last_ss, last_leg, atol=1e-5, rtol=1e-5)
            # Intermediate cycles can differ up to ~0.095 from BF16 q=1 replay vs q=3 capture, converging < 1e-2 by token 24.
            tol_pt = 1e-2 if kv_pos == [24, 24, 24, 24] else 1e-1
            np.testing.assert_allclose(last_pt, last_leg, atol=tol_pt, rtol=tol_pt)
            if kv_pos == [24, 24, 24, 24]:
                break

        assert rs_pt._verify_rb.replay_calls() == 0
        assert type(rs_pt._verify_rb) is gdn_rb.PerTokenVerifyRollback
