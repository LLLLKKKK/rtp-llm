# -*- coding: utf-8 -*-
"""DP host coordinator: one TPU worker per host shared by D CUDA-style DP engine processes.

Every DP process (local_dp_rank 0..D-1) is a normal single-DP engine.  Rank 0 owns the one host
``WorkerClient`` and runs :class:`DpHostCoordinatorServer`; every rank (rank 0 through an in-process
loopback) talks to it through :class:`DpCoordinatorClient`.  Per engine step all ranks meet at a barrier
keyed by ``(epoch, attempt)``; the last arriver merges the per-rank Graph-1 wires (see
``dp_coordinator_merge``) and issues ONE host-worker submit.  Results are fetched from the worker once
and every rank receives only its own row slice.

Wire (length-prefixed pickle frames over a host-local UDS, ``rtp_llm.tpu.protocol`` framing)::

    request  = {"op": str, "local_dp_rank": int, "epoch": int, "gen": int, ...op fields}
    response = {"ok": True, "result": Any, "gen": int} | {"ok": False, "error": str, "gen": int}

``epoch = (gen << 32) | seq``: ``gen`` bumps on every poisoned epoch (error / timeout / reset) and every
client re-aligns to the new generation from any response, which re-synchronises all ranks.
"""
from __future__ import annotations

from collections.abc import Mapping
import logging
import os
import pickle
import socket
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

from ... import protocol as P
from ...protocol import WorkerError, WorkerRequestError
from .dp_coordinator_merge import DpMergeError, RankRows, merge_graph1, merge_spec_fields, slice_result, translate_kv_params

LOGGER = logging.getLogger("rtp_llm.tpu.engine.proxy.dp_coordinator")

__all__ = [
    "DpCoordinatorClient",
    "DpError",
    "DpHostCoordinatorServer",
    "coordinator_address",
    "epoch_of",
]

DEFAULT_BARRIER_TIMEOUT_S = 60.0
DEFAULT_INIT_TIMEOUT_S = 1800.0
_TCP_FALLBACK_PORT_OFFSET = 1000
_MAX_ENTRIES = 256
_OPS_G1 = ("dp_submit_graph1", "dp_sync_fallback")


class DpError(RuntimeError):
    """Coordinator-side failure delivered to every rank of the aborted epoch as ``WorkerRequestError``."""


def coordinator_address(worker_port: int) -> Tuple[str, Any]:
    """Derive the coordinator endpoint from the resolved worker port (host-local UDS, loopback TCP fallback)."""
    path = f"/tmp/rtp_tpu_dp_coord_{int(worker_port)}.sock"
    if "AF_UNIX" in dir(socket) and len(path) < 100:
        return ("unix", path)
    return ("tcp", ("127.0.0.1", (int(worker_port) + _TCP_FALLBACK_PORT_OFFSET) % 65536))


def epoch_of(gen: int, seq: int) -> int:
    return (int(gen) << 32) | int(seq)


def _ack_get(ack: Any, *keys: str) -> Any:
    """First non-None of ``keys`` from a host ack (mapping or attribute object)."""
    is_map = type(ack) is dict or Mapping in type(ack).__mro__
    for k in keys:
        if is_map:
            if k in ack and ack[k] is not None:
                return ack[k]
        elif k in dir(ack) and ack.__getattribute__(k) is not None:
            return ack.__getattribute__(k)
    return None


class _Barrier:
    __slots__ = ("key", "need", "reqs", "results", "error", "taken")

    def __init__(self, key: Any, need: int) -> None:
        self.key, self.need, self.reqs, self.results, self.error, self.taken = key, need, {}, None, None, set()


class _Group:
    """One merged host submission (phase group) of an epoch."""

    __slots__ = ("kind", "ranks", "rows", "n_rows", "n_toks", "ack", "host_handle", "result", "fetching")

    def __init__(self, kind: str, rows: Dict[int, RankRows], n_rows: int, n_toks: int) -> None:
        self.kind, self.rows, self.n_rows, self.n_toks = kind, rows, n_rows, n_toks
        self.ranks = sorted(rows)
        self.ack: Any = None
        self.host_handle: Optional[int] = None
        self.result: Optional[Dict[str, Any]] = None
        self.fetching = False


class _Entry:
    __slots__ = ("eid", "rank_group", "spec", "noops", "pend_g1", "pend_g2")

    def __init__(self, eid: int) -> None:
        self.eid, self.rank_group, self.spec, self.noops = eid, {}, None, set()
        self.pend_g1: set = set()
        self.pend_g2: set = set()


class _G2:
    __slots__ = ("gid", "entry", "host_handle", "rows", "n_rows", "result", "fetching", "pend")

    def __init__(self, gid: int, entry: _Entry, host_handle: int, rows: Dict[int, Tuple[int, int]], pend: set) -> None:
        self.gid, self.entry, self.host_handle, self.rows, self.pend = gid, entry, host_handle, rows, set(pend)
        self.n_rows = max((e for _, e in rows.values()), default=0)
        self.result: Optional[Dict[str, Any]] = None
        self.fetching = False


class DpHostCoordinatorServer:
    """Host-side barrier / merge engine; runs only in local_dp_rank 0 and owns the host worker clients."""

    def __init__(
        self, worker_client_factory: Callable[[], Any], dp_size: int, blocks_per_dp: Optional[int] = None,
        max_seqs_per_rank: int = 0, *, page_size: Optional[int] = None, capabilities: Optional[Dict[str, Any]] = None,
        blocks_per_dp_by_tag: Optional[Dict[str, int]] = None, barrier_timeout_s: float = DEFAULT_BARRIER_TIMEOUT_S,
        init_timeout_s: float = DEFAULT_INIT_TIMEOUT_S, clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if int(dp_size) < 2:
            raise ValueError(f"DpHostCoordinatorServer requires dp_size >= 2, got {dp_size}")
        self.dp_size, self.max_seqs_per_rank = int(dp_size), int(max_seqs_per_rank)
        self._factory, self._clock = worker_client_factory, clock
        self._barrier_timeout_s, self._init_timeout_s = float(barrier_timeout_s), float(init_timeout_s)
        self._cv = threading.Condition()
        self._gen = 0
        self._unacked: set = set()  # ranks that have not yet answered the latest poison with their own reset_async
        self._poison_ts = float("-inf")
        self._barriers: Dict[Any, _Barrier] = {}
        self._entries: Dict[int, _Entry] = {}
        self._g2s: Dict[int, _G2] = {}
        self._next_id = 1
        self._ready = threading.Event()
        self._info: Dict[str, Any] = {}
        self._bpd, self._bpd_by_tag = 0, {}
        self._clients: Dict[str, Any] = {}
        self._clients_lock = threading.Lock()
        self._locks = {"sub": threading.Lock(), "fetch": threading.Lock(), "aux": threading.Lock()}
        self._reset_lock = threading.Lock()
        self._listener: Optional[socket.socket] = None
        self._threads: List[threading.Thread] = []
        self._closed = False
        self._address: Optional[Tuple[str, Any]] = None
        self._ops: Dict[str, Callable[[int, Dict[str, Any]], Any]] = {
            "dp_init_info": self._op_init_info, "dp_submit_graph1": self._op_g1, "dp_sync_fallback": self._op_g1,
            "dp_submit_graph2": self._op_g2, "dp_fetch_normal": self._op_fetch_normal,
            "dp_fetch_graph2": self._op_fetch_g2, "dp_reset_async": self._op_reset, "dp_kv_free": self._op_kv_free,
            "dp_release_request": self._op_release, "dp_worker_op": self._op_worker,
        }
        if blocks_per_dp:
            self.set_ready(int(blocks_per_dp), page_size, capabilities, blocks_per_dp_by_tag)

    # ------------------------------------------------------------------ lifecycle
    def set_ready(self, blocks_per_dp: int, page_size: Optional[int] = None, capabilities: Optional[Dict[str, Any]] = None, blocks_per_dp_by_tag: Optional[Dict[str, int]] = None) -> None:
        """Publish the host worker geometry (called once the worker is initialised)."""
        if int(blocks_per_dp) <= 0:
            raise ValueError(f"blocks_per_dp must be positive, got {blocks_per_dp}")
        caps = dict(capabilities or {})
        caps["needs_dp_step_sync"] = True
        self._bpd, self._bpd_by_tag = int(blocks_per_dp), {str(k): int(v) for k, v in (blocks_per_dp_by_tag or {}).items()}
        self._info = {
            "blocks_per_dp": self._bpd, "page_size": page_size, "capabilities": caps, "dp_size": self.dp_size,
            "max_seqs_per_rank": self.max_seqs_per_rank, "blocks_per_dp_by_tag": dict(self._bpd_by_tag),
        }
        self._ready.set()

    def local_client(self) -> "DpCoordinatorClient":
        """Rank-0 in-process loopback client (no socket hop)."""
        return DpCoordinatorClient(0, server=self)

    def start(self, address: Tuple[str, Any]) -> None:
        kind, addr = address
        if kind == "unix":
            if os.path.exists(addr):
                os.unlink(addr)
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.bind(addr)
            os.chmod(addr, 0o600)
        else:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind(addr)
        sock.listen(max(8, 4 * self.dp_size))
        self._listener, self._address = sock, address
        t = threading.Thread(target=self._accept_loop, name="dp-coord-accept", daemon=True)
        self._threads.append(t)
        t.start()

    def close(self) -> None:
        self._closed = True
        with self._cv:
            self._poison_locked("coordinator closed")
        if self._listener is not None:
            try:
                self._listener.close()
            except OSError:
                pass
            if self._address is not None and self._address[0] == "unix" and os.path.exists(self._address[1]):
                try:
                    os.unlink(self._address[1])
                except OSError:
                    pass
        with self._clients_lock:
            clients, self._clients = list(self._clients.values()), {}
        for c in clients:
            try:
                c.close()
            except Exception:  # noqa: BLE001
                pass

    def _accept_loop(self) -> None:
        while not self._closed:
            try:
                conn, _ = self._listener.accept()
            except OSError:
                return
            t = threading.Thread(target=self._serve_conn, args=(conn,), name="dp-coord-conn", daemon=True)
            self._threads.append(t)
            t.start()

    def _serve_conn(self, conn: socket.socket) -> None:
        try:
            while True:
                try:
                    req = pickle.loads(P.recv_frame(conn))
                except (P.WorkerError, OSError, pickle.UnpicklingError, EOFError):
                    return
                resp = self.handle(req)
                try:
                    P.send_frame(conn, pickle.dumps(resp, protocol=pickle.HIGHEST_PROTOCOL))
                except OSError:
                    return
        finally:
            try:
                conn.close()
            except OSError:
                pass

    # ------------------------------------------------------------------ dispatch
    def handle(self, req: Dict[str, Any]) -> Dict[str, Any]:
        """Execute one request; never raises (errors become ``{"ok": False, ...}``)."""
        try:
            rank = int(req["local_dp_rank"])
            if not 0 <= rank < self.dp_size:
                raise DpError(f"local_dp_rank {rank} out of range [0, {self.dp_size})")
            op = str(req["op"])
            if op not in self._ops:
                raise DpError(f"unknown coordinator op {op!r}")
            result = self._ops[op](rank, req)
            return {"ok": True, "result": result, "gen": self._gen}
        except (DpError, DpMergeError) as exc:
            return {"ok": False, "error": str(exc), "gen": self._gen}
        except Exception as exc:  # noqa: BLE001
            LOGGER.exception("dp coordinator op %r failed", req["op"] if "op" in req else "?")
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}", "gen": self._gen}

    # ------------------------------------------------------------------ host clients
    def _host(self, name: str) -> Any:
        with self._clients_lock:
            if name not in self._clients:
                self._clients[name] = self._factory()
            return self._clients[name]

    def _offset_fn(self, rank: int) -> Callable[[Optional[str]], int]:
        return lambda tag: rank * (self._bpd_by_tag[tag] if (tag is not None and tag in self._bpd_by_tag) else self._bpd)

    def _new_id(self) -> int:
        with self._cv:
            nid, self._next_id = self._next_id, self._next_id + 1
            return nid

    # ------------------------------------------------------------------ poison / reset
    def _poison_locked(self, reason: str, caller: Optional[int] = None) -> None:
        self._gen += 1
        self._unacked = set(range(self.dp_size)) - ({caller} if caller is not None else set())
        self._poison_ts = self._clock()
        for b in self._barriers.values():
            if b.results is None and b.error is None:
                b.error = reason
        self._barriers.clear()
        self._entries.clear()
        self._g2s.clear()
        self._cv.notify_all()

    def _poison(self, reason: str) -> None:
        LOGGER.warning("DP epoch aborted: %s", reason)
        with self._cv:
            self._poison_locked(reason)
        self._reset_host()

    def _reset_host(self) -> Any:
        with self._reset_lock:
            try:
                with self._locks["aux"]:
                    return self._host("aux").forward_reset()
            except Exception:  # noqa: BLE001
                LOGGER.exception("host forward_reset failed")
                return None

    def _op_reset(self, rank: int, req: Dict[str, Any]) -> Dict[str, Any]:
        """Idempotent per poison: every rank's recovery calls reset_async, only the first effective one resets the worker."""
        reason = str(req["reason"]) if "reason" in req else "reset_async"
        do_reset = False
        with self._cv:
            if rank in self._unacked and (self._clock() - self._poison_ts) < self._barrier_timeout_s:
                self._unacked.discard(rank)  # answer to a poison that already reset the worker
            else:
                self._poison_locked(f"rank {rank} reset_async: {reason}", caller=rank)
                do_reset = True
        ack = self._reset_host() if do_reset else None
        out: Dict[str, Any] = dict(ack) if type(ack) is dict else {}
        out["reset"] = do_reset
        return out

    # ------------------------------------------------------------------ barrier
    def _rendezvous(self, key: Any, rank: int, req: Dict[str, Any], need: int, run: Callable[[Dict[int, Dict[str, Any]]], Dict[int, Any]]) -> Any:
        deadline = self._clock() + self._barrier_timeout_s
        timed_out = False
        with self._cv:
            b = self._barriers.get(key)
            if b is None:
                b = self._barriers[key] = _Barrier(key, need)
            if rank in b.reqs:
                raise DpError(f"rank {rank} arrived twice at barrier {key!r}")
            b.reqs[rank] = req
            leader = len(b.reqs) == b.need
            if not leader:
                while b.results is None and b.error is None:
                    rem = deadline - self._clock()
                    if rem <= 0:
                        timed_out = True
                        break
                    self._cv.wait(rem)
                if not timed_out:
                    return self._collect(b, rank)
        if timed_out:
            self._poison(f"barrier {key!r} timed out after {self._barrier_timeout_s}s; arrived ranks={sorted(b.reqs)} of {b.need}")
            with self._cv:
                return self._collect(b, rank)
        try:
            results = run(dict(b.reqs))
        except BaseException as exc:  # noqa: BLE001
            self._poison(f"barrier {key!r} execution failed: {type(exc).__name__}: {exc}")
            with self._cv:
                return self._collect(b, rank)
        with self._cv:
            if b.error is None:
                b.results = results
            self._cv.notify_all()
            return self._collect(b, rank)

    def _collect(self, b: _Barrier, rank: int) -> Any:
        if b.results is None:
            raise DpError(b.error or "epoch aborted")
        b.taken.add(rank)
        if len(b.taken) >= len(b.reqs) and self._barriers.get(b.key) is b:
            del self._barriers[b.key]
        return b.results[rank]

    def _check_gen(self, req: Dict[str, Any]) -> None:
        ep = int(req["epoch"]) if ("epoch" in req and req["epoch"] is not None) else None
        if ep is not None and (ep >> 32) != self._gen:
            raise DpError(f"stale DP generation {ep >> 32} (current {self._gen}); epoch aborted, re-aligning")

    # ------------------------------------------------------------------ init info
    def _op_init_info(self, rank: int, req: Dict[str, Any]) -> Dict[str, Any]:
        if not self._ready.wait(timeout=self._init_timeout_s):
            raise DpError(f"host worker not initialised after {self._init_timeout_s}s (rank {rank})")
        return dict(self._info)

    # ------------------------------------------------------------------ Graph 1 / sync fallback
    def _op_g1(self, rank: int, req: Dict[str, Any]) -> Any:
        if not self._ready.is_set():
            self._op_init_info(rank, req)
        self._check_gen(req)
        norm = {
            "op": str(req["op"]), "is_noop": bool(req["is_noop"]) if "is_noop" in req else False,
            "needs_drain": bool(req["needs_drain"]) if "needs_drain" in req else False,
            "in_flight": int(req["in_flight"]) if ("in_flight" in req and req["in_flight"] is not None) else 0,
            "step_kind": str(req["step_kind"]) if "step_kind" in req else "",
            "payload": req["payload"] if "payload" in req else None,
        }
        attempt = int(req["attempt"]) if ("attempt" in req and req["attempt"] is not None) else 0
        return self._rendezvous(("g1", int(req["epoch"]), attempt), rank, norm, self.dp_size, self._run_g1)

    def _run_g1(self, reqs: Dict[int, Dict[str, Any]]) -> Dict[int, Any]:
        noop = {r for r, q in reqs.items() if q["is_noop"] and q["op"] == "dp_submit_graph1"}
        real = {r: q for r, q in reqs.items() if r not in noop}
        if not real:
            return {r: {"dp_all_idle": True} for r in reqs}
        if any(q["needs_drain"] for q in reqs.values()) and any(q["in_flight"] > 0 for q in reqs.values()):
            return {r: {"dp_drain_first": True} for r in reqs}
        by_kind: Dict[str, Dict[int, Dict[str, Any]]] = {"normal": {}, "spec": {}, "sync": {}}
        for r, q in real.items():
            if q["payload"] is None:
                raise DpError(f"rank {r} sent a non-noop step without payload")
            if q["op"] == "dp_sync_fallback":
                by_kind["sync"][r] = q
            elif q["step_kind"] == "spec" or bool(q["payload"].get(P.INPUT_IS_TARGET_VERIFY)):
                by_kind["spec"][r] = q
            else:
                by_kind["normal"][r] = q
        eid = self._new_id()
        entry = _Entry(eid)
        groups: List[_Group] = []
        for kind in ("spec", "normal", "sync"):
            if by_kind[kind]:
                g = self._exec_group(kind, by_kind[kind])
                groups.append(g)
                for r in g.ranks:
                    entry.rank_group[r] = g
                if kind == "spec":
                    entry.spec = g
        entry.noops = set(noop)
        out: Dict[int, Any] = {}
        for r, q in reqs.items():
            g = entry.rank_group[r] if r in entry.rank_group else None
            if q["op"] == "dp_sync_fallback":
                rr = g.rows[r]
                res = slice_result(g.result or {}, (rr.seq_start, rr.seq_end), toks=(rr.tok_start, rr.tok_end), n_rows=g.n_rows, n_toks=g.n_toks)
                res["row_slice"] = [rr.seq_start, rr.seq_end]
                out[r] = res
            else:
                out[r] = self._ack_for(entry, eid, r, g)
        entry.pend_g1 = {r for r, g in entry.rank_group.items() if g.kind == "normal"} | (set() if entry.spec is not None else set(noop))
        entry.pend_g2 = ({r for r, g in entry.rank_group.items() if g.kind == "spec"} | set(noop)) if entry.spec is not None else set()
        with self._cv:
            if entry.pend_g1 or entry.pend_g2:
                self._entries[eid] = entry
                while len(self._entries) > _MAX_ENTRIES:
                    del self._entries[next(iter(self._entries))]
        return out

    def _ack_for(self, entry: _Entry, eid: int, rank: int, g: Optional[_Group]) -> Dict[str, Any]:
        lid = eid * self.dp_size + rank
        src = g if g is not None else entry.spec
        ack: Dict[str, Any] = {"handle": lid, "rpc_handle": lid, "device_hidden_handle": None, "device_logits_handle": None, "row_slice": [0, 0], "token_slice": [0, 0]}
        if src is not None and src.ack is not None:
            ack["device_hidden_handle"] = _ack_get(src.ack, P.DEVICE_HIDDEN_HANDLE_KEY)
            ack["device_logits_handle"] = _ack_get(src.ack, P.DEVICE_LOGITS_HANDLE_KEY)
        if g is not None:
            rr = g.rows[rank]
            ack["row_slice"], ack["token_slice"] = [rr.seq_start, rr.seq_end], [rr.tok_start, rr.tok_end]
        elif entry.spec is not None:
            ack["dp_spec_round"] = True
        return ack

    def _exec_group(self, kind: str, members: Dict[int, Dict[str, Any]]) -> _Group:
        parts = [(r, q["payload"]) for r, q in members.items()]
        wire, rows = merge_graph1(parts, dp_size=self.dp_size, blocks_per_dp=self._bpd, max_seqs_per_rank=self.max_seqs_per_rank)
        g = _Group(kind, rows, int(wire["num_seqs"]), int(wire["total_tokens"]))
        if kind == "sync":
            wire["is_spec"] = bool(parts[0][1]["is_spec"]) if "is_spec" in parts[0][1] else False
            if any(("is_spec" in w and bool(w["is_spec"]) != wire["is_spec"]) for _, w in parts):
                raise DpMergeError("sync-fallback ranks disagree on is_spec")
            reasons = [str(w["sync_fallback_reason"]) for _, w in parts if "sync_fallback_reason" in w]
            if reasons:
                wire["sync_fallback_reason"] = reasons[0]
            with self._locks["sub"]:
                g.result = self._host("sub").forward(wire)
            if type(g.result) is not dict:
                raise DpError(f"host sync forward returned {type(g.result).__name__}")
            return g
        with self._locks["sub"]:
            ack = self._host("sub").forward_submit(wire, client_window=int(wire[P.INPUT_CLIENT_WINDOW]))
        hdl = _ack_get(ack, "handle", "rpc_handle")
        if hdl is None:
            raise DpError(f"host forward_submit ack missing handle: {ack!r}")
        g.ack, g.host_handle = ack, int(hdl)
        return g

    # ------------------------------------------------------------------ Graph 2
    def _op_g2(self, rank: int, req: Dict[str, Any]) -> Any:
        payload = req["payload"] if ("payload" in req and req["payload"] is not None) else {}
        raw = req["handle"] if ("handle" in req and req["handle"] is not None) else (payload["rpc_handle"] if "rpc_handle" in payload else None)
        if raw is None:
            raise DpError("dp_submit_graph2 requires the rank-local Graph-1 handle")
        eid, hr = divmod(int(raw), self.dp_size)
        if hr != rank:
            raise DpError(f"Graph-1 handle {raw} does not belong to rank {rank}")
        with self._cv:
            entry = self._entries[eid] if eid in self._entries else None
        if entry is None or entry.spec is None:
            raise DpError(f"unknown or non-spec Graph-1 epoch handle {raw} (generation reset?)")
        norm = {"is_noop": bool(req["is_noop"]) if "is_noop" in req else False, "payload": payload}
        return self._rendezvous(("g2", eid), rank, norm, len(entry.pend_g2) or self.dp_size, lambda reqs: self._run_g2(entry, reqs))

    def _run_g2(self, entry: _Entry, reqs: Dict[int, Dict[str, Any]]) -> Dict[int, Any]:
        spec = entry.spec
        real = {r: q for r, q in reqs.items() if not q["is_noop"]}
        if not real or any(entry.rank_group.get(r) is not spec for r in real):
            raise DpError(f"Graph-2 participants {sorted(real)} are not the spec group {spec.ranks}")
        ws = [(r, q["payload"]) for r, q in real.items()]
        fields, rows = merge_spec_fields(ws, spec.rows, blocks_per_dp=self._bpd, max_seqs_per_rank=self.max_seqs_per_rank, dp_size=self.dp_size)
        hidden = _ack_get(spec.ack, P.DEVICE_HIDDEN_HANDLE_KEY)
        logits = _ack_get(spec.ack, P.DEVICE_LOGITS_HANDLE_KEY)
        wire = dict(fields)
        wire[P.SPEC2G_INPUT_HIDDEN_HANDLE] = int(hidden) if hidden is not None else int(spec.host_handle)
        wire[P.SPEC2G_INPUT_LOGITS_HANDLE] = int(logits) if logits is not None else wire[P.SPEC2G_INPUT_HIDDEN_HANDLE]
        wire["rpc_handle"] = int(spec.host_handle)
        first = ws[0][1]
        wire["step_id"] = int(first["step_id"]) if ("step_id" in first and first["step_id"] is not None) else 0
        with self._locks["sub"]:
            ack = self._host("sub").spec_accept_and_propose_submit(wire)
        hh = _ack_get(ack, "rpc_handle", "handle")
        if hh is None:
            raise DpError(f"host spec_accept_and_propose_submit ack missing handle: {ack!r}")
        gid = self._new_id()
        g2 = _G2(gid, entry, int(hh), rows, set(reqs))
        with self._cv:
            self._g2s[gid] = g2
            while len(self._g2s) > _MAX_ENTRIES:
                del self._g2s[next(iter(self._g2s))]
        return {r: {"handle": gid * self.dp_size + r, "rpc_handle": gid * self.dp_size + r, "row_slice": list(rows[r]) if r in rows else [0, 0]} for r in reqs}

    # ------------------------------------------------------------------ fetch
    def _host_result(self, holder: Any, fetch: Callable[[], Any]) -> Dict[str, Any]:
        with self._cv:
            gen = self._gen
            while True:
                if holder.result is not None:
                    return holder.result
                if self._gen != gen:
                    raise DpError("epoch aborted while waiting for fetch")
                if not holder.fetching:
                    holder.fetching = True
                    break
                self._cv.wait(1.0)
        try:
            with self._locks["fetch"]:
                res = fetch()
        except BaseException as exc:  # noqa: BLE001
            with self._cv:
                holder.fetching = False
                self._cv.notify_all()
            self._poison(f"host fetch failed: {type(exc).__name__}: {exc}")
            raise DpError(f"host fetch failed: {type(exc).__name__}: {exc}") from exc
        with self._cv:
            holder.fetching = False
            if type(res) is dict and not ("ready" in res and res["ready"] is False):
                holder.result = res
            self._cv.notify_all()
        if type(res) is not dict:
            raise DpError(f"host fetch returned {type(res).__name__}")
        return res

    def _fetch_args(self, req: Dict[str, Any]) -> Tuple[bool, int]:
        return (bool(req["block"]) if "block" in req else True), int(req["timeout_ms"] if ("timeout_ms" in req and req["timeout_ms"] is not None) else P.FETCH_TIMEOUT_MS_DEFAULT)

    def _op_fetch_normal(self, rank: int, req: Dict[str, Any]) -> Dict[str, Any]:
        lid = int(req["handle"])
        eid, hr = divmod(lid, self.dp_size)
        if hr != rank:
            raise DpError(f"handle {lid} does not belong to rank {rank}")
        with self._cv:
            entry = self._entries[eid] if eid in self._entries else None
        if entry is None:
            raise DpError(f"unknown fetch handle {lid} (epoch aborted or already consumed)")
        g = entry.rank_group[rank] if rank in entry.rank_group else None
        if g is None or g.kind == "spec":
            self._done_g1(entry, rank)
            return {"ready": True, "handle": lid}
        block, tmo = self._fetch_args(req)
        res = self._host_result(g, lambda: self._host("fetch").forward_fetch(g.host_handle, block=block, timeout_ms=tmo))
        if "ready" in res and res["ready"] is False:
            return {"ready": False, "handle": lid}
        rr = g.rows[rank]
        out = slice_result(res, (rr.seq_start, rr.seq_end), toks=(rr.tok_start, rr.tok_end), n_rows=g.n_rows, n_toks=g.n_toks)
        out["handle"] = lid
        self._done_g1(entry, rank)
        return out

    def _done_g1(self, entry: _Entry, rank: int) -> None:
        with self._cv:
            entry.pend_g1.discard(rank)
            if not entry.pend_g1 and not entry.pend_g2:
                self._entries.pop(entry.eid, None)

    def _op_fetch_g2(self, rank: int, req: Dict[str, Any]) -> Dict[str, Any]:
        lid = int(req["handle"])
        gid, hr = divmod(lid, self.dp_size)
        if hr != rank:
            raise DpError(f"handle {lid} does not belong to rank {rank}")
        with self._cv:
            g2 = self._g2s[gid] if gid in self._g2s else None
        if g2 is None:
            raise DpError(f"unknown Graph-2 fetch handle {lid} (epoch aborted or already consumed)")
        block, tmo = self._fetch_args(req)
        res = self._host_result(g2, lambda: self._host("fetch").spec_accept_and_propose_fetch(g2.host_handle, block=block, timeout_ms=tmo))
        if "ready" in res and res["ready"] is False:
            return {"ready": False, "handle": lid}
        rows = g2.rows[rank] if rank in g2.rows else (0, 0)
        out = slice_result(res, rows, n_rows=g2.n_rows, n_toks=g2.n_rows)
        out["handle"] = lid
        with self._cv:
            g2.pend.discard(rank)
            g2.entry.pend_g2.discard(rank)
            if not g2.pend:
                self._g2s.pop(gid, None)
            if not g2.entry.pend_g1 and not g2.entry.pend_g2:
                self._entries.pop(g2.entry.eid, None)
        return out

    # ------------------------------------------------------------------ worker passthrough (KV / release)
    def _worker_request(self, method: str, params: Dict[str, Any]) -> Any:
        with self._locks["aux"]:
            return self._host("aux").send_request(method, params)

    def _op_kv_free(self, rank: int, req: Dict[str, Any]) -> Any:
        params: Dict[str, Any] = {"blocks": [int(b) for b in req["blocks"]]}
        if "tag" in req and req["tag"] is not None:
            params["tag"] = req["tag"]
        return self._worker_request(P.METHOD_KV_FREE, translate_kv_params(P.METHOD_KV_FREE, params, self._offset_fn(rank)))

    def _op_release(self, rank: int, req: Dict[str, Any]) -> Any:
        return self._worker_request(P.METHOD_RELEASE_REQUEST, {"request_id": req["request_id"]})

    def _op_worker(self, rank: int, req: Dict[str, Any]) -> Any:
        method = str(req["method"])
        params = translate_kv_params(method, req["params"] if ("params" in req and req["params"] is not None) else {}, self._offset_fn(rank))
        return self._worker_request(method, params)


class DpCoordinatorClient:
    """Per-rank coordinator client (UDS connection pool, or in-process loopback for rank 0)."""

    def __init__(
        self, local_dp_rank: int, *, server: Optional[DpHostCoordinatorServer] = None, address: Optional[Tuple[str, Any]] = None,
    ) -> None:
        if (server is None) == (address is None):
            raise ValueError("DpCoordinatorClient needs exactly one of server= or address=")
        self.rank, self._server, self._address = int(local_dp_rank), server, address
        self._gen, self._seq = 0, 0
        self._lock = threading.Lock()
        self._pool: List[socket.socket] = []
        self._closed = False

    # --------------------------------------------------------------- transport
    def _connect(self) -> socket.socket:
        kind, addr = self._address
        sock = socket.socket(socket.AF_UNIX if kind == "unix" else socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.connect(addr)
        except OSError:
            sock.close()
            raise
        return sock

    def probe(self) -> None:
        """Open and close one connection (reachability check for retry-connect); loopback is always reachable."""
        if self._server is None:
            self._connect().close()

    def _send(self, req: Dict[str, Any]) -> Dict[str, Any]:
        if self._server is not None:
            return self._server.handle(req)
        with self._lock:
            sock = self._pool.pop() if self._pool else None
        try:
            if sock is None:
                sock = self._connect()
            P.send_frame(sock, pickle.dumps(req, protocol=pickle.HIGHEST_PROTOCOL))
            resp = pickle.loads(P.recv_frame(sock))
        except (OSError, P.WorkerError, pickle.UnpicklingError, EOFError) as exc:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            raise WorkerError(f"dp coordinator transport failure on {req['op']!r}: {exc}") from exc
        with self._lock:
            if self._closed:
                sock.close()
            else:
                self._pool.append(sock)
        return resp

    def close(self) -> None:
        with self._lock:
            self._closed, pool, self._pool = True, self._pool, []
        for s in pool:
            try:
                s.close()
            except OSError:
                pass

    # --------------------------------------------------------------- epoch / generation
    @property
    def gen(self) -> int:
        return self._gen

    @property
    def epoch(self) -> int:
        return epoch_of(self._gen, self._seq)

    def _adopt(self, resp: Dict[str, Any]) -> None:
        g = int(resp["gen"]) if "gen" in resp else self._gen
        with self._lock:
            if g != self._gen:
                self._gen, self._seq = g, 0

    def _advance(self, epoch: int) -> None:
        with self._lock:
            if epoch == epoch_of(self._gen, self._seq):
                self._seq += 1

    def call(self, op: str, **fields: Any) -> Any:
        req = dict(fields)
        req["op"], req["local_dp_rank"] = op, self.rank
        if "epoch" not in req or req["epoch"] is None:
            req["epoch"] = self.epoch
        req["gen"] = self._gen
        resp = self._send(req)
        self._adopt(resp)
        if not resp["ok"]:
            raise WorkerRequestError(str(resp["error"]))
        return resp["result"]

    # --------------------------------------------------------------- ops
    def dp_init_info(self) -> Dict[str, Any]:
        return self.call("dp_init_info")

    def _g1(self, op: str, payload: Optional[Dict[str, Any]], *, step_kind: str, is_noop: bool, needs_drain: bool, in_flight: int, attempt: int, epoch: Optional[int]) -> Dict[str, Any]:
        ep = self.epoch if epoch is None else int(epoch)
        res = self.call(op, epoch=ep, attempt=int(attempt), step_kind=step_kind, is_noop=bool(is_noop), needs_drain=bool(needs_drain), in_flight=int(in_flight), payload=payload)
        if not ("dp_drain_first" in res and res["dp_drain_first"]):
            self._advance(ep)
        return res

    def dp_submit_graph1(self, payload: Optional[Dict[str, Any]], *, step_kind: str = "decode", is_noop: bool = False, needs_drain: bool = False, in_flight: int = 0, attempt: int = 0, epoch: Optional[int] = None) -> Dict[str, Any]:
        return self._g1("dp_submit_graph1", payload, step_kind=step_kind, is_noop=is_noop, needs_drain=needs_drain, in_flight=in_flight, attempt=attempt, epoch=epoch)

    def dp_sync_fallback(self, payload: Dict[str, Any], *, in_flight: int = 0, attempt: int = 0, epoch: Optional[int] = None) -> Dict[str, Any]:
        return self._g1("dp_sync_fallback", payload, step_kind="sync", is_noop=False, needs_drain=True, in_flight=in_flight, attempt=attempt, epoch=epoch)

    def dp_submit_graph2(self, payload: Dict[str, Any], *, is_noop: bool = False, epoch: Optional[int] = None) -> Dict[str, Any]:
        return self.call("dp_submit_graph2", epoch=epoch, is_noop=bool(is_noop), payload=payload, handle=payload["rpc_handle"] if "rpc_handle" in payload else None)

    def dp_fetch_normal(self, handle: int, *, block: bool = True, timeout_ms: Optional[int] = None, epoch: Optional[int] = None) -> Dict[str, Any]:
        return self.call("dp_fetch_normal", epoch=epoch, handle=int(handle), block=bool(block), timeout_ms=timeout_ms)

    def dp_fetch_graph2(self, handle: int, *, block: bool = True, timeout_ms: Optional[int] = None, epoch: Optional[int] = None) -> Dict[str, Any]:
        return self.call("dp_fetch_graph2", epoch=epoch, handle=int(handle), block=bool(block), timeout_ms=timeout_ms)

    def dp_reset_async(self, reason: str = "") -> Dict[str, Any]:
        return self.call("dp_reset_async", reason=reason)

    def dp_kv_free(self, blocks: List[int], tag: Optional[str] = None) -> Dict[str, Any]:
        return self.call("dp_kv_free", blocks=[int(b) for b in blocks], tag=tag)

    def dp_release_request(self, request_id: Any) -> Dict[str, Any]:
        return self.call("dp_release_request", request_id=request_id)

    def dp_worker_op(self, method: str, params: Optional[Dict[str, Any]] = None) -> Any:
        return self.call("dp_worker_op", method=method, params=dict(params or {}))
