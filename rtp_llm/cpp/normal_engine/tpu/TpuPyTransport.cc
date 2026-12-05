#include <cstdint>
#include <exception>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/stl.h>
#include <torch/python.h>

#include "rtp_llm/cpp/normal_engine/tpu/TpuWorkerBridge.h"

namespace py = pybind11;

namespace rtp_llm {
namespace tpu {
namespace {

torch::Tensor ensureCpuTensor(const torch::Tensor& tensor) {
    if (!tensor.defined()) {
        return torch::Tensor();
    }
    torch::Tensor cpu = tensor.device().is_cpu() ? tensor : tensor.to(torch::kCPU);
    return cpu.contiguous();
}

// Maps a Python exception to a Status; exceptions matching the model's
// `recoverable_forward_error_type` (e.g. WorkerRequestError) are marked recoverable so
// TpuExecutor fails only the current batch instead of the engine. Requires the GIL.
absl::Status pyErrorToStatus(const py::object& model, const py::error_already_set& error, const char* where) {
    absl::Status status = absl::InternalError(std::string(where) + " Python error: " + error.what());
    try {
        if (model && !model.is_none() && py::hasattr(model, "recoverable_forward_error_type")) {
            py::object error_type = model.attr("recoverable_forward_error_type");
            if (PyExceptionClass_Check(error_type.ptr()) && error.matches(error_type.ptr())) {
                return markRecoverable(status);
            }
        }
    } catch (const py::error_already_set&) {
        // Keep the original (fatal) status if the attribute lookup itself fails.
    }
    return status;
}

py::dict samplingParamsToPyDict(const TpuWireSamplingParams& params) {
    py::dict d;
    d["do_sample"]    = params.do_sample;
    d["temperature"]  = params.temperature;
    d["top_k"]        = params.top_k;
    d["top_p"]        = params.top_p;
    d["prng_seed"]    = params.prng_seed;
    d["force_accept"] = params.force_accept;
    return d;
}

py::object wrapTensorOrNone(const torch::Tensor& tensor) {
    if (!tensor.defined()) {
        return py::none();
    }
    return py::cast(ensureCpuTensor(tensor));
}

py::dict graph1RequestToPyDict(const TpuWireGraph1Request& req) {
    py::dict d;
    d["step_id"]               = req.step_id;
    d["token_ids"]             = wrapTensorOrNone(req.token_ids);
    d["positions"]             = wrapTensorOrNone(req.positions);
    d["seq_lens"]              = wrapTensorOrNone(req.seq_lens);
    d["q_lens"]                = wrapTensorOrNone(req.q_lens);
    d["cu_seqlens"]            = wrapTensorOrNone(req.cu_seqlens);
    d["block_tables"]          = wrapTensorOrNone(req.block_tables);
    d["total_tokens"]          = req.token_ids.defined() ? req.token_ids.numel() : int64_t{0};
    d["num_seqs"]              = req.seq_lens.defined() ? req.seq_lens.numel() : int64_t{0};
    d["propose_step"]          = req.is_target_verify ? req.propose_step : int32_t{0};
    d["mode"]                  = req.mode;
    d["is_target_verify"]      = req.is_target_verify;
    d["cache_device_hidden"]   = req.cache_device_hidden;
    d["skip_wire_hidden"]      = req.skip_wire_hidden;
    d["compute_lm_head"]       = req.compute_lm_head;
    d["return_sampled_tokens"] = req.return_sampled_tokens;
    d["request_slots"]         = req.request_slots;
    d["client_window"]         = req.client_window;
    if (req.has_sampling_params) {
        d["sampling_params"] = samplingParamsToPyDict(req.sampling_params);
    }
    if (req.dp_step_sync) {
        // Host-coordinator barrier inputs (rank-local; the coordinator merges ranks).
        d["step_kind"]   = req.step_kind;
        d["is_noop"]     = req.is_noop;
        d["needs_drain"] = req.needs_drain;
        d["in_flight"]   = req.in_flight;
        d["attempt"]     = req.attempt;
    }
    return d;
}

py::dict graph2RequestToPyDict(const TpuWireGraph2Request& req) {
    py::dict d;
    d["step_id"]              = req.step_id;
    d["rpc_handle"]           = req.rpc_handle;
    d["device_hidden_handle"] = req.device_hidden_handle;
    d["device_logits_handle"] = req.device_logits_handle;
    d["draft_tokens"]         = wrapTensorOrNone(req.draft_tokens);
    d["has_allow_mask"]       = req.has_allow_mask;
    d["packed_allow_mask"]    = wrapTensorOrNone(req.packed_allow_mask);
    d["logits_row_indices"]   = wrapTensorOrNone(req.logits_row_indices);
    d["spec_cap"]             = wrapTensorOrNone(req.spec_cap);
    d["sampling_params"]      = samplingParamsToPyDict(req.sampling_params);
    d["request_slots"]        = req.request_slots;
    d["draft_block_tables"]   = wrapTensorOrNone(req.draft_block_tables);
    d["draft_kv_lens"]        = wrapTensorOrNone(req.draft_kv_lens);
    d["propose_steps"]        = req.propose_steps;
    d["vocab_size"]           = req.vocab_size;
    d["update_future_map"]    = req.update_future_map;
    if (req.dp_step_sync) {
        d["is_noop"] = req.is_noop;
    }
    return d;
}

int64_t extractInt64AttrOrKey(py::handle obj, const char* key1, const char* key2, int64_t fallback) {
    if (!obj || obj.is_none()) {
        return fallback;
    }
    if (py::isinstance<py::dict>(obj)) {
        py::dict d = py::reinterpret_borrow<py::dict>(obj);
        if (d.contains(key1) && !d[key1].is_none()) {
            return py::cast<int64_t>(d[key1]);
        }
        if (key2 != nullptr && d.contains(key2) && !d[key2].is_none()) {
            return py::cast<int64_t>(d[key2]);
        }
        return fallback;
    }
    if (py::hasattr(obj, key1)) {
        py::object attr = obj.attr(key1);
        if (!attr.is_none()) {
            return py::cast<int64_t>(attr);
        }
    }
    if (key2 != nullptr && py::hasattr(obj, key2)) {
        py::object attr = obj.attr(key2);
        if (!attr.is_none()) {
            return py::cast<int64_t>(attr);
        }
    }
    return fallback;
}

bool extractBoolAttrOrKey(py::handle obj, const char* key) {
    if (!obj || obj.is_none()) {
        return false;
    }
    py::object val = py::none();
    if (py::isinstance<py::dict>(obj)) {
        py::dict d = py::reinterpret_borrow<py::dict>(obj);
        if (d.contains(key)) {
            val = py::reinterpret_borrow<py::object>(d[key]);
        }
    } else if (py::hasattr(obj, key)) {
        val = obj.attr(key);
    }
    return !val.is_none() && py::cast<bool>(val);
}

StepSyncInfo extractStepSyncInfo(py::handle obj) {
    StepSyncInfo sync;
    sync.all_idle    = extractBoolAttrOrKey(obj, "dp_all_idle");
    sync.drain_first = extractBoolAttrOrKey(obj, "dp_drain_first");
    sync.spec_round  = extractBoolAttrOrKey(obj, "dp_spec_round");
    return sync;
}

torch::Tensor pyValueToTensor(py::handle val) {
    if (!val || val.is_none()) {
        return torch::Tensor();
    }
    py::object torch_mod = py::module_::import("torch");
    if (py::isinstance(val, torch_mod.attr("Tensor"))) {
        return py::cast<torch::Tensor>(val);
    }
    return torch_mod.attr("as_tensor")(val).cast<torch::Tensor>();
}

TpuWireStepResponse pyDictToWireResponse(py::handle raw_obj, bool expected_is_spec) {
    TpuWireStepResponse resp;
    resp.is_spec = expected_is_spec;
    if (!raw_obj || raw_obj.is_none()) {
        resp.error      = "worker returned None response";
        resp.error_code = ErrorCode::EXECUTION_EXCEPTION;
        return resp;
    }

    auto read_field = [&](const char* key) -> py::object {
        if (py::isinstance<py::dict>(raw_obj)) {
            py::dict d = py::reinterpret_borrow<py::dict>(raw_obj);
            if (d.contains(key)) {
                return py::reinterpret_borrow<py::object>(d[key]);
            }
            return py::none();
        }
        if (py::hasattr(raw_obj, key)) {
            return raw_obj.attr(key);
        }
        return py::none();
    };

    py::object err_obj = read_field("error");
    if (!err_obj.is_none()) {
        resp.error      = py::cast<std::string>(py::str(err_obj));
        resp.error_code = ErrorCode::EXECUTION_EXCEPTION;
        py::object err_code_obj = read_field("error_code");
        if (!err_code_obj.is_none() && py::isinstance<py::int_>(err_code_obj)
            && !py::isinstance<py::bool_>(err_code_obj)) {
            const int64_t code_val = py::cast<int64_t>(err_code_obj);
            if (code_val != 0 && code_val >= std::numeric_limits<int32_t>::min()
                && code_val <= std::numeric_limits<int32_t>::max()) {
                resp.error_code = static_cast<ErrorCode>(static_cast<int32_t>(code_val));
            }
        }
    }
    resp.sync           = extractStepSyncInfo(raw_obj);
    py::object step_obj = read_field("step_id");
    if (!step_obj.is_none()) {
        resp.step_id = py::cast<uint64_t>(step_obj);
    }
    py::object is_spec_obj = read_field("is_spec");
    if (!is_spec_obj.is_none()) {
        resp.is_spec = py::cast<bool>(is_spec_obj);
    }

    resp.accepted_tokens    = pyValueToTensor(read_field("accepted_tokens"));
    resp.sampled_tokens     = pyValueToTensor(read_field("sampled_tokens"));
    resp.accept_len         = pyValueToTensor(read_field("accept_len"));
    resp.next_draft_tokens  = pyValueToTensor(read_field("next_draft_tokens"));
    resp.accepted_logprobs  = pyValueToTensor(read_field("accepted_logprobs"));
    resp.host_logits        = pyValueToTensor(read_field("host_logits"));
    if (!resp.host_logits.defined()) {
        resp.host_logits = pyValueToTensor(read_field("logits"));
    }
    resp.host_hidden_states = pyValueToTensor(read_field("host_hidden_states"));
    if (!resp.host_hidden_states.defined()) {
        resp.host_hidden_states = pyValueToTensor(read_field("hidden_states"));
    }

    py::object stream_errs = read_field("stream_errors");
    if (!stream_errs.is_none() && py::isinstance<py::sequence>(stream_errs)) {
        for (py::handle item : stream_errs) {
            if (item.is_none()) {
                resp.stream_errors.push_back(std::nullopt);
            } else {
                TpuWireStreamError err;
                if (py::isinstance<py::dict>(item)) {
                    py::dict ed = py::reinterpret_borrow<py::dict>(item);
                    if (ed.contains("code") && !ed["code"].is_none()) {
                        err.code = static_cast<ErrorCode>(py::cast<int32_t>(ed["code"]));
                    }
                    if (ed.contains("message") && !ed["message"].is_none()) {
                        err.message = py::cast<std::string>(py::str(ed["message"]));
                    }
                } else {
                    err.message = py::cast<std::string>(py::str(item));
                }
                resp.stream_errors.push_back(std::move(err));
            }
        }
    }

    return resp;
}

// Pybind11 transport wrapping Python TpuProxyModel with strict GIL protection.
class PyTpuWorkerTransport final : public ITpuWorkerTransport {
public:
    explicit PyTpuWorkerTransport(py::object py_model): model_(std::move(py_model)) {
        capabilities_ = queryCapabilitiesLocked();
    }

    ~PyTpuWorkerTransport() override {
        if (!Py_IsInitialized()) {
            model_.release();
            return;
        }
        py::gil_scoped_acquire gil;
        model_ = py::object();
    }

    TpuWorkerCapabilities capabilities() const override {
        return capabilities_;
    }

    absl::StatusOr<TpuGraph1Handle> submitGraph1(const TpuWireGraph1Request& req) override {
        if (!Py_IsInitialized()) {
            return absl::FailedPreconditionError("Python interpreter is not initialized");
        }
        py::gil_scoped_acquire gil;
        if (!model_ || model_.is_none()) {
            return absl::FailedPreconditionError("TpuWorkerBridge: py_model is None");
        }
        try {
            py::dict payload = graph1RequestToPyDict(req);
            py::object res;
            if (py::hasattr(model_, "submit_graph1_wire")) {
                res = model_.attr("submit_graph1_wire")(payload);
            } else if (py::hasattr(model_, "_client_forward_submit")) {
                res = model_.attr("_client_forward_submit")(payload, py::arg("client_window") = req.client_window);
            } else {
                return absl::UnimplementedError("py_model missing submit_graph1_wire / _client_forward_submit");
            }
            const int64_t rpc_hdl    = extractInt64AttrOrKey(res, "rpc_handle", "handle", -1);
            const int64_t hidden_hdl = extractInt64AttrOrKey(res, "device_hidden_handle", nullptr, -1);
            const int64_t logits_hdl = extractInt64AttrOrKey(res, "device_logits_handle", nullptr, -1);
            return TpuWireCodec::decodeGraph1Ack(rpc_hdl, hidden_hdl, logits_hdl, extractStepSyncInfo(res));
        } catch (const py::error_already_set& e) {
            return pyErrorToStatus(model_, e, "submitGraph1");
        } catch (const std::exception& e) {
            return absl::InternalError(std::string("submitGraph1 C++ error: ") + e.what());
        }
    }

    absl::StatusOr<TpuWireStepResponse> fetchNormal(const TpuGraph1Handle& handle, int64_t timeout_ms) override {
        if (!Py_IsInitialized()) {
            return absl::FailedPreconditionError("Python interpreter is not initialized");
        }
        py::gil_scoped_acquire gil;
        if (!model_ || model_.is_none()) {
            return absl::FailedPreconditionError("TpuWorkerBridge: py_model is None");
        }
        try {
            py::object res;
            if (py::hasattr(model_, "fetch_normal_wire")) {
                res = model_.attr("fetch_normal_wire")(handle.rpc_handle, timeout_ms);
            } else if (py::hasattr(model_, "_client_forward_fetch")) {
                res = model_.attr("_client_forward_fetch")(
                    handle.rpc_handle, py::arg("block") = true, py::arg("timeout_ms") = timeout_ms);
            } else {
                return absl::UnimplementedError("py_model missing fetch_normal_wire / _client_forward_fetch");
            }
            return pyDictToWireResponse(res, /*expected_is_spec=*/false);
        } catch (const py::error_already_set& e) {
            return pyErrorToStatus(model_, e, "fetchNormal");
        } catch (const std::exception& e) {
            return absl::InternalError(std::string("fetchNormal C++ error: ") + e.what());
        }
    }

    absl::StatusOr<TpuGraph2Handle> submitGraph2(const TpuWireGraph2Request& req) override {
        if (!Py_IsInitialized()) {
            return absl::FailedPreconditionError("Python interpreter is not initialized");
        }
        py::gil_scoped_acquire gil;
        if (!model_ || model_.is_none()) {
            return absl::FailedPreconditionError("TpuWorkerBridge: py_model is None");
        }
        try {
            py::dict payload = graph2RequestToPyDict(req);
            py::object res;
            if (py::hasattr(model_, "submit_graph2_wire")) {
                res = model_.attr("submit_graph2_wire")(payload);
            } else if (py::hasattr(model_, "_worker_client")) {
                res = model_.attr("_worker_client")().attr("send_request")("spec_accept_and_propose_submit", payload);
            } else {
                return absl::UnimplementedError("py_model missing submit_graph2_wire");
            }
            const int64_t rpc_hdl = extractInt64AttrOrKey(res, "rpc_handle", "handle", -1);
            return TpuWireCodec::decodeGraph2Ack(rpc_hdl);
        } catch (const py::error_already_set& e) {
            return pyErrorToStatus(model_, e, "submitGraph2");
        } catch (const std::exception& e) {
            return absl::InternalError(std::string("submitGraph2 C++ error: ") + e.what());
        }
    }

    absl::StatusOr<TpuWireStepResponse> fetchGraph2(const TpuGraph2Handle& handle, int64_t timeout_ms) override {
        if (!Py_IsInitialized()) {
            return absl::FailedPreconditionError("Python interpreter is not initialized");
        }
        py::gil_scoped_acquire gil;
        if (!model_ || model_.is_none()) {
            return absl::FailedPreconditionError("TpuWorkerBridge: py_model is None");
        }
        try {
            py::object res;
            if (py::hasattr(model_, "fetch_graph2_wire")) {
                res = model_.attr("fetch_graph2_wire")(handle.rpc_handle, timeout_ms);
            } else if (py::hasattr(model_, "_worker_client")) {
                py::dict params;
                params["handle"]     = handle.rpc_handle;
                params["block"]      = true;
                params["timeout_ms"] = timeout_ms;
                res = model_.attr("_worker_client")().attr("send_request")("spec_accept_and_propose_fetch", params);
            } else {
                return absl::UnimplementedError("py_model missing fetch_graph2_wire");
            }
            return pyDictToWireResponse(res, /*expected_is_spec=*/true);
        } catch (const py::error_already_set& e) {
            return pyErrorToStatus(model_, e, "fetchGraph2");
        } catch (const std::exception& e) {
            return absl::InternalError(std::string("fetchGraph2 C++ error: ") + e.what());
        }
    }

    absl::StatusOr<TpuWireStepResponse> runSyncFallback(const TpuWireSyncFallbackRequest& req) override {
        if (!Py_IsInitialized()) {
            return absl::FailedPreconditionError("Python interpreter is not initialized");
        }
        py::gil_scoped_acquire gil;
        if (!model_ || model_.is_none()) {
            return absl::FailedPreconditionError("TpuWorkerBridge: py_model is None");
        }
        try {
            py::dict payload = graph1RequestToPyDict(req.forward);
            payload["is_spec"]        = req.is_spec;
            payload["propose_steps"]  = req.propose_steps;
            payload["vocab_size"]     = req.vocab_size;
            payload["has_allow_mask"] = req.has_allow_mask;
            if (req.is_spec) {
                payload["draft_tokens"]       = wrapTensorOrNone(req.draft_tokens);
                payload["packed_allow_mask"]  = wrapTensorOrNone(req.packed_allow_mask);
                payload["logits_row_indices"] = wrapTensorOrNone(req.logits_row_indices);
                payload["spec_cap"]           = wrapTensorOrNone(req.spec_cap);
                payload["sampling_params"]    = samplingParamsToPyDict(req.sampling_params);
            } else if (req.has_allow_mask) {
                payload["packed_allow_mask"]  = wrapTensorOrNone(req.packed_allow_mask);
                payload["logits_row_indices"] = wrapTensorOrNone(req.logits_row_indices);
            }
            py::object res;
            if (py::hasattr(model_, "run_sync_fallback_wire")) {
                res = model_.attr("run_sync_fallback_wire")(payload);
            } else if (py::hasattr(model_, "_client_forward")) {
                res = model_.attr("_client_forward")(payload);
            } else {
                return absl::UnimplementedError("py_model missing run_sync_fallback_wire / _client_forward");
            }
            return pyDictToWireResponse(res, /*expected_is_spec=*/req.is_spec);
        } catch (const py::error_already_set& e) {
            return pyErrorToStatus(model_, e, "runSyncFallback");
        } catch (const std::exception& e) {
            return absl::InternalError(std::string("runSyncFallback C++ error: ") + e.what());
        }
    }

    absl::Status reset() override {
        if (!Py_IsInitialized()) {
            return absl::FailedPreconditionError("Python interpreter is not initialized");
        }
        py::gil_scoped_acquire gil;
        if (!model_ || model_.is_none()) {
            return absl::FailedPreconditionError("TpuWorkerBridge: py_model is None");
        }
        try {
            if (py::hasattr(model_, "reset_async_forward")) {
                model_.attr("reset_async_forward")();
            } else if (py::hasattr(model_, "_worker_client")) {
                model_.attr("_worker_client")().attr("send_request")("forward_reset");
            }
            return absl::OkStatus();
        } catch (const py::error_already_set& e) {
            return pyErrorToStatus(model_, e, "reset");
        } catch (const std::exception& e) {
            return absl::InternalError(std::string("reset C++ error: ") + e.what());
        }
    }

private:
    TpuWorkerCapabilities queryCapabilitiesLocked() const {
        if (!Py_IsInitialized() || !model_ || model_.is_none()) {
            return TpuWorkerCapabilities{};
        }
        py::gil_scoped_acquire gil;
        try {
            std::unordered_map<std::string, int64_t> ints;
            std::unordered_map<std::string, bool>    bools;

            py::object cap_obj = py::none();
            if (py::hasattr(model_, "tpu_worker_capabilities")) {
                cap_obj = model_.attr("tpu_worker_capabilities")();
            }
            if (py::isinstance<py::dict>(cap_obj)) {
                py::dict d = py::reinterpret_borrow<py::dict>(cap_obj);
                for (auto kv : d) {
                    const std::string key = py::cast<std::string>(kv.first);
                    if (kv.second.is_none()) {
                        continue;
                    }
                    if (py::isinstance<py::bool_>(kv.second)) {
                        bools[key] = py::cast<bool>(kv.second);
                    } else if (py::isinstance<py::int_>(kv.second)) {
                        ints[key] = py::cast<int64_t>(kv.second);
                    }
                }
                return TpuWireCodec::parseCapabilities(ints, bools);
            }

            if (py::hasattr(model_, "supports_2graph_spec")) {
                bools["supports_2graph_spec"] = py::cast<bool>(model_.attr("supports_2graph_spec"));
            }
            if (py::hasattr(model_, "supports_future_map_target_verify")) {
                bools["supports_future_map_target_verify"] =
                    py::cast<bool>(model_.attr("supports_future_map_target_verify"));
            }
            if (py::hasattr(model_, "config") && py::hasattr(model_.attr("config"), "vocab_size")) {
                ints["vocab_size"] = py::cast<int64_t>(model_.attr("config").attr("vocab_size"));
            }
            if (py::hasattr(model_, "max_seqs_per_rank")) {
                py::object val = model_.attr("max_seqs_per_rank");
                if (!val.is_none() && py::isinstance<py::int_>(val) && !py::isinstance<py::bool_>(val)) {
                    ints["max_seqs_per_rank"] = py::cast<int64_t>(val);
                }
            }
            if (py::hasattr(model_, "needs_dp_step_sync")) {
                py::object val = model_.attr("needs_dp_step_sync");
                if (!val.is_none() && py::isinstance<py::bool_>(val)) {
                    bools["needs_dp_step_sync"] = py::cast<bool>(val);
                }
            }
            return TpuWireCodec::parseCapabilities(ints, bools);
        } catch (const py::error_already_set&) {
            return TpuWorkerCapabilities{};
        }
    }

    py::object            model_;
    TpuWorkerCapabilities capabilities_;
};

}  // namespace

std::shared_ptr<ITpuWorkerTransport> makePyTpuWorkerTransport(pybind11::object py_model) {
    return std::make_shared<PyTpuWorkerTransport>(std::move(py_model));
}

}  // namespace tpu
}  // namespace rtp_llm
