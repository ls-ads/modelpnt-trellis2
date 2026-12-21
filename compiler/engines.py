"""Build and measure fixed tensor batches on the selected GPU, without CPU fallback."""
from pathlib import Path
import statistics
import time

from profiles import digest


def onnx_runner(torch, graph, output, facts):
    import numpy as np
    import onnxruntime as ort

    stream = torch.cuda.current_stream()
    if not stream.cuda_stream:
        raise RuntimeError("ORT requires an explicit CUDA stream")
    device = torch.cuda.current_device()
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
    opts.optimized_model_filepath = str(graph.with_name("optimized.onnx"))
    opts.add_session_config_entry("session.optimized_model_external_initializers_file_name", "optimized.bin")
    opts.add_session_config_entry("session.optimized_model_external_initializers_min_size_in_bytes", "1024")
    options = dict(device_id=device, user_compute_stream=str(stream.cuda_stream), use_tf32="0",
                   cudnn_conv_algo_search="EXHAUSTIVE", cudnn_conv_use_max_workspace="1")
    runner = ort.InferenceSession(str(graph), sess_options=opts, providers=[("CUDAExecutionProvider", options)])
    runner.disable_fallback()
    if runner.get_providers()[0] != "CUDAExecutionProvider":
        raise RuntimeError("CUDA execution provider unavailable")
    facts.update(version=ort.__version__, optimization="ORT_ENABLE_ALL", tf32=False)
    ports = runner.get_inputs()
    if [port.name for port in ports] != [f"x{i}" for i in range(len(ports))]:
        raise ValueError("graph inputs changed")
    if len(runner.get_outputs()) != 1 or runner.get_outputs()[0].name != "result":
        raise ValueError("graph output contract")

    def invoke(*args):
        if torch.cuda.current_stream() != stream or len(args) != len(ports):
            raise ValueError("binding or stream changed")
        y = torch.empty_like(output, memory_format=torch.contiguous_format)
        binding = runner.io_binding()
        for port, x in zip(ports, args):
            if not x.is_contiguous() or x.device != output.device or list(x.shape) != port.shape:
                raise ValueError("input layout")
            dtype = {torch.float32: np.float32, torch.int32: np.int32, torch.int64: np.int64}[x.dtype]
            binding.bind_input(port.name, "cuda", device, dtype, tuple(x.shape), x.data_ptr())
        binding.bind_output("result", "cuda", device, np.float32, tuple(y.shape), y.data_ptr())
        runner.run_with_iobinding(binding)
        return y
    return invoke


def trt_runner(torch, graph, output, profile, facts):
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.ERROR)
    builder = trt.Builder(logger)
    network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(graph)):
        raise RuntimeError(f"TensorRT rejected graph ({parser.num_errors} parser errors)")
    cfg = builder.create_builder_config()
    cfg.clear_flag(trt.BuilderFlag.TF32)
    if profile.precision != "fp32":
        cfg.set_flag(getattr(trt.BuilderFlag, profile.precision.upper()))
    cfg.builder_optimization_level = profile.level
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, profile.workspace_mib << 20)
    # The parent directory is private to one Colab job. No cache is
    # downloaded, shared between users or reused across driver versions.
    key = profile.cache_key(torch, trt.__version__)
    cache_file = graph.parent.parent / (key + ".timing")
    prior = cache_file.read_bytes() if cache_file.is_file() else b""
    facts.update(cache_hit=bool(prior), timing_input_sha256=digest(cache_file) if prior else None)
    cache = cfg.create_timing_cache(prior)
    if not cfg.set_timing_cache(cache, False):
        raise RuntimeError("timing cache")
    plan = builder.build_serialized_network(network, cfg)
    if plan is None:
        raise RuntimeError("TensorRT build failed")
    binary = graph.with_suffix(".engine")
    binary.write_bytes(bytes(plan))
    timing = bytes(cfg.get_timing_cache().serialize())
    graph.with_suffix(".timing").write_bytes(timing)
    temp = graph.parent/"next.timing"
    temp.write_bytes(timing)
    temp.replace(cache_file)
    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(plan)
    if engine is None:
        raise RuntimeError("engine could not be deserialized")
    context = engine.create_execution_context()
    facts.update(version=trt.__version__, engine_sha256=digest(binary),
                 layers=engine.num_layers, level=profile.level, workspace_mib=profile.workspace_mib)
    if (context is None or tuple(engine.get_tensor_shape("result")) != tuple(output.shape)
            or engine.get_tensor_dtype("result") != trt.float32):
        raise ValueError("engine output contract")

    def invoke(*args):
        if logger is None or runtime is None or len(args)+1 != engine.num_io_tensors:
            raise ValueError("engine input count")
        for i, x in enumerate(args):
            name = f"x{i}"
            dtype = {torch.float32: trt.float32, torch.int32: trt.int32, torch.int64: trt.int64}[x.dtype]
            if (x.device != output.device or not x.is_contiguous()
                    or tuple(engine.get_tensor_shape(name)) != tuple(x.shape)
                    or engine.get_tensor_dtype(name) != dtype or not context.set_tensor_address(name, x.data_ptr())):
                raise ValueError("engine input contract")
        y = torch.empty_like(output, memory_format=torch.contiguous_format)
        if (not context.set_tensor_address("result", y.data_ptr())
                or not context.execute_async_v3(torch.cuda.current_stream().cuda_stream)):
            raise RuntimeError("TensorRT execution failed")
        return y
    return invoke


def compare(torch, y, ref):
    if y.shape != ref.shape or y.device != ref.device or not torch.isfinite(y).all().item():
        raise ValueError("invalid output")
    a, b = y.float().flatten(1), ref.float().flatten(1)
    return dict(cosine_min=torch.nn.functional.cosine_similarity(a, b, dim=1).amin().item(),
                max_abs=(a-b).abs().amax().item(),
                relative_l2_max=((a-b).norm(dim=1)/b.norm(dim=1).clamp_min(1e-8)).amax().item())


def measure(torch, runner, args, count):
    for _ in range(3):
        runner(*args)
    torch.cuda.synchronize()
    samples = []
    for _ in range(count):
        before, after = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        before.record()
        runner(*args)
        after.record()
        after.synchronize()
        samples.append(before.elapsed_time(after))
    ms = statistics.median(samples)
    return dict(cuda_median_ms=ms, samples=count, items_per_second=1000*args[0].shape[0]/ms)


def benchmark(torch, template, graph, samples, references, profile, record, advance=None):
    ort_graph = graph.with_name(record.get("ort_graph", graph.name))
    factories = dict(onnx=lambda f: onnx_runner(torch, ort_graph, template, f),
                     trt=lambda f: trt_runner(torch, graph, template, profile, f))
    for key, create in factories.items():
        facts = record[key] = dict(state="build")
        start = time.monotonic()
        try:
            runner = create(facts)
            facts.update(build_s=time.monotonic()-start, state="validate")
            try:
                scores = [compare(torch, runner(*args), ref) for args, ref in zip(samples, references, strict=True)]
                facts.update(parity=scores, state="measure")
                facts.update(measure(torch, runner, samples[0], profile.repeats))
                ok = all(s["cosine_min"] >= .999 and s["relative_l2_max"] <= .02 for s in scores)
                # A diagnostic chain measures accumulated drift even for
                # rejected segments. The report stays rejected in that case.
                if advance is not None:
                    facts["state"] = "propagate"
                    advance(key, runner)
                facts["state"] = "pass" if ok else "drift"
            finally:
                del runner
        except Exception as exc:
            facts.update(failed_at=facts["state"], state="error", error=type(exc).__name__)
        torch.cuda.empty_cache()


def explicit_stream(torch):
    """Enter a non-null CUDA stream, preserving caller ordering."""
    from contextlib import contextmanager

    @contextmanager
    def ordered():
        caller = torch.cuda.current_stream()
        stream = caller if caller.cuda_stream else torch.cuda.Stream()
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                yield
        finally:
            caller.wait_stream(stream)

    return ordered()
