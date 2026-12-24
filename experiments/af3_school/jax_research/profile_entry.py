"""Isolated stage probe derived from the installed, pinned AF3 Model."""

import hashlib
import os
from pathlib import Path
import sys
import time

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, "/opt/alphafold3")
import run_alphafold as official

PHASES = ("trunk", "diffusion", "confidence", "distogram")


def source_slice(source, full_start, full_end):
    if source.count(full_start) != 1:
        raise ValueError(f"Nonunique source anchor: {full_start}")
    start = source.index(full_start)
    end = source.index(full_end, start + len(full_start))
    return source[start:end].rstrip()


def stage_model():
    """Rebuild only the Model class in memory, with conditional stage exits."""
    module = official.model
    source = Path(module.__file__).read_text()
    class_text = source_slice(source, "class Model(hk.Module):", "\n  @classmethod\n  def get_inference_result(")
    prefix = class_text.split("  def __call__(", 1)[0]
    sections = {
        "trunk": source_slice(class_text, "    embedding_module =", "    samples = self._sample_diffusion("),
        "diffusion": source_slice(class_text, "    samples = self._sample_diffusion(", "    # Compute dist_error_fn"),
        "confidence": source_slice(class_text, "    confidence_output =", "    distogram = distogram_head.DistogramHead("),
        "distogram": source_slice(class_text, "    distogram = distogram_head.DistogramHead(", "    output = {"),
    }
    method = """
  def __call__(self, features, phase, state, embeddings=None, samples=None):
    if state is not None:
      hk.replace_rng_sequence_state(state)
    batch = feat_batch.Batch.from_data_dict(features)
    if phase == "trunk":
      key = hk.next_rng_key()
"""
    outputs = dict(trunk="embeddings", diffusion="samples",
                   confidence="confidence_output", distogram="distogram")
    for phase, block in sections.items():
        if phase != "trunk":
            method += f'    if phase == "{phase}":\n'
        method += "\n".join("  " + line if line else line for line in block.splitlines())
        method += f"\n      return {outputs[phase]}, hk.maybe_get_rng_sequence_state()\n"
    method += '    raise ValueError(f"Unknown profiling phase {phase!r}")\n'
    # All inherited official helpers, notably output extraction, stay on the class.
    next_method = source.index("\n  @classmethod\n  def get_inference_result(")
    # Version 3.0.5 puts Model last. Reject a future source layout instead of guessing.
    suffix = source[next_method:]
    if any(line.startswith(("class ", "def ")) for line in suffix.splitlines()):
        raise ValueError("Unexpected definition after the pinned Model class")
    namespace = vars(module).copy()
    exec(compile(prefix + method + suffix, str(module.__file__), "exec"), namespace)
    return namespace["Model"]


def record(name, seconds):
    print(f"AF3_RESEARCH {name} {seconds:.9f}", flush=True)


def run_inference(self, featurised_example, rng_key):
    start = time.perf_counter()
    features = jax.device_put(
        jax.tree_util.tree_map(
            jnp.asarray, official.utils.remove_invalidly_typed_feats(featurised_example)
        ),
        self._device,
    )
    jax.block_until_ready(features)
    record("features_to_device", time.perf_counter() - start)
    start = time.perf_counter()
    params = self.model_params
    record("parameter_load", time.perf_counter() - start)

    mode = os.environ["AF3_RESEARCH_MODE"]
    artifacts = Path(os.environ["AF3_RESEARCH_ARTIFACTS"])
    if mode == "baseline":
        runner = self._model
        stages = [("full", runner.func, (*runner.args, rng_key, features))]
    else:
        staged_model = stage_model()

        def fn(phase):
            @hk.transform
            def forward(batch, state, embeddings=None, samples=None):
                return staged_model(self._model_config)(batch, phase, state, embeddings, samples)

            return jax.jit(forward.apply, device=self._device)

        stages = None

    def execute(phase, program, arguments):
        start = time.perf_counter()
        lowered = program.lower(*arguments)
        record(f"{phase}.lower", time.perf_counter() - start)
        start = time.perf_counter()
        executable = lowered.compile()
        record(f"{phase}.compile_or_cache", time.perf_counter() - start)
        start = time.perf_counter()
        if phase == "full" and os.environ.get("AF3_RESEARCH_TRACE") == "window":
            import trace_windows
            result = trace_windows.run(executable, arguments, artifacts)
        else:
            result = jax.block_until_ready(executable(*arguments))
        record(f"{phase}.execute", time.perf_counter() - start)
        path = artifacts / f"{phase}.optimized-hlo.txt"
        path.write_text(executable.as_text())
        print(f"AF3_HLO {phase} {hashlib.file_digest(path.open('rb'), 'sha256').hexdigest()}", flush=True)
        return result

    if stages is not None:
        phase, program, arguments = stages[0]
        raw_result = execute(phase, program, arguments)
    else:
        embeddings, state = execute("trunk", fn("trunk"), (params, rng_key, features, None))
        samples, state = execute("diffusion", fn("diffusion"), (params, rng_key, features, state, embeddings))
        confidence, state = execute("confidence", fn("confidence"), (params, rng_key, features, state, embeddings, samples))
        distogram, _ = execute("distogram", fn("distogram"), (params, rng_key, features, state, embeddings))
        raw_result = {"diffusion_samples": samples, "distogram": distogram, **confidence}
        if self._model_config.return_embeddings:
            raw_result.update(single_embeddings=embeddings["single"], pair_embeddings=embeddings["pair"])

    start = time.perf_counter()
    result = jax.tree.map(np.asarray, raw_result)
    result = jax.tree.map(lambda x: x.astype(jnp.float32) if x.dtype == jnp.bfloat16 else x, result)
    result["__identifier__"] = params["__meta__"]["__identifier__"].tobytes()
    record("results_to_host", time.perf_counter() - start)
    return result


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify-source"]:
        print(stage_model().__name__)
    else:
        official.ModelRunner.run_inference = run_inference
        official.flags.mark_flags_as_required(["output_dir"])
        official.app.run(official.main)
