"""load_model hands its SessionOptions to ONNX Runtime: every session of a parse runs with OCR_INTRA_OP_NUM_THREADS threads instead of one thread per core, and with the CPU memory arena that the arena shrink run option needs."""

import shutil
import sys

import numpy as np
import onnxruntime as ort
import pytest
from onnxruntime import datasets

from deepdoc.vision import ocr


@pytest.fixture
def cpu_model_dir(tmp_path, monkeypatch):
    shutil.copy(datasets.get_example("sigmoid.onnx"), tmp_path / "sigmoid.onnx")
    monkeypatch.setenv("DEVICE", "cpu")
    monkeypatch.setitem(sys.modules, "torch", None)
    monkeypatch.setattr(ocr, "loaded_models", {})
    return str(tmp_path)


def test_a_cpu_session_gets_the_configured_threads(cpu_model_dir, monkeypatch):
    monkeypatch.setenv("OCR_INTRA_OP_NUM_THREADS", "3")

    session, _ = ocr.load_model(cpu_model_dir, "sigmoid")

    options = session.get_session_options()
    assert options.intra_op_num_threads == 3
    assert options.execution_mode == ort.ExecutionMode.ORT_SEQUENTIAL


def test_a_cpu_session_runs_with_the_arena_shrink_run_option(cpu_model_dir):
    session, run_options = ocr.load_model(cpu_model_dir, "sigmoid")

    (output,) = session.run(None, {"x": np.zeros((3, 4, 5), dtype=np.float32)}, run_options)

    assert np.allclose(output, 0.5)
