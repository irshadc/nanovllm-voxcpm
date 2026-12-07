import torch
from torch import nn

from nanovllm_voxcpm.utils.batch_buckets import make_batch_size_buckets


def test_fine_buckets_are_off_by_default(monkeypatch):
    monkeypatch.delenv("NANOVLLM_FINE_BUCKETS", raising=False)

    assert make_batch_size_buckets(100) == (1, 2, 4, 8, 16, 32, 64, 96, 100)


def test_fine_buckets_add_sizes_between_canonical_ones(monkeypatch):
    monkeypatch.setenv("NANOVLLM_FINE_BUCKETS", "1")

    assert make_batch_size_buckets(64) == (1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64)
    assert make_batch_size_buckets(100) == (1, 2, 4, 8, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 72, 80, 88, 96, 100)
    assert make_batch_size_buckets(512)[-4:] == (320, 384, 448, 512)
    assert make_batch_size_buckets(1) == (1,)


def test_compile_diffusion_transformer_wraps_only_the_estimator(monkeypatch):
    import torch._dynamo as dynamo

    from nanovllm_voxcpm.models.voxcpm2.runner import VoxCPM2Runner

    compiled = {}

    def _fake_compile(module, **kwargs):
        compiled["module"] = module
        compiled["kwargs"] = kwargs
        return "compiled-estimator"

    monkeypatch.setattr(torch, "compile", _fake_compile)
    monkeypatch.setattr(dynamo.config, "cache_size_limit", 8)

    estimator = nn.Linear(2, 2)
    other = nn.Linear(2, 2)
    runner = VoxCPM2Runner.__new__(VoxCPM2Runner)
    runner.model = nn.Module()
    runner.model.feat_decoder = type("_CFM", (), {"estimator": estimator})()
    runner.model.other = other

    runner._compile_diffusion_transformer()

    assert compiled == {"module": estimator, "kwargs": {"dynamic": False}}
    assert runner.model.feat_decoder.estimator == "compiled-estimator"
    assert runner.model.other is other
    assert dynamo.config.cache_size_limit == 128
