# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The skinny fp16 GEMM runs by default on sm_61 and via opt-in on sm_60."""

import pytest
import torch

from vllm.model_executor.kernels.linear import pascal_skinny_gemm as skinny
from vllm.model_executor.layers import utils
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(not current_platform.is_cuda(), reason="CUDA dispatch")


def _is_sm60() -> bool:
    return tuple(torch.cuda.get_device_capability())[:2] == (6, 0)


def _is_sm61() -> bool:
    return tuple(torch.cuda.get_device_capability())[:2] == (6, 1)


def _is_pascal() -> bool:
    return _is_sm60() or _is_sm61()


@pytest.mark.parametrize("env", [None, "0", "1"])
def test_dispatch(monkeypatch, env):
    if env is None:
        monkeypatch.delenv(skinny.SKINNY_GEMM_ENV, raising=False)
    else:
        monkeypatch.setenv(skinny.SKINNY_GEMM_ENV, env)
    got = utils.dispatch_unquantized_gemm()
    want_skinny = (_is_sm61() and env != "0") or (_is_sm60() and env == "1")
    assert (got is skinny.pascal_unquantized_gemm) is want_skinny


@pytest.mark.skipif(
    not current_platform.is_cuda() or not _is_pascal(),
    reason="Pascal (sm_60/sm_61) kernel",
)
@pytest.mark.parametrize("m", [1, 2, 7, 16, 17])
def test_matches_fp64_reference(m):
    torch.manual_seed(m)
    k, n = 512, 1000
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    w = (torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.05).contiguous()
    b = torch.randn(n, device="cuda", dtype=torch.float16)
    got = skinny.pascal_unquantized_gemm(None, x, w, b).double()
    ref = x.double() @ w.double().T + b.double()
    lin = torch.nn.functional.linear(x, w, b).double()
    # no worse than cuBLAS against fp64, plus one fp16 ulp of slack
    assert (got - ref).abs().max() <= (
        lin - ref
    ).abs().max() + 2.0**-10 * ref.abs().max()
