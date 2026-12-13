# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pascal JIT build directory key: Python and C++ ABI are part of it (CPU)."""

import sys
import sysconfig

import pytest
import torch

from vllm.utils import pascal_jit as J


@pytest.fixture
def src(tmp_path, monkeypatch):
    monkeypatch.setattr(J, "_cuda_toolkit_version", lambda: "12.9")
    path = tmp_path / "k.cu"
    path.write_text("__global__ void k() {}\n")
    return [str(path)]


def _key(src):
    return J.build_identity_hash("pascal_test", src, ["-O3"])


def test_key_is_stable(src):
    assert _key(src) == _key(src)


def test_key_changes_with_ext_suffix(src, monkeypatch):
    before = _key(src)
    real = sysconfig.get_config_var

    def other(name):
        return (
            ".cpython-313-x86_64-linux-gnu.so" if name == "EXT_SUFFIX" else real(name)
        )

    monkeypatch.setattr(J.sysconfig, "get_config_var", other)
    assert sysconfig.get_config_var("EXT_SUFFIX") != real("EXT_SUFFIX")
    assert _key(src) != before


def test_key_changes_with_python_and_cxx_abi(src, monkeypatch):
    before = _key(src)
    monkeypatch.setattr(
        torch._C,
        "_GLIBCXX_USE_CXX11_ABI",
        not getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True),
        raising=False,
    )
    after_abi = _key(src)
    assert after_abi != before
    monkeypatch.setattr(sys.implementation, "cache_tag", "other-311", raising=False)
    assert _key(src) != after_abi


def test_device_gencode_sm60_and_floor(monkeypatch):
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (6, 0))
    assert J.device_gencode() == "-gencode=arch=compute_60,code=sm_60"

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (6, 1))
    assert J.device_gencode() == J._PASCAL_GENCODE

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=0: (5, 2))
    with pytest.raises(ValueError, match="below 6.0"):
        J.device_gencode()
