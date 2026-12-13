# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Capability predicates for Pascal (sm_60 and sm_61), CPU only."""

from typing import NamedTuple

import pytest
import torch

from vllm.utils import pascal_capability as pc


class _Cap(NamedTuple):
    major: int
    minor: int


def _cap(major: int, minor: int) -> _Cap:
    return _Cap(major=major, minor=minor)


@pytest.fixture
def fake_gpu(monkeypatch):
    def set_caps(caps: list[tuple[int, int]], current: int = 0, is_cuda: bool = True):
        from vllm.platforms import current_platform

        monkeypatch.setattr(current_platform, "is_cuda", lambda: is_cuda)
        monkeypatch.setattr(current_platform, "is_cuda_alike", lambda: is_cuda)
        monkeypatch.setattr(current_platform, "device_count", lambda: len(caps))
        monkeypatch.setattr(
            current_platform,
            "get_device_capability",
            lambda i=0: _cap(*caps[i]) if caps else None,
        )
        monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
        monkeypatch.setattr(
            torch.cuda,
            "get_device_capability",
            lambda dev=None: caps[current if dev is None else int(dev)],
        )

    return set_caps


@pytest.mark.parametrize(
    ("cap", "expect_pascal", "expect_sm61"),
    [
        ((6, 0), True, False),
        ((6, 1), True, True),
        ((6, 2), False, False),
        ((5, 2), False, False),
        ((7, 0), False, False),
        ((8, 6), False, False),
    ],
)
def test_is_pascal_and_sm61(fake_gpu, cap, expect_pascal, expect_sm61):
    fake_gpu([cap])
    assert pc.is_pascal() is expect_pascal
    assert pc.is_pascal(0) is expect_pascal
    assert pc.is_pascal_sm61() is expect_sm61
    assert pc.is_pascal_dp4a_family() is expect_sm61


def test_non_cuda_is_not_pascal(fake_gpu):
    fake_gpu([], is_cuda=False)
    assert pc.is_pascal() is False
    assert pc.is_pascal(0) is False
    assert pc.pascal_capability_state() == pc.NOT_PASCAL
    assert pc.pascal_target_capability() is None


def test_target_capability_and_state(fake_gpu):
    fake_gpu([(6, 0)])
    assert pc.pascal_capability_state() == pc.PASCAL
    assert pc.pascal_target_capability() == 60

    fake_gpu([(6, 1)])
    assert pc.pascal_capability_state() == pc.PASCAL
    assert pc.pascal_target_capability() == 61

    fake_gpu([(8, 6)])
    assert pc.pascal_capability_state() == pc.NOT_PASCAL
    assert pc.pascal_target_capability() is None


def test_target_capability_mixed_host_without_current_device(fake_gpu, monkeypatch):
    fake_gpu([(6, 0), (6, 1)])

    def no_ctx():
        raise RuntimeError("no cuda context")

    monkeypatch.setattr(torch.cuda, "current_device", no_ctx)
    assert pc.pascal_capability_state() == pc.PASCAL
    assert pc.pascal_target_capability() == 61


def test_pascal_opt_in_and_default_on(fake_gpu, monkeypatch):
    var = "PASCAL_TEST_FLAG"
    monkeypatch.delenv(var, raising=False)

    fake_gpu([(6, 0)])
    assert pc.pascal_opt_in(var) is False
    assert pc.pascal_default_on(var) is False
    monkeypatch.setenv(var, "1")
    assert pc.pascal_opt_in(var) is True
    assert pc.pascal_default_on(var) is True
    monkeypatch.setenv(var, "0")
    assert pc.pascal_default_on(var) is False

    monkeypatch.delenv(var, raising=False)
    fake_gpu([(6, 1)])
    assert pc.pascal_default_on(var) is True
    monkeypatch.setenv(var, "0")
    assert pc.pascal_default_on(var) is False

    fake_gpu([(8, 6)])
    monkeypatch.setenv(var, "1")
    assert pc.pascal_opt_in(var) is False
    assert pc.pascal_default_on(var) is False


def test_require_pascal_for_opt_in():
    pc.require_pascal_for_opt_in("PASCAL_TEST", "simt", (6, 0))
    pc.require_pascal_for_opt_in("PASCAL_TEST", "simt", (6, 1))
    with pytest.raises(ValueError, match="6.0 or 6.1"):
        pc.require_pascal_for_opt_in("PASCAL_TEST", "simt", (7, 0))
    with pytest.raises(ValueError, match="unknown"):
        pc.require_pascal_for_opt_in("PASCAL_TEST", "simt", None)
