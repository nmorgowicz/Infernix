"""memory-16gb vision defaults: the tower in pinned RAM and the smallest image budget, unless the caller says otherwise."""

from __future__ import annotations

import pytest

from tools.convert import gemma4_build_launcher as launcher


def _vision_flags(profile: launcher.ServeProfile, *, mtp: bool = True, vision: bool = True) -> list[str]:
    return launcher.serve_groups(profile, mtp=mtp, vision=vision)[-1]


def _profile(**fields) -> launcher.ServeProfile:
    return launcher.ServeProfile(profile="memory-16gb", **fields)


def test_vision_defaults_to_pinned_tower_and_70_soft_tokens():
    flags = _vision_flags(_profile(vision=True))
    assert flags[-5:] == ["--vision", "--vision-offload", "on", "--vision-max-soft-tokens", "70"]
    assert launcher.ServeProfile(profile="memory-16gb", vision=True).prefill_chunk == "128"


@pytest.mark.parametrize("chunk", ["128", "256", "512"])
def test_default_budget_fits_every_allowed_chunk(chunk):
    profile = _profile(vision=True, prefill_chunk=chunk)
    launcher.check_serve_settings(profile)
    assert "70" in _vision_flags(profile)


def test_vision_off_emits_no_vision_flags():
    flags = _vision_flags(_profile(), vision=False)
    assert not any(flag.startswith("--vision") for flag in flags)


def test_explicit_offload_and_budget_win():
    automatic = _vision_flags(_profile(vision=True, vision_offload="auto"))
    assert "--vision-offload" not in automatic and automatic[-2:] == ["--vision-max-soft-tokens", "70"]
    flags = _vision_flags(_profile(vision=True, vision_offload="off", vision_max_soft_tokens=140, prefill_chunk="256"))
    assert flags[-5:] == ["--vision", "--vision-offload", "off", "--vision-max-soft-tokens", "140"]
    flags = _vision_flags(_profile(vision=True, vision_offload="on", vision_max_soft_tokens=280, prefill_chunk="512"))
    assert flags[-5:] == ["--vision", "--vision-offload", "on", "--vision-max-soft-tokens", "280"]


def test_explicit_budget_too_large_for_chunk_is_still_refused():
    with pytest.raises(ValueError, match="does not fit --prefill-chunk 128"):
        launcher.check_serve_settings(_profile(vision=True, vision_max_soft_tokens=140))


def test_fallback_start_keeps_the_same_vision_flags():
    profile = _profile(vision=True, allow_shared_memory=True)
    lines = launcher.launcher_lines("srv.exe", "art.ninfer", profile, mtp=True, vision=True)
    starts = [line for line in lines if "--vision" in line]
    assert len(starts) >= 2  # resident MTP start, then the non-MTP fallback(s)
    assert all("--vision-offload on" in line and "--vision-max-soft-tokens 70" in line for line in starts)


def test_other_profiles_are_unchanged():
    for name in ("default", "q5-quality", "cm2-24gb"):
        flags = _vision_flags(launcher.ServeProfile(profile=name, vision=True))
        assert "--vision-offload" not in flags and "--vision-max-soft-tokens" not in flags
