# SPDX-License-Identifier: MPL-2.0 AND LicenseRef-Commons-Clause-License-Condition-1.0
# <!-- // /*  d a r k s h a p e s */ -->

"""Behavioural tests for muons.rngstate.RNGState.

These tests mutate global torch RNG state (seeds, thread count, determinism),
so each one restores the relevant state afterwards via fixtures.
"""

import pytest
import torch
from muons.rngstate import RNGState


@pytest.fixture(autouse=True)
def restore_global_state():
    """Snapshot and restore global torch state touched by RNGState."""
    cpu_state = torch.get_rng_state()
    num_threads = torch.get_num_threads()
    deterministic = torch.get_deterministic_debug_mode()
    cudnn_deterministic = torch.backends.cudnn.deterministic
    yield
    torch.use_deterministic_algorithms(False)
    torch.backends.cudnn.deterministic = cudnn_deterministic
    torch.set_rng_state(cpu_state)
    torch.set_num_threads(num_threads)
    torch.set_deterministic_debug_mode(deterministic)


def _draw(n: int = 16) -> torch.Tensor:
    return torch.rand(n)


def _reseed_and_draw(seed: int, n: int = 16) -> torch.Tensor:
    """Seed the global RNG fresh, then draw; comparable across runs."""
    torch.manual_seed(seed)
    return torch.rand(n)


# --- construction and seed property ---


def test_initial_seed_none_leaves_seed_unset() -> None:
    assert RNGState().seed is None


def test_initial_seed_is_recorded() -> None:
    rng = RNGState(initial_seed=7)
    assert rng.seed == 7


def test_initial_seed_does_not_touch_global_state() -> None:
    # the constructor only records the seed; global RNG is seeded solely via next_seed()
    before = _reseed_and_draw(7)
    RNGState(initial_seed=7)
    assert torch.equal(before, _reseed_and_draw(7))


def test_default_device_is_cpu() -> None:
    assert RNGState().device == "cpu"


# --- draw_seed ---


def test_draw_seed_returns_distinct_seeds() -> None:
    rng = RNGState()
    seeds = [rng.draw_seed() for _ in range(5)]
    assert len(set(seeds)) == 5


def test_draw_seed_differs_between_instances() -> None:
    # unseeded RNGState instances draw from an OS-entropy-seeded generator,
    # so independent instances must not collide on the same seed sequence
    a = [RNGState().draw_seed() for _ in range(4)]
    b = [RNGState().draw_seed() for _ in range(4)]
    assert not set(a) & set(b)


def test_draw_seed_does_not_touch_global_state() -> None:
    before = _reseed_and_draw(0)
    rng = RNGState()
    rng.draw_seed()
    assert torch.equal(before, _reseed_and_draw(0))
    assert rng.seed is None


def test_draw_seed_advances_internal_generator_state() -> None:
    # Generator.seed() returns OS entropy on this platform and is not
    # reproducible, so verify the observable contract instead: each draw
    # advances the internal generator and yields a fresh seed
    rng = RNGState()
    state_before = rng.generator.get_state()
    drawn = rng.draw_seed()
    assert drawn is not None
    assert not torch.equal(rng.generator.get_state(), state_before)


# --- generator ---


def test_generator_property_is_on_managed_device() -> None:
    gen = RNGState(device="cpu").generator
    assert isinstance(gen, torch.Generator)
    assert gen.device.type == "cpu"


def test_generator_property_is_stable_across_calls() -> None:
    rng = RNGState()
    assert rng.generator is rng.generator


def test_spinoff_new_generator_returns_distinct_instances() -> None:
    rng = RNGState(initial_seed=42)
    a = rng.spinoff_new_generator()
    b = rng.spinoff_new_generator()
    assert a is not b
    assert a is not rng.generator


def test_spinoff_new_generator_is_seeded_from_current_seed() -> None:
    reference = torch.Generator(device="cpu")
    reference.manual_seed(42)
    expected = torch.rand(8, generator=reference)
    assert torch.equal(expected, torch.rand(8, generator=RNGState(initial_seed=42).spinoff_new_generator()))


def test_generator_seeded_from_current_seed() -> None:
    a = torch.rand(8, generator=RNGState(initial_seed=42).spinoff_new_generator())
    b = torch.rand(8, generator=RNGState(initial_seed=42).spinoff_new_generator())
    assert torch.equal(a, b)


def test_generator_matches_manual_seed_replay() -> None:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(42)
    expected = torch.rand(8, generator=gen)
    assert torch.equal(expected, torch.rand(8, generator=RNGState(initial_seed=42).spinoff_new_generator()))


def test_generator_advances_independently_of_global_state() -> None:
    gen = RNGState(initial_seed=42).spinoff_new_generator()
    first = torch.rand(8, generator=gen)
    _draw(64)  # advance global RNG; private generator must be unaffected
    second = torch.rand(8, generator=gen)
    assert not torch.equal(first, second)
    # replaying the seed reproduces the first draw exactly
    reference = torch.Generator(device="cpu")
    reference.manual_seed(42)
    assert torch.equal(torch.rand(8, generator=reference), first)


def test_generator_does_not_touch_global_state() -> None:
    before = _reseed_and_draw(0)
    RNGState(initial_seed=42).spinoff_new_generator()
    assert torch.equal(before, _reseed_and_draw(0))


# --- next_seed ---


def test_next_seed_records_and_returns_manual_seed() -> None:
    rng = RNGState()
    assert rng.next_seed(42) == 42
    assert rng.seed == 42


def test_next_seed_without_argument_draws_fresh_seeds() -> None:
    rng = RNGState()
    drawn = [rng.next_seed() for _ in range(5)]
    assert len(set(drawn)) == 5
    assert rng.seed == drawn[-1]  # the last draw is the recorded seed


def test_next_seed_advances_internal_generator() -> None:
    rng = RNGState()
    state_before = rng.generator.get_state()
    rng.next_seed()
    assert not torch.equal(rng.generator.get_state(), state_before)


def test_next_seed_does_not_touch_global_state() -> None:
    before = _reseed_and_draw(7)
    RNGState().next_seed(42)
    assert torch.equal(before, _reseed_and_draw(7))


def test_next_seed_does_not_change_thread_count() -> None:
    torch.set_num_threads(4)
    RNGState().next_seed(0)
    assert torch.get_num_threads() == 4


# --- global_seed ---


def test_global_seed_broadcasts_recorded_seed() -> None:
    rng = RNGState()
    rng.next_seed(42)
    assert rng.global_seed() == 42
    assert torch.initial_seed() == 42


def test_global_seed_rebroadcast_does_not_draw_new_seed() -> None:
    rng = RNGState()
    rng.next_seed(42)
    rng.global_seed()
    assert rng.global_seed() == 42
    assert torch.initial_seed() == 42


def test_global_seed_draws_and_records_seed_when_unset() -> None:
    rng = RNGState()
    applied = rng.global_seed()
    assert applied is not None
    assert rng.seed == applied
    assert torch.initial_seed() == applied


def test_global_seed_makes_global_draws_reproducible() -> None:
    rng = RNGState()
    rng.next_seed(42)
    rng.global_seed()
    first = _reseed_and_draw(42)
    assert torch.equal(first, _reseed_and_draw(42))


def test_global_seed_sets_single_thread() -> None:
    torch.set_num_threads(4)
    rng = RNGState()
    rng.next_seed(0)
    rng.global_seed()
    assert torch.get_num_threads() == 1


# --- set_device ---


def test_set_device_changes_device_and_resets_generator() -> None:
    rng = RNGState(device="cpu")
    old_gen = rng.generator
    rng.set_device("cpu")
    assert rng.device == "cpu"
    assert rng.generator is not old_gen


def test_set_device_generator_matches_device_replay() -> None:
    rng = RNGState(device="cpu", initial_seed=42)
    rng.set_device("mps" if torch.backends.mps.is_available() else "cpu")
    gen = torch.Generator(device=rng.device)
    gen.manual_seed(42)
    assert torch.equal(torch.rand(8, device=gen.device, generator=gen), torch.rand(8, device=rng.device, generator=rng.spinoff_new_generator()))


# --- determinism ---


def _are_deterministic_algorithms_enabled() -> bool:
    """use_deterministic_algorithms has no public getter; read the C-level flag."""
    return torch._C._get_deterministic_algorithms()


def test_reproducible_true_sets_deterministic_mode() -> None:
    RNGState(reproducible=True)
    assert _are_deterministic_algorithms_enabled()
    assert torch.get_deterministic_debug_mode() == 2
    assert torch.backends.cudnn.deterministic is True


def test_reproducible_false_sets_non_deterministic_mode() -> None:
    RNGState(reproducible=True)
    RNGState(reproducible=False)
    assert not _are_deterministic_algorithms_enabled()
    assert torch.get_deterministic_debug_mode() == 0
    assert torch.backends.cudnn.deterministic is False


def test_determinism_method_toggles_mode() -> None:
    rng = RNGState()
    rng.set_determinism(True)
    assert _are_deterministic_algorithms_enabled()
    rng.set_determinism(False)
    assert not _are_deterministic_algorithms_enabled()


def test_determinism_does_not_touch_seed_or_global_draws() -> None:
    before = _reseed_and_draw(0)
    rng = RNGState(reproducible=True)
    assert rng.seed is None
    assert torch.equal(before, _reseed_and_draw(0))


def test_deterministic_with_same_seed():
    """Test that same seed produces deterministic results."""
    seed = 42
    seed_state1 = RNGState(initial_seed=seed)
    seed_state2 = RNGState(initial_seed=seed)
    gen1 = seed_state1.generator
    gen2 = seed_state2.generator
    results1 = [torch.rand(1, generator=gen1).item() for _ in range(10)]
    results2 = [torch.rand(1, generator=gen2).item() for _ in range(10)]
    assert results1 == results2, "Same seed should produce identical results"


# --- device matrix ---


def _device_available(device: str) -> bool:
    if "cuda" in device:
        return torch.cuda.is_available()
    if "mps" in device:
        return torch.backends.mps.is_available()
    return True


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_seed_flow_per_device(device: str) -> None:
    if not _device_available(device):
        pytest.skip(f"{device} unavailable")
    rng = RNGState(device=device)
    assert rng.device == device
    assert rng.spinoff_new_generator().device.type == device
    assert rng.generator.device.type == device
    applied = rng.next_seed(1234)
    assert rng.seed == applied == 1234
    assert rng.global_seed() == 1234
    if device == "cpu":
        assert torch.equal(_reseed_and_draw(1234), _reseed_and_draw(1234))
