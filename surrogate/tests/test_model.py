import pytest
import torch

from surrogate.model import UNet, UNetConfig, parameter_count

SMALL = UNetConfig(base_channels=8, channel_multipliers=(1, 2, 4), blocks_per_level=1,
                   condition_dim=16)


@pytest.mark.parametrize("shape", [(16, 64), (13, 50)])  # divisible and not
def test_output_shape_and_hard_no_slip(shape):
    torch.manual_seed(0)
    model = UNet(SMALL)
    inputs = torch.randn(2, 4, *shape)
    mask = torch.ones(2, *shape)
    mask[:, 5:9, 10:20] = 0.0
    out = model(inputs, torch.randn(2, 1), mask)
    assert out.shape == (2, 3, *shape)
    assert torch.all(out[:, :2, 5:9, 10:20] == 0)
    assert out[:, 2, 5:9, 10:20].abs().sum() > 0  # pressure is not masked


def test_reynolds_conditioning_changes_the_output():
    torch.manual_seed(0)
    model = UNet(SMALL)
    # FiLM starts at the identity; perturb it so the condition matters.
    for module in model.modules():
        if hasattr(module, "film"):
            torch.nn.init.normal_(module.film.weight, std=0.1)
    inputs, mask = torch.randn(1, 4, 16, 64), torch.ones(1, 16, 64)
    a = model(inputs, torch.tensor([[0.0]]), mask)
    b = model(inputs, torch.tensor([[1.0]]), mask)
    assert not torch.allclose(a, b)


def test_production_configuration():
    model = UNet(UNetConfig())
    assert model.config.levels == 5
    # 1024 x 192 is divisible by 2^4: no padding needed at production size.
    assert 1024 % 16 == 0 and 192 % 16 == 0
    assert 1e6 < parameter_count(model) < 3e7


def test_gradients_flow_to_all_parameters():
    torch.manual_seed(0)
    model = UNet(SMALL)
    for module in model.modules():
        if hasattr(module, "film"):
            torch.nn.init.normal_(module.film.weight, std=0.1)
    out = model(torch.randn(2, 4, 16, 64), torch.randn(2, 1), torch.ones(2, 16, 64))
    out.square().mean().backward()
    missing = [n for n, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum()]
    assert missing == []


def test_activation_checkpointing_gives_identical_results():
    import dataclasses
    torch.manual_seed(0)
    plain = UNet(SMALL)
    for module in plain.modules():
        if hasattr(module, "film"):
            torch.nn.init.normal_(module.film.weight, std=0.1)
    checkpointed = UNet(dataclasses.replace(SMALL, checkpoint_levels=2))
    checkpointed.load_state_dict(plain.state_dict())
    inputs, reynolds = torch.randn(2, 4, 16, 64), torch.randn(2, 1)
    mask = torch.ones(2, 16, 64)
    outputs = []
    for model in (plain, checkpointed):
        model.train()
        out = model(inputs, reynolds, mask)
        out.square().mean().backward()
        outputs.append((out.detach(), {n: p.grad.clone() for n, p in model.named_parameters()}))
    assert torch.allclose(outputs[0][0], outputs[1][0], atol=1e-6)
    for name, grad in outputs[0][1].items():
        assert torch.allclose(grad, outputs[1][1][name], atol=1e-5), name


def test_transition_normalisation_stops_compounding_stream_growth():
    # Regression: in the first M4 run, small coordinated weight changes grew
    # the residual stream ~100x until fp16 overflowed (65504). Scaling all
    # skip and sampling convolutions by 4 shows the compounding: without the
    # transition norms the peak grows by orders of magnitude, with them only
    # by about the gain itself.
    import dataclasses
    base = UNetConfig(base_channels=8, channel_multipliers=(1, 2, 4, 8),
                      blocks_per_level=2, condition_dim=8)

    def peak(normalise, gain):
        torch.manual_seed(0)
        model = UNet(dataclasses.replace(base, normalise_transitions=normalise)).eval()
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name.endswith("skip.weight") or (
                        name.startswith(("upsample", "downsample")) and name.endswith("weight")):
                    p.mul_(gain)
        peaks = []
        for name, module in model.named_modules():
            if name.startswith(("up.", "upsample", "downsample")) and name.count(".") <= 1:
                module.register_forward_hook(
                    lambda m, i, o: peaks.append(o.abs().max().item()))
        with torch.no_grad():
            model(torch.randn(1, 4, 32, 64), torch.zeros(1, 1), torch.ones(1, 32, 64))
        return max(peaks)

    growth_without = peak(False, 4.0) / peak(False, 1.0)
    growth_with = peak(True, 4.0) / peak(True, 1.0)
    assert growth_without > 1000
    assert growth_with < 2 * 4.0  # about the gain itself


def test_architecture_of_the_first_run_is_still_available():
    import dataclasses
    old = UNet(dataclasses.replace(SMALL, normalise_transitions=False))
    new = UNet(SMALL)
    assert not any("norms" in name for name, _ in old.named_parameters())
    assert any("norms" in name for name, _ in new.named_parameters())
