import json

import pytest
import torch

from surrogate.evaluate import evaluate
from surrogate.train import TrainConfig, load_config, train

TINY_MODEL = {"base_channels": 8, "channel_multipliers": [1, 2], "blocks_per_level": 1,
              "condition_dim": 8}


def tiny_config(shards, run, **overrides):
    data = {"data": str(shards), "run": str(run), "validation_split": "test",
            "epochs": 3, "batch_size": 2, "learning_rate": 3e-3, "warmup_steps": 2,
            "num_workers": 0, "flip": True, "model": TINY_MODEL, "device": "cpu"}
    data.update(overrides)
    return TrainConfig.from_dict(data)


def test_training_reduces_the_loss_and_writes_the_run(shards, tmp_path):
    torch.set_num_threads(2)
    config = tiny_config(shards, tmp_path / "run", epochs=12, learning_rate=1e-2)
    run = train(config, log=lambda m: None)
    rows = [json.loads(line) for line in (run / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in rows] == list(range(12))
    assert rows[-1]["train"]["loss"] < 0.6 * rows[0]["train"]["loss"]
    for name in ("config.yaml", "normalisation.json", "loss.png",
                 "checkpoints/last.pt", "checkpoints/best.pt"):
        assert (run / name).exists(), name
    # The saved config reproduces the settings.
    assert load_config(run / "config.yaml").as_dict() == config.as_dict()


def test_gradient_accumulation_matches_a_larger_batch(shards, tmp_path):
    torch.set_num_threads(1)
    one = train(tiny_config(shards, tmp_path / "b2", epochs=2, batch_size=2),
                log=lambda m: None)
    two = train(tiny_config(shards, tmp_path / "b1x2", epochs=2, batch_size=1,
                            accumulation_steps=2), log=lambda m: None)
    a = torch.load(one / "checkpoints/last.pt")["model"]
    b = torch.load(two / "checkpoints/last.pt")["model"]
    # The gradients are mathematically equal; only the float summation order
    # differs. AdamW turns that rounding noise into updates of order lr for
    # biases with gradients near zero (in float64 the difference is ~1e-11),
    # so compare the weights.
    assert all(torch.allclose(a[k], b[k], atol=1e-5) for k in a if not k.endswith(".bias"))


def test_partial_accumulation_at_epoch_end_is_not_dropped(shards, tmp_path):
    # 8 samples, batch 1, accumulation 3: steps after batches 3, 6 and 8.
    run = train(tiny_config(shards, tmp_path / "run", epochs=2, batch_size=1,
                            accumulation_steps=3, warmup_steps=1), log=lambda m: None)
    state = torch.load(run / "checkpoints/last.pt")
    assert state["optimizer"]["state"][0]["step"].item() == 2 * 3
    assert state["scheduler"]["last_epoch"] == 2 * 3


class Stop(Exception):
    pass


@pytest.mark.parametrize("workers", [0, 2])
def test_resume_matches_an_uninterrupted_run(shards, tmp_path, workers):
    torch.set_num_threads(1)
    full = train(tiny_config(shards, tmp_path / "full", epochs=3, num_workers=workers),
                 log=lambda m: None)

    def stop_after_first_epoch(message):
        if message.startswith("epoch 0"):
            raise Stop  # the checkpoint of epoch 0 is already written

    part = tmp_path / "part"
    with pytest.raises(Stop):
        train(tiny_config(shards, part, epochs=3, num_workers=workers),
              log=stop_after_first_epoch)
    with open(part / "log.jsonl", "a") as handle:
        handle.write('{"epoch": 1, "tra')  # a line cut off by a crash
    train(tiny_config(shards, part, epochs=3, num_workers=workers), resume=True,
          log=lambda m: None)
    a = torch.load(full / "checkpoints/last.pt")
    b = torch.load(part / "checkpoints/last.pt")
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    state_a, state_b = a["optimizer"]["state"], b["optimizer"]["state"]
    assert all(torch.equal(state_a[i][k], state_b[i][k])
               for i in state_a for k in state_a[i])
    assert a["scheduler"]["last_epoch"] == b["scheduler"]["last_epoch"]
    rows = [json.loads(r)["epoch"] for r in (part / "log.jsonl").read_text().splitlines()]
    assert rows == [0, 1, 2]


def test_resume_refuses_a_changed_schedule(shards, tmp_path):
    train(tiny_config(shards, tmp_path / "run", epochs=2), log=lambda m: None)
    with pytest.raises(ValueError):
        train(tiny_config(shards, tmp_path / "run", epochs=3), resume=True,
              log=lambda m: None)


def test_resume_without_checkpoint_is_an_error(shards, tmp_path):
    with pytest.raises(FileNotFoundError):
        train(tiny_config(shards, tmp_path / "run"), resume=True, log=lambda m: None)


def test_shuffle_order_survives_resume_with_persistent_workers(shards):
    # Persistent workers draw the loader's seeds at different times in a
    # resumed process; the epoch sampler must not depend on that.
    from surrogate.data import ShardDataset, compute_normalisation
    from surrogate.train import make_loader
    norm = compute_normalisation(shards)
    data = ShardDataset(shards, "train", norm, flip=True)
    config = tiny_config(shards, "unused", batch_size=2, num_workers=2)

    def order(loader, epoch):
        loader.sampler.epoch = epoch
        return [i for batch in loader for i in batch["index"].tolist()]

    persistent = make_loader(data, config, torch.device("cpu"), True, seed=0)
    uninterrupted = [order(persistent, epoch) for epoch in range(2)]
    resumed = make_loader(data, config, torch.device("cpu"), True, seed=0)
    assert order(resumed, 1) == uninterrupted[1]
    assert uninterrupted[0] != uninterrupted[1]


def test_refuses_to_overwrite_a_run(shards, tmp_path):
    config = tiny_config(shards, tmp_path / "run", epochs=1)
    train(config, log=lambda m: None)
    with pytest.raises(FileExistsError):
        train(config, log=lambda m: None)


def test_evaluate_writes_report(shards, tmp_path):
    run = train(tiny_config(shards, tmp_path / "run", epochs=2), log=lambda m: None)
    results = evaluate(run, splits=("test", "unlabelled"), device="cpu")
    assert list(results) == ["test"]  # unlabelled has no fields
    row = results["test"][0]
    assert {"velocity_l2", "pressure_l2", "drag_error", "reynolds"} <= set(row)
    text = (run / "EVALUATION.md").read_text()
    assert "M4 exit criteria" in text and "| velocity_l2 |" in text
