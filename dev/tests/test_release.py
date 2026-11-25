"""Small functional checks; no pretrained models or datasets are downloaded."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
import yaml
from compressor.compressor_v2 import CannyParams, patch_mask_top_fraction, select_edges
from finetune.config import load_config
from scripts.summarize_table import collect


@pytest.mark.parametrize(
    ("dataset", "resolution"),
    [("MetaSPS", [2, 480, 960]), ("SPMCS", [2, 320, 640])],
)
def test_benchmark_uses_paper_tiles(dataset, resolution):
    config = subprocess.check_output(
        [
            sys.executable,
            "scripts/validate_benchmarks.py",
            "--datasets",
            dataset,
            "--model",
            "unused",
            "--check",
        ],
        text=True,
    )
    assert yaml.safe_load(config)["train_resolution"] == resolution


def test_patch_selection_preserves_high_error_regions():
    weights = np.arange(20).reshape(4, 5)
    mask = patch_mask_top_fraction(weights, 0.25)
    assert mask.sum() == 5
    assert np.array_equal(np.flatnonzero(mask), np.arange(15, 20))
    with pytest.raises(ValueError):
        patch_mask_top_fraction(weights, 0)


def test_edges_keep_full_extent_with_padding():
    hq = np.zeros((41, 63, 3), np.uint8)
    hq[8:32, 12:50] = 255
    lq = np.zeros((11, 16, 3), np.uint8)
    output = select_edges(
        hq, lq, top_fraction=1, patch_align_mode="pad", canny_params=CannyParams()
    )
    assert output.shape == (41, 63)
    assert set(np.unique(output)) == {0, 255}
    assert np.count_nonzero(output) > 0


def test_camera_ready_schedule_and_strict_metadata():
    stage1 = load_config("configs/stage1.yaml")
    stage2 = load_config("configs/stage2.yaml")
    assert stage1.train_steps == 7500 and stage2.train_steps == 1000
    assert stage1.video_resolution_switch_steps == [0, 5000]
    assert stage1.canny_sigma == 1.4
    launcher = yaml.safe_load(Path("configs/accelerate.yaml").read_text())
    assert "deepspeed_config_file" in launcher["deepspeed_config"]
    assert "mixed_precision" not in launcher
    assert stage1.mixed_precision == stage2.mixed_precision == "fp16"
    with pytest.raises(ValueError, match="decoded-edge manifest"):
        load_config("configs/validation.yaml", ["compress_rate=0"])
    with pytest.raises(ValueError):
        load_config("configs/stage1.yaml", ["num_workers=4"])


def test_summary_rejects_mismatched_clip_sets(tmp_path):
    paths = []
    for method, clip in [("DOVE-5B", "a"), ("MetaVSR-2B", "b")]:
        path = tmp_path / f"{method}.json"
        path.write_text(
            json.dumps(
                {
                    "dataset": "UDM10",
                    "method": method,
                    "protocol": "pyiqa-default-rgb-input-clip-mean-v1",
                    "num_clips": 1,
                    "metrics": dict.fromkeys(
                        ["psnr", "ssim", "lpips", "dists", "clipiqa"], 1.0
                    ),
                    "per_clip": [{"clip": clip}],
                }
            )
        )
        paths.append(path)
    with pytest.raises(ValueError, match="different clips"):
        collect(paths, allow_partial=True)
    with pytest.raises(ValueError, match="requires 10 clips"):
        collect(paths[:1])
    record = json.loads(paths[0].read_text())
    record["num_clips"] = 2
    paths[0].write_text(json.dumps(record))
    with pytest.raises(ValueError, match="one per-clip entry"):
        collect(paths[:1], allow_partial=True)


def tiny_trainer(stage, image_ratio=0):
    from diffusers import CogVideoXDPMScheduler
    from finetune.models.dove.custom_autoencoder_kl_cogvideox import (
        CustomAutoencoderKLCogVideoX,
    )
    from finetune.models.dove.custom_transformer_3d import (
        CustomCogVideoXTransformer3DModel,
    )
    from finetune.models.dove.stage1 import MetaVSRStage1Trainer
    from finetune.models.dove.stage2 import MetaVSRStage2Trainer

    torch.set_num_threads(2)
    torch.manual_seed(42)
    vae = CustomAutoencoderKLCogVideoX(
        down_block_types=("CogVideoXDownBlock3D",) * 2,
        up_block_types=("CogVideoXUpBlock3D",) * 2,
        block_out_channels=(32, 32),
        latent_channels=4,
        layers_per_block=1,
        norm_num_groups=8,
        temporal_compression_ratio=2,
        sample_height=16,
        sample_width=16,
    ).requires_grad_(False)
    transformer = CustomCogVideoXTransformer3DModel(
        num_attention_heads=2,
        attention_head_dim=16,
        in_channels=4,
        out_channels=4,
        time_embed_dim=32,
        text_embed_dim=16,
        num_layers=1,
        sample_width=8,
        sample_height=8,
        sample_frames=5,
        patch_size=2,
        temporal_compression_ratio=2,
        max_text_seq_length=8,
    )
    cls = MetaVSRStage1Trainer if stage == 1 else MetaVSRStage2Trainer
    trainer = cls.__new__(cls)
    trainer.args = SimpleNamespace(
        image_ratio=image_ratio, sr_noise_step=399, dists_weight=0, frame_diff_weight=1
    )
    trainer.accelerator = SimpleNamespace(device=torch.device("cpu"))
    trainer.state = SimpleNamespace(transformer_config=transformer.config)
    trainer.components = SimpleNamespace(
        vae=vae,
        transformer=transformer,
        scheduler=CogVideoXDPMScheduler(),
        text_encoder=torch.nn.Identity(),
    )
    trainer.encode_text = lambda prompt: torch.zeros(1, 8, 16)
    return trainer


@pytest.mark.parametrize("stage", [1, 2])
@pytest.mark.parametrize("image_ratio", [0, 1])
def test_two_stage_loss_backpropagates_through_metadata(stage, image_ratio):
    trainer = tiny_trainer(stage, image_ratio)
    frames = 5 if stage == 1 else 2
    batch = {
        "hq_videos": torch.rand(1, 3, frames, 16, 16) * 2 - 1,
        "lq_videos": torch.rand(1, 3, frames, 16, 16) * 2 - 1,
        "hq_images": torch.rand(1, 3, 1, 16, 16) * 2 - 1,
        "lq_images": torch.rand(1, 3, 1, 16, 16) * 2 - 1,
        "metadata_edge": torch.rand(1, 1, frames, 16, 16) * 2 - 1,
        "metadata_edge_video": torch.rand(1, 1, frames, 16, 16) * 2 - 1,
        "metadata_edge_image": torch.rand(1, 1, 1, 16, 16) * 2 - 1,
        "prompt_embeddings": torch.zeros(1, 8, 16),
    }
    result = trainer.compute_loss(batch)
    loss = result[0] if isinstance(result, tuple) else result
    assert torch.isfinite(loss)
    loss.backward()
    grads = [
        p.grad
        for p in trainer.components.transformer.parameters()
        if p.grad is not None
    ]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum() > 0 for g in grads)
    assert all(p.grad is None for p in trainer.components.vae.parameters())


def test_metadata_changes_receiver_prediction():
    trainer = tiny_trainer(1)
    model = trainer.components.transformer.eval()
    lq = torch.randn(1, 3, 4, 8, 8)
    text = torch.randn(1, 8, 16)
    t = torch.tensor([399])
    with torch.no_grad():
        a = model(
            hidden_states=torch.stack([lq, torch.zeros_like(lq)]),
            encoder_hidden_states=text,
            timestep=t,
        ).sample
        b = model(
            hidden_states=torch.stack([lq, torch.ones_like(lq)]),
            encoder_hidden_states=text,
            timestep=t,
        ).sample
        plain = model(hidden_states=lq, encoder_hidden_states=text, timestep=t).sample
    assert a.shape == b.shape == (2, 1, 3, 4, 8, 8)
    assert plain.shape == lq.shape
    assert not torch.allclose(a[0], b[0])


@pytest.mark.parametrize("layout", ["safetensors", "zero", "nested_zero"])
def test_export_preserves_weights_and_refuses_overwrite(tmp_path, monkeypatch, layout):
    from safetensors.torch import save_file, load_file
    from scripts.export_checkpoint import export_checkpoint

    base, checkpoint, output = [tmp_path / n for n in ("base", "checkpoint", "output")]
    for folder in ("vae", "text_encoder", "tokenizer", "scheduler", "transformer"):
        (base / folder).mkdir(parents=True)
    (base / "transformer/config.json").write_text("{}")
    (base / "model_index.json").write_text("{}")
    checkpoint.mkdir()
    state = {"test.weight": torch.arange(8).float()}
    if layout == "safetensors":
        save_file(state, str(checkpoint / "model.safetensors"))
    else:
        root = checkpoint if layout == "zero" else checkpoint / "pytorch_model"
        tag = "pytorch_model" if layout == "zero" else "global_step3"
        (root / tag).mkdir(parents=True)
        (root / "latest").write_text(tag)

        def read_zero(path):
            assert Path(path) == root
            return state

        monkeypatch.setitem(
            sys.modules, "deepspeed.utils.zero_to_fp32",
            SimpleNamespace(get_fp32_state_dict_from_zero_checkpoint=read_zero),
        )
    export_checkpoint(checkpoint, base, output)
    exported = load_file(
        str(output / "transformer/diffusion_pytorch_model.safetensors")
    )
    assert torch.equal(exported["test.weight"], state["test.weight"])
    with pytest.raises(FileExistsError):
        export_checkpoint(checkpoint, base, output)


def test_real_dataset_image_and_video_degradation(tmp_path):
    import av
    from PIL import Image
    from finetune.data_modules.real_sr_dataset import RealSRDataset
    from finetune.data_modules.utils import preprocess_video_match
    from finetune.evaluation import read_frames

    np.random.seed(42)
    import random

    random.seed(42)
    image = np.random.randint(0, 256, (160, 160, 3), dtype=np.uint8)
    Image.fromarray(image).save(tmp_path / "image.png")
    with av.open(str(tmp_path / "video.mp4"), "w") as container:
        stream = container.add_stream("libx264", rate=8)
        stream.width = stream.height = 160
        stream.pix_fmt = "yuv420p"
        stream.codec_context.colorspace = 1  # BT.709, as in the MetaSPS sources
        for index in range(16):
            frame = av.VideoFrame.from_ndarray(
                np.roll(image, index, axis=1), format="rgb24"
            )
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    assert torch.equal(
        read_frames(tmp_path / "video.mp4"),
        preprocess_video_match(tmp_path / "video.mp4") / 255.0,
    )
    (tmp_path / "videos.txt").write_text("video.mp4\n")
    (tmp_path / "images.txt").write_text("image.png\n")
    args = load_config(
        "configs/stage1.yaml",
        [
            f"data_root={tmp_path}",
            f"image_data_root={tmp_path}",
            f"video_column={tmp_path / 'videos.txt'}",
            f"image_column={tmp_path / 'images.txt'}",
            "train_resolution=[5,80,80]",
            "video_resolution_schedule=null",
            "video_resolution_switch_steps=null",
            "image_resolution_schedule=null",
            "image_resolution_switch_steps=null",
        ],
    )
    trainer = SimpleNamespace(
        args=args,
        encode_video=lambda x: x,
        encode_text=lambda prompt: torch.zeros(1, 8, 16),
        accelerator=SimpleNamespace(process_index=0),
    )
    dataset = RealSRDataset(
        **args.model_dump(),
        max_num_frames=5,
        height=80,
        width=80,
        trainer=trainer,
        device=torch.device("cpu"),
    )
    sample = dataset[0]
    assert sample["hq_video"].shape == sample["lq_video"].shape == (3, 5, 80, 80)
    assert sample["hq_image"].shape == (3, 1, 80, 80)
    assert sample["metadata_edges"].shape == (1, 5, 80, 80)
    assert torch.isfinite(sample["lq_video"]).all()
    assert sample["lq_video"].min() >= -1 and sample["lq_video"].max() <= 1


@pytest.mark.parametrize("stage", [1, 2])
def test_validation_decodes_metadata_conditioned_video(stage):
    from diffusers import CogVideoXPipeline

    trainer = tiny_trainer(stage)
    pipe = CogVideoXPipeline(
        tokenizer=None,
        text_encoder=None,
        vae=trainer.components.vae,
        transformer=trainer.components.transformer,
        scheduler=trainer.components.scheduler,
    )
    video = torch.randint(0, 256, (5, 3, 16, 16)).float()
    metadata = torch.randint(0, 2, (5, 1, 16, 16)).float() * 255
    result = trainer.validation_step(
        {
            "prompt": "",
            "video_tensor": video,
            "ref_video": video,
            "ref_edges": metadata,
        },
        pipe,
    )
    assert result[0][0] == "video"
    if stage == 1:
        assert result[0][1].shape == (3, 5, 16, 16)
        assert torch.isfinite(result[0][1]).all()
    else:
        assert len(result[0][1]) == 5
        assert result[0][1][0].size == (16, 16)


def test_paper_reference_table_has_all_dataset_method_metric_keys():
    import csv
    from scripts.summarize_table import DATASETS, METHODS, METRICS

    reference = Path(__file__).parent / "fixtures" / "paper_main_table.csv"
    with reference.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    expected = {(d, m, k) for d in DATASETS for m in METHODS for k in METRICS}
    actual = {(row["dataset"], row["method"], row["metric"]) for row in rows}
    assert actual == expected
    assert len(rows) == len(expected) == 180
    values = {
        (row["dataset"], row["method"], row["metric"]): float(row["value"])
        for row in rows
    }
    assert values["UDM10", "MetaVSR-2B", "psnr"] == 28.17
    assert values["MetaSPS", "DOVE-5B", "dists"] == 0.0915
