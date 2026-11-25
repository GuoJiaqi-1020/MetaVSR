# Pixel-space fine-tuning adapted from DOVE (https://github.com/zhengchen1999/DOVE/blob/main/finetune/models/dove/lora_one_s2_trainer.py).
from typing import Any, Callable, Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F
from diffusers import CogVideoXDPMScheduler, CogVideoXPipeline
from finetune.models.dove.custom_autoencoder_kl_cogvideox import (
    CustomAutoencoderKLCogVideoX as AutoencoderKLCogVideoX,
)
from diffusers.models.embeddings import get_3d_rotary_pos_embed
from PIL import Image
from transformers import AutoTokenizer, T5EncoderModel
from typing_extensions import override
from finetune.schemas import Components
from finetune.trainer import Trainer
from finetune.utils import unwrap_model
from finetune.models.dove.custom_transformer_3d import (
    CustomCogVideoXTransformer3DModel as CogVideoXTransformer3DModel,
)
from ..utils import register
from torchvision import transforms
from diffusers.pipelines.cogvideo.pipeline_output import CogVideoXPipelineOutput
import random


class MetaVSRStage2Trainer(Trainer):
    UNLOAD_LIST = ["text_encoder", "vae"]

    @override
    def load_components(self) -> Components:
        components = Components()
        model_path = str(self.args.model_path)
        components.pipeline_cls = CogVideoXPipeline
        components.tokenizer = AutoTokenizer.from_pretrained(
            model_path, subfolder="tokenizer"
        )
        components.text_encoder = T5EncoderModel.from_pretrained(
            model_path, subfolder="text_encoder"
        )
        components.transformer = CogVideoXTransformer3DModel.from_pretrained(
            model_path, subfolder="transformer"
        )
        components.vae = AutoencoderKLCogVideoX.from_pretrained(
            model_path, subfolder="vae"
        )
        components.scheduler = CogVideoXDPMScheduler.from_pretrained(
            model_path, subfolder="scheduler"
        )
        return components

    @override
    def initialize_pipeline(self) -> CogVideoXPipeline:
        pipe = CogVideoXPipeline(
            tokenizer=self.components.tokenizer,
            text_encoder=self.components.text_encoder,
            vae=self.components.vae,
            transformer=unwrap_model(self.accelerator, self.components.transformer),
            scheduler=self.components.scheduler,
        )
        return pipe

    @override
    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        vae = self.components.vae
        video = video.to(vae.device, dtype=vae.dtype)
        latent_dist = vae.encode(video).latent_dist
        latent = latent_dist.sample() * vae.config.scaling_factor
        return latent

    def encode_metadata(self, ref_edges: torch.Tensor) -> torch.Tensor:
        """
        Encode per-frame metadata (Canny edges) into VAE latent space.

        Args:
            ref_edges: [B, 1, F, H, W] in [-1, 1]

        Returns:
            edge_latent: [B, C_latent, F', H', W'] scaled by vae.config.scaling_factor
        """
        vae = self.components.vae
        if ref_edges.shape[1] == 1:
            edge_rgb = ref_edges.repeat(1, 3, 1, 1, 1).to(
                device=vae.device, dtype=vae.dtype
            )
        else:
            edge_rgb = ref_edges.to(device=vae.device, dtype=vae.dtype)
        edge_latent = (
            vae.encode(edge_rgb).latent_dist.mode() * vae.config.scaling_factor
        )
        return edge_latent

    def _encode_validation_metadata_volume(
        self,
        frames: torch.Tensor,
        frame_transform: Callable[[torch.Tensor], torch.Tensor],
        pixel_dtype: torch.dtype,
        latent_dtype: torch.dtype,
        patch_size_t: Optional[int],
    ) -> torch.Tensor:
        """
        validation_step helper: [F, C, H, W] pixels in [0, 255] -> [B, F, C, H', W'] metadata latent.
        """
        x = torch.stack([frame_transform(f) for f in frames], dim=0)
        x = x.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous()
        x = x.to(device=self.accelerator.device, dtype=pixel_dtype)
        z = self.encode_metadata(x)
        if patch_size_t is not None:
            z, _ = self.pad_latent_frames_to_patch_size_t(z, patch_size_t)
        return z.permute(0, 2, 1, 3, 4).to(dtype=latent_dtype)

    def merge_metadata_with_lq_latent(
        self,
        lq_latent: torch.Tensor,
        metadata_latents: List[torch.Tensor] | torch.Tensor | None,
    ) -> torch.Tensor:
        """
        Build a multi-view hidden_states tensor for the transformer.

        Args:
            lq_latent: [B, F, C, H, W]
            metadata_latents:
                - None / []: return lq_latent unchanged (5D)
                - List[Tensor], each [B, F, C, H, W]
                - Tensor of shape [N-1, B, F, C, H, W]

        Returns:
            hidden_states for transformer:
              - [B, F, C, H, W] if no metadata
              - [N, B, F, C, H, W] where view 0 is lq_latent and the rest are metadata latents
        """
        if metadata_latents is None:
            return lq_latent
        if isinstance(metadata_latents, torch.Tensor):
            if metadata_latents.numel() == 0:
                return lq_latent
            meta = metadata_latents.to(device=lq_latent.device, dtype=lq_latent.dtype)
            return torch.cat([lq_latent.unsqueeze(0), meta], dim=0)
        if len(metadata_latents) == 0:
            return lq_latent
        latents = [lq_latent] + [
            m.to(device=lq_latent.device, dtype=lq_latent.dtype)
            for m in metadata_latents
        ]
        return torch.stack(latents, dim=0)

    @override
    def encode_text(self, prompt: str) -> torch.Tensor:
        prompt_token_ids = self.components.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.state.transformer_config.max_text_seq_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        )
        prompt_token_ids = prompt_token_ids.input_ids
        text_encoder_device = next(self.components.text_encoder.parameters()).device
        prompt_embedding = self.components.text_encoder(
            prompt_token_ids.to(text_encoder_device)
        )[0]
        return prompt_embedding

    @override
    def collate_fn(self, samples: List[Dict[str, Any]]) -> Dict[str, Any]:
        ret = {
            "encoded_hq_videos": [],
            "encoded_lq_videos": [],
            "hq_videos": [],
            "lq_videos": [],
            "lq_video_edges": [],
            "metadata_edge_video": [],
            "metadata_edge_image": [],
            "hq_images": [],
            "lq_images": [],
            "prompts": [],
            "prompt_embeddings": [],
            "video_metadatas": [],
            "encoded_video_metadatas": [],
        }
        for sample in samples:
            ret["hq_videos"].append(sample["hq_video"])
            ret["lq_videos"].append(sample["lq_video"])
            if sample.get("meta_video_edge") is not None:
                ret["metadata_edge_video"].append(sample["meta_video_edge"])
            if sample.get("meta_image_edge") is not None:
                ret["metadata_edge_image"].append(sample["meta_image_edge"])
            if sample.get("metadata_edges") is not None:
                ret["metadata_edge_video"].append(sample["metadata_edges"])
            ret["hq_images"].append(sample["hq_image"])
            ret["lq_images"].append(sample["lq_image"])
            ret["prompts"].append(sample["prompt"])
            ret["prompt_embeddings"].append(sample["prompt_embedding"])
            ret["video_metadatas"].append(sample["video_metadata"])
            if sample["encoded_hq_video"] != None:
                ret["encoded_hq_videos"].append(sample["encoded_hq_video"])
            if sample["encoded_lq_video"] != None:
                ret["encoded_lq_videos"].append(sample["encoded_lq_video"])
            if sample["encoded_video_metadata"] != None:
                ret["encoded_video_metadatas"].append(sample["encoded_video_metadata"])
        ret["hq_videos"] = torch.stack(ret["hq_videos"])
        ret["lq_videos"] = torch.stack(ret["lq_videos"])
        ret["hq_images"] = torch.stack(ret["hq_images"])
        ret["lq_images"] = torch.stack(ret["lq_images"])
        ret["prompt_embeddings"] = torch.stack(ret["prompt_embeddings"])
        if len(ret["lq_video_edges"]) > 0:
            ret["lq_video_edges"] = torch.stack(ret["lq_video_edges"])
        else:
            ret["lq_video_edges"] = None
        if len(ret["metadata_edge_video"]) > 0:
            ret["metadata_edge_video"] = torch.stack(ret["metadata_edge_video"])
        else:
            ret["metadata_edge_video"] = None
        if len(ret["metadata_edge_image"]) > 0:
            ret["metadata_edge_image"] = torch.stack(ret["metadata_edge_image"])
        else:
            ret["metadata_edge_image"] = None
        if len(ret["encoded_hq_videos"]) > 0:
            ret["encoded_hq_videos"] = torch.stack(ret["encoded_hq_videos"])
        if len(ret["encoded_lq_videos"]) > 0:
            ret["encoded_lq_videos"] = torch.stack(ret["encoded_lq_videos"])
        return ret

    @override
    def compute_loss(self, batch) -> torch.Tensor:
        is_image_batch = random.random() < self.args.image_ratio
        prompt_embedding = batch["prompt_embeddings"]
        metadata_latent_list: List[torch.Tensor] = []
        if is_image_batch:
            lq_videos = batch["lq_images"]
            hq_videos = batch["hq_images"]
        else:
            lq_videos = batch["lq_videos"]
            hq_videos = batch["hq_videos"]
        metadata_list = []
        if is_image_batch:
            edge_meta = batch.get("metadata_edge_image")
        else:
            edge_meta = batch.get("metadata_edge_video")
        if isinstance(edge_meta, torch.Tensor):
            metadata_list.append(edge_meta.to(self.accelerator.device))
        with torch.no_grad():
            self.components.vae.to(self.accelerator.device)
            latents = []
            for i in range(lq_videos.shape[2]):
                frame = lq_videos[:, :, i : i + 1, :, :]
                latent_i = self.encode_video(frame)
                latents.append(latent_i)
            lq_latent = torch.cat(latents, dim=2)
            if len(metadata_list) > 0:
                for metadata in metadata_list:
                    meta_latents = []
                    for f in range(metadata.shape[2]):
                        frame = metadata[:, :, f : f + 1, :, :]
                        metadata_latent = self.encode_metadata(
                            frame.to(self.accelerator.device)
                        )
                        meta_latents.append(metadata_latent)
                    metadata_latent_list.append(torch.cat(meta_latents, dim=2))
        hq_videos = (hq_videos * 0.5 + 0.5).clamp(0.0, 1.0)
        hq_videos = hq_videos.to(self.accelerator.device)
        patch_size_t = self.state.transformer_config.patch_size_t
        if patch_size_t is not None:
            lq_latent, ncopy = self.pad_latent_frames_to_patch_size_t(
                lq_latent, patch_size_t
            )
            if len(metadata_latent_list) > 0:
                metadata_latent_list = [
                    self.pad_latent_frames_to_patch_size_t(latent, patch_size_t)[0]
                    for latent in metadata_latent_list
                ]
            assert lq_latent.shape[2] % patch_size_t == 0
        batch_size, _, num_frames, height, width = lq_latent.shape
        _, seq_len, _ = prompt_embedding.shape
        prompt_embedding = prompt_embedding.view(batch_size, seq_len, -1).to(
            dtype=lq_latent.dtype
        )
        lq_latent = lq_latent.permute(0, 2, 1, 3, 4)
        if len(metadata_latent_list) > 0:
            metadata_latent_list = [
                latent.permute(0, 2, 1, 3, 4) for latent in metadata_latent_list
            ]
        timesteps = torch.full(
            (batch_size,),
            fill_value=self.args.sr_noise_step,
            dtype=torch.long,
            device=self.accelerator.device,
        )
        vae_scale_factor_spatial = 2 ** (
            len(self.components.vae.config.block_out_channels) - 1
        )
        transformer_config = self.state.transformer_config
        rotary_emb = (
            self.prepare_rotary_positional_embeddings(
                height=height * vae_scale_factor_spatial,
                width=width * vae_scale_factor_spatial,
                num_frames=num_frames,
                transformer_config=transformer_config,
                vae_scale_factor_spatial=vae_scale_factor_spatial,
                device=self.accelerator.device,
            )
            if transformer_config.use_rotary_positional_embeddings
            else None
        )
        position_delta = None
        predicted_noise = self.components.transformer(
            hidden_states=self.merge_metadata_with_lq_latent(
                lq_latent, metadata_latent_list
            ),
            encoder_hidden_states=prompt_embedding,
            timestep=timesteps,
            image_rotary_emb=rotary_emb,
            position_delta=position_delta,
            return_dict=False,
        )[0]
        if isinstance(predicted_noise, torch.Tensor) and predicted_noise.dim() == 6:
            predicted_noise = predicted_noise[0]
        latent_pred = self.components.scheduler.get_velocity(
            predicted_noise, lq_latent, timesteps
        )
        if patch_size_t is not None and ncopy > 0:
            latent_pred = latent_pred[:, ncopy:, :, :, :]
        latent_pred = latent_pred.permute(0, 2, 1, 3, 4)
        latent_pred = 1 / self.components.vae.config.scaling_factor * latent_pred
        decoded_frames = []
        for i in range(latent_pred.shape[2]):
            latent_frame = latent_pred[:, :, i : i + 1, :, :]
            latent_frame = latent_frame.to(
                device=self.components.vae.device, dtype=self.components.vae.dtype
            )
            frame_decoded = self.components.vae.decode(latent_frame).sample
            decoded_frames.append(frame_decoded)
        video_generate = torch.cat(decoded_frames, dim=2)
        video_generate = (video_generate * 0.5 + 0.5).clamp(0.0, 1.0)
        loss_dict = {}
        mse_loss = F.mse_loss(
            video_generate.float(), hq_videos.float(), reduction="mean"
        )
        perceptual_loss = video_generate.new_zeros(())
        for f in range(video_generate.shape[2]):
            pred_frame = video_generate[:, :, f, :, :].to(
                dtype=torch.float32, device=self.accelerator.device
            )
            gt_frame = hq_videos[:, :, f, :, :].to(
                dtype=torch.float32, device=self.accelerator.device
            )
            if self.args.dists_weight > 0:
                dists_loss = self.dists_loss(pred_frame, gt_frame)
                perceptual_loss = perceptual_loss + dists_loss
        if self.args.dists_weight > 0:
            perceptual_loss = perceptual_loss / video_generate.shape[2]
            perceptual_loss = perceptual_loss * self.args.dists_weight
        if video_generate.shape[2] > 1:
            video_generate = video_generate.to(
                dtype=torch.float32, device=self.accelerator.device
            )
            hq_videos = hq_videos.to(
                dtype=torch.float32, device=self.accelerator.device
            )
            diff_gen = video_generate[:, :, 1:, :, :] - video_generate[:, :, :-1, :, :]
            diff_gt = hq_videos[:, :, 1:, :, :] - hq_videos[:, :, :-1, :, :]
            frame_diff_loss = torch.nn.functional.l1_loss(diff_gen, diff_gt)
            frame_diff_loss = frame_diff_loss * self.args.frame_diff_weight
        else:
            frame_diff_loss = torch.tensor(0.0, device=self.accelerator.device)
        loss = mse_loss + perceptual_loss + frame_diff_loss
        loss_dict["perceptual_loss"] = perceptual_loss.detach().item()
        loss_dict["mse_loss"] = mse_loss.detach().item()
        loss_dict["frame_diff_loss"] = frame_diff_loss.detach().item()
        loss_dict["loss"] = loss.detach().item()
        return (loss, loss_dict)

    @override
    def validation_step(
        self, eval_data: Dict[str, Any], pipe: CogVideoXPipeline
    ) -> List[Tuple[str, Image.Image | List[Image.Image]]]:
        """
        Return the data that needs to be saved. For videos, the data format is List[PIL],
        and for images, the data format is PIL
        """
        prompt, video, _, ref_edges = (
            eval_data["prompt"],
            eval_data["video_tensor"],
            eval_data["ref_video"],
            eval_data["ref_edges"],
        )
        frame_tfm = transforms.Compose(
            [transforms.Lambda(lambda x: x / 255.0 * 2.0 - 1.0)]
        )
        video = torch.stack([frame_tfm(f) for f in video], dim=0)
        video = video.unsqueeze(0)
        video = video.permute(0, 2, 1, 3, 4).contiguous()
        with torch.no_grad():
            self.components.vae.to(self.accelerator.device)
            latent = self.encode_video(video)
            patch_size_t = self.state.transformer_config.patch_size_t
            if patch_size_t is not None:
                ncopy = latent.shape[2] % patch_size_t
                first_frame = latent[:, :, :1, :, :]
                latent = torch.cat(
                    [first_frame.repeat(1, 1, ncopy, 1, 1), latent], dim=2
                )
                assert latent.shape[2] % patch_size_t == 0
            else:
                ncopy = 0
            batch_size, _, num_frames, height, width = latent.shape
            self.components.text_encoder.to(self.accelerator.device)
            prompt_embedding = self.encode_text(prompt)
            _, seq_len, _ = prompt_embedding.shape
            prompt_embedding = prompt_embedding.view(batch_size, seq_len, -1).to(
                dtype=latent.dtype
            )
            latent = latent.permute(0, 2, 1, 3, 4)
            metadata_latent_list: List[torch.Tensor] = []
            if isinstance(ref_edges, torch.Tensor):
                metadata_latent_list.append(
                    self._encode_validation_metadata_volume(
                        ref_edges, frame_tfm, video.dtype, latent.dtype, patch_size_t
                    )
                )
            elif isinstance(ref_edges, list):
                for edge in ref_edges:
                    metadata_latent_list.append(
                        self._encode_validation_metadata_volume(
                            edge, frame_tfm, video.dtype, latent.dtype, patch_size_t
                        )
                    )
            timesteps = torch.full(
                (batch_size,),
                fill_value=self.args.sr_noise_step,
                dtype=torch.long,
                device=self.accelerator.device,
            )
            vae_scale_factor_spatial = 2 ** (
                len(self.components.vae.config.block_out_channels) - 1
            )
            transformer_config = self.state.transformer_config
            rotary_emb = (
                self.prepare_rotary_positional_embeddings(
                    height=height * vae_scale_factor_spatial,
                    width=width * vae_scale_factor_spatial,
                    num_frames=num_frames,
                    transformer_config=transformer_config,
                    vae_scale_factor_spatial=vae_scale_factor_spatial,
                    device=self.accelerator.device,
                )
                if transformer_config.use_rotary_positional_embeddings
                else None
            )
            position_delta = None
            predicted_noise = self.components.transformer(
                hidden_states=self.merge_metadata_with_lq_latent(
                    latent, metadata_latent_list
                ),
                encoder_hidden_states=prompt_embedding,
                timestep=timesteps,
                image_rotary_emb=rotary_emb,
                position_delta=position_delta,
                return_dict=False,
            )[0]
            if isinstance(predicted_noise, torch.Tensor) and predicted_noise.dim() == 6:
                predicted_noise = predicted_noise[0]
            latent_generate = self.components.scheduler.get_velocity(
                predicted_noise, latent, timesteps
            )
            if patch_size_t is not None and ncopy > 0:
                latent_generate = latent_generate[:, ncopy:, :, :, :]
            try:
                latent_generate = latent_generate.to(dtype=pipe.vae.dtype)
            except Exception:
                pass
            video = pipe.decode_latents(latent_generate)
            video = pipe.video_processor.postprocess_video(
                video=video, output_type="pil"
            )
            video = CogVideoXPipelineOutput(frames=video).frames[0]
        return [("video", video)]

    def get_resize_crop_region_for_grid(self, src, tgt_width, tgt_height):
        tw = tgt_width
        th = tgt_height
        h, w = src
        r = h / w
        if r > th / tw:
            resize_height = th
            resize_width = int(round(th / h * w))
        else:
            resize_width = tw
            resize_height = int(round(tw / w * h))
        crop_top = int(round((th - resize_height) / 2.0))
        crop_left = int(round((tw - resize_width) / 2.0))
        return (
            (crop_top, crop_left),
            (crop_top + resize_height, crop_left + resize_width),
        )

    def prepare_rotary_positional_embeddings(
        self,
        height: int,
        width: int,
        num_frames: int,
        transformer_config: Dict,
        vae_scale_factor_spatial: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        grid_height = height // (
            vae_scale_factor_spatial * transformer_config.patch_size
        )
        grid_width = width // (vae_scale_factor_spatial * transformer_config.patch_size)
        p = transformer_config.patch_size
        p_t = transformer_config.patch_size_t
        base_size_width = transformer_config.sample_width // p
        base_size_height = transformer_config.sample_height // p
        if p_t is None:
            grid_crops_coords = self.get_resize_crop_region_for_grid(
                (grid_height, grid_width), base_size_width, base_size_height
            )
            freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
                embed_dim=transformer_config.attention_head_dim,
                crops_coords=grid_crops_coords,
                grid_size=(grid_height, grid_width),
                temporal_size=num_frames,
                device=device,
            )
        else:
            base_num_frames = (num_frames + p_t - 1) // p_t
            freqs_cos, freqs_sin = get_3d_rotary_pos_embed(
                embed_dim=transformer_config.attention_head_dim,
                crops_coords=None,
                grid_size=(grid_height, grid_width),
                temporal_size=base_num_frames,
                grid_type="slice",
                max_size=(base_size_height, base_size_width),
                device=device,
            )
        return (freqs_cos, freqs_sin)


register("metavsr-s2", "sft", MetaVSRStage2Trainer)
