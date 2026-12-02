import gc
import io
import os
import sys
import threading
import time
from typing import List, Tuple

os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import cv2
import dlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageOps
from skimage import img_as_ubyte
from skimage.transform import SimilarityTransform, warp

# Configure CPU threading for multi-core VPS (e.g., Hostinger KVM 4 = 4 vCPUs)
CPU_THREADS = int(os.environ.get("BOPBTL_THREADS", os.cpu_count() or 4))
torch.set_num_threads(CPU_THREADS)
cv2.setNumThreads(1)  # Avoid OpenMP thread contention with PyTorch oneDNN

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.join(BASE_DIR, "bringing-old-photos-back-to-life")


def _strip_spectral_norm(module: nn.Module) -> int:
    """Bake spectral_norm weights permanently into Conv layers for zero-overhead eval."""
    removed = 0
    for m in module.modules():
        try:
            nn.utils.remove_spectral_norm(m)
            removed += 1
        except ValueError:
            pass
    return removed


def _fuse_conv_bn_eval(module: nn.Module) -> int:
    """Fuse adjacent Conv2d + BatchNorm2d layers in Sequential blocks (lossless in eval)."""
    fused = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Sequential):
            layers = list(child.children())
            new_layers: List[nn.Module] = []
            i = 0
            while i < len(layers):
                if (
                    i + 1 < len(layers)
                    and isinstance(layers[i], nn.Conv2d)
                    and isinstance(layers[i + 1], nn.BatchNorm2d)
                ):
                    new_layers.append(nn.utils.fuse_conv_bn_eval(layers[i], layers[i + 1]))
                    fused += 1
                    i += 2
                else:
                    fused += _fuse_conv_bn_eval(layers[i])
                    new_layers.append(layers[i])
                    i += 1
            setattr(module, name, nn.Sequential(*new_layers))
        else:
            fused += _fuse_conv_bn_eval(child)
    return fused


def _clear_subrepo_modules() -> None:
    """Clear colliding top-level package names when switching between Global and Face_Enhancement."""
    prefixes = ("options", "models", "util", "data", "detection_models", "detection_util")
    for mod_name in list(sys.modules.keys()):
        if mod_name in prefixes or any(mod_name.startswith(p + ".") for p in prefixes):
            del sys.modules[mod_name]


def _standard_target_pts(scale: float = 1.3) -> np.ndarray:
    pts = (
        np.array(
            [196.0, 226.0, 316.0, 226.0, 256.0, 286.0, 220.0, 360.4, 292.0, 360.4],
            dtype=np.float32,
        )
        / 256.0
        - 1.0
    )
    std_pts = np.reshape(pts, (5, 2))
    return (std_pts * scale + 1.0) / 2.0 * 256.0


TARGET_FACE_PTS = _standard_target_pts(1.3)


def _extract_5_landmarks(face_landmarks) -> np.ndarray:
    p = face_landmarks.part
    x_le = int((p(36).x + p(39).x) / 2)
    y_le = int((p(36).y + p(39).y) / 2)
    x_re = int((p(42).x + p(45).x) / 2)
    y_re = int((p(42).y + p(45).y) / 2)
    return np.array(
        [
            [x_le, y_le],
            [x_re, y_re],
            [p(30).x, p(30).y],
            [p(48).x, p(48).y],
            [p(54).x, p(54).y],
        ],
        dtype=np.float64,
    )


def _match_histograms_fast(src_bgr: np.ndarray, ref_bgr: np.ndarray) -> np.ndarray:
    """Vectorized histogram matching identical to align_warp_back_multiple_dlib.match_histograms."""
    out_channels = []
    for ch in range(3):
        src_c = src_bgr[:, :, ch]
        ref_c = ref_bgr[:, :, ch]
        src_hist = np.bincount(src_c.ravel(), minlength=256)
        ref_hist = np.bincount(ref_c.ravel(), minlength=256)
        src_cdf = src_hist.cumsum() / float(max(src_hist.sum(), 1))
        ref_cdf = ref_hist.cumsum() / float(max(ref_hist.sum(), 1))
        lut = np.clip(np.searchsorted(ref_cdf, src_cdf, side="left"), 0, 255).astype(np.uint8)
        out_channels.append(cv2.LUT(src_c, lut))
    return cv2.merge(out_channels)


def _blur_blending_cv2(im1: np.ndarray, im2: np.ndarray, mask: np.ndarray) -> np.ndarray:
    mask_f = mask.astype(np.float64) * 255.0
    kernel = np.ones((9, 9), np.uint8)
    mask_f = cv2.erode(mask_f, kernel, iterations=3)
    mask_blur = cv2.GaussianBlur(mask_f, (25, 25), 0) / 255.0
    im = im1 * mask_blur + (1.0 - mask_blur) * im2
    return np.clip(im / 255.0, 0.0, 1.0)


class PhotoRestorationEngine:
    """Persistent in-memory CPU/GPU inference engine for BOPBTL."""

    def __init__(self, repo_dir: str = REPO_DIR) -> None:
        if not os.path.isdir(repo_dir):
            raise RuntimeError(f"BOPBTL repository not found at {repo_dir}")

        self.repo_dir = repo_dir
        self.device = torch.device(
            "cuda:0"
            if os.environ.get("BOPBTL_GPU", "-1" if not torch.cuda.is_available() else "0") != "-1"
            and torch.cuda.is_available()
            else "cpu"
        )
        self.use_channels_last = self.device.type == "cpu"
        self.lock = threading.Lock()

        self.to_tensor = transforms.ToTensor()
        self.norm_rgb = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
        self.norm_gray = transforms.Normalize([0.5], [0.5])

        t0 = time.perf_counter()
        orig_cwd = os.getcwd()
        orig_path = list(sys.path)
        orig_argv = list(sys.argv)

        try:
            # --- 1. Load Stage 1 UNet & Global Restoration Models ---
            global_dir = os.path.join(repo_dir, "Global")
            os.chdir(global_dir)
            sys.path = [global_dir] + orig_path
            _clear_subrepo_modules()

            from detection_models import networks as det_networks
            from models.mapping_model import Pix2PixHDModel_Mapping
            from options.test_options import TestOptions
            import test as global_test

            unet = det_networks.UNet(
                in_channels=1,
                out_channels=1,
                depth=4,
                conv_num=2,
                wf=6,
                padding=True,
                batch_norm=True,
                up_mode="upsample",
                with_tanh=False,
                sync_bn=True,
                antialiasing=True,
            )
            det_ckpt = torch.load(
                os.path.join(global_dir, "checkpoints", "detection", "FT_Epoch_latest.pt"),
                map_location="cpu",
            )
            unet.load_state_dict(det_ckpt["model_state"])
            del det_ckpt
            gc.collect()
            unet.eval()
            _fuse_conv_bn_eval(unet)
            if self.use_channels_last:
                unet.to(memory_format=torch.channels_last)
            self.unet = unet.to(self.device)

            # Scratch + Quality model
            gpu_arg = "0" if self.device.type == "cuda" else "-1"
            sys.argv = ["test.py", "--Scratch_and_Quality_restore", "--gpu_ids", gpu_arg]
            opt_scratch = TestOptions().parse(save=False)
            global_test.parameter_set(opt_scratch)
            scratch_model = Pix2PixHDModel_Mapping()
            scratch_model.initialize(opt_scratch)
            scratch_model.eval()
            self.scratch_model = scratch_model

            # Quality-only model (shares netG_A / VAE_A_quality to save RAM)
            sys.argv = ["test.py", "--Quality_restore", "--gpu_ids", gpu_arg]
            opt_qual = TestOptions().parse(save=False)
            global_test.parameter_set(opt_qual)
            opt_qual.no_load_VAE = True
            quality_model = Pix2PixHDModel_Mapping()
            quality_model.initialize(opt_qual)
            quality_model.netG_A = scratch_model.netG_A
            quality_model.load_network(
                quality_model.netG_B, "G", opt_qual.use_vae_which_epoch, opt_qual.load_pretrainB
            )
            for param in quality_model.netG_B.parameters():
                param.requires_grad = False
            quality_model.netG_B.eval()
            if self.device.type == "cuda":
                quality_model.netG_B.to(self.device)
                quality_model.mapping_net.to(self.device)
            quality_model.eval()
            self.quality_model = quality_model

            # --- 2. Load Stage 2 dlib Face Detector & Landmark Predictor ---
            self.face_detector = dlib.get_frontal_face_detector()
            landmark_path = os.path.join(
                repo_dir, "Face_Detection", "shape_predictor_68_face_landmarks.dat"
            )
            self.landmark_predictor = dlib.shape_predictor(landmark_path)

            # --- 3. Load Stage 3 SPADE Face Enhancement Generator ---
            face_dir = os.path.join(repo_dir, "Face_Enhancement")
            os.chdir(face_dir)
            sys.path = [face_dir] + orig_path
            _clear_subrepo_modules()

            from options.test_options import TestOptions as FaceTestOptions
            from models.networks.generator import SPADEGenerator

            sys.argv = [
                "test_face.py",
                "--old_face_folder",
                "./",
                "--old_face_label_folder",
                "./",
                "--tensorboard_log",
                "--name",
                "Setting_9_epoch_100",
                "--gpu_ids",
                gpu_arg,
                "--load_size",
                "256",
                "--label_nc",
                "18",
                "--no_instance",
                "--preprocess_mode",
                "resize",
                "--batchSize",
                "4",
                "--no_parsing_map",
            ]
            f_opt = FaceTestOptions().parse()
            face_netG = SPADEGenerator(f_opt)
            spade_ckpt = os.path.join(
                face_dir, "checkpoints", "Setting_9_epoch_100", "latest_net_G.pth"
            )
            spade_weights = torch.load(spade_ckpt, map_location="cpu")
            face_netG.load_state_dict(spade_weights)
            del spade_weights
            gc.collect()
            face_netG.eval()
            _strip_spectral_norm(face_netG)
            if self.use_channels_last:
                face_netG.to(memory_format=torch.channels_last)
            self.face_netG = face_netG.to(self.device)

            self.zero_label_buf = torch.zeros(
                (4, 18, 256, 256), dtype=torch.float32, device=self.device
            )
            if self.use_channels_last:
                self.zero_label_buf = self.zero_label_buf.contiguous(
                    memory_format=torch.channels_last
                )

            # Warmup CPU oneDNN / MKL-DNN kernels once at startup
            self._warmup()
        finally:
            os.chdir(orig_cwd)
            sys.path = orig_path
            sys.argv = orig_argv

        print(
            f"[Engine] All models preloaded & warmed up in {time.perf_counter() - t0:.2f}s "
            f"(device={self.device}, cpu_threads={CPU_THREADS})",
            flush=True,
        )

    def _warmup(self) -> None:
        with torch.inference_mode():
            u_in = torch.zeros((1, 1, 128, 128), device=self.device)
            if self.use_channels_last:
                u_in = u_in.contiguous(memory_format=torch.channels_last)
            _ = self.unet(u_in)

            g_in = torch.zeros((1, 3, 128, 128), device=self.device)
            m_in = torch.zeros((1, 1, 128, 128), device=self.device)
            m_in[:, :, 0, 0] = 1.0
            _ = self._forward_global_scratch(g_in, m_in)

            f_in = torch.zeros((1, 3, 256, 256), device=self.device)
            if self.use_channels_last:
                f_in = f_in.contiguous(memory_format=torch.channels_last)
            _ = self.face_netG(self.zero_label_buf[:1], f_in, z=None)

    def _detect_scratch_mask(self, tf_pil: Image.Image) -> torch.Tensor:
        gray = self.norm_gray(self.to_tensor(tf_pil.convert("L"))).unsqueeze(0).to(self.device)
        _, _, h, w = gray.shape
        if h < w:
            sh = 256
            sw = int(round((w / h * 256) / 16) * 16)
        else:
            sw = 256
            sh = int(round((h / w * 256) / 16) * 16)
        gray_scale = F.interpolate(gray, [sh, sw], mode="bilinear")
        if self.use_channels_last:
            gray_scale = gray_scale.contiguous(memory_format=torch.channels_last)
        pred = torch.sigmoid(self.unet(gray_scale)).contiguous()
        pred = F.interpolate(pred, [h, w], mode="nearest")
        return (pred >= 0.4).float()

    def _forward_global_scratch(self, inp: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        sm = self.scratch_model
        feat = sm.netG_A.forward(inp, flow="enc")
        if mask.max().item() == 0.0 and sm.mapping_net.NL.mode == "combine":
            # Algebraically exact shortcut: when mask == 0 everywhere, full_mask == 1 so NL output z == x1
            x1 = sm.mapping_net.before_NL(feat)
            mapped = sm.mapping_net.after_NL(x1)
        else:
            mapped = sm.mapping_net(feat, mask)
        return sm.netG_B.forward(mapped, flow="dec")

    def _forward_global_quality(self, inp: torch.Tensor) -> torch.Tensor:
        qm = self.quality_model
        feat = qm.netG_A.forward(inp, flow="enc")
        mapped = qm.mapping_net(feat)
        return qm.netG_B.forward(mapped, flow="dec")

    def restore_bytes(self, image_bytes: bytes, with_scratch: bool = True) -> bytes:
        try:
            pil_img = ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Invalid image file: {exc}") from exc

        orig_w, orig_h = pil_img.size
        max_output_dim = int(os.environ.get("BOPBTL_MAX_OUTPUT_DIM", "1280"))
        if max(orig_w, orig_h) > max_output_dim:
            scale_out = max_output_dim / float(max(orig_w, orig_h))
            target_out_size: Tuple[int, int] = (
                max(16, int(round(orig_w * scale_out))),
                max(16, int(round(orig_h * scale_out))),
            )
        else:
            target_out_size = (orig_w, orig_h)

        max_stage1_dim = int(
            os.environ.get(
                "BOPBTL_MAX_SCRATCH_DIM" if with_scratch else "BOPBTL_MAX_QUALITY_DIM",
                "512" if with_scratch else "1024",
            )
        )
        work_img = pil_img
        if max(work_img.size) > max_stage1_dim:
            work_img = work_img.copy()
            work_img.thumbnail((max_stage1_dim, max_stage1_dim), Image.Resampling.LANCZOS)

        with self.lock, torch.inference_mode():
            # --- Stage 1: Global Restoration (+ Scratch Inpainting) ---
            if with_scratch:
                ow, oh = work_img.size
                w1 = max(16, int(round(ow / 16) * 16))
                h1 = max(16, int(round(oh / 16) * 16))
                tf_pil = work_img if (w1 == ow and h1 == oh) else work_img.resize((w1, h1), Image.BICUBIC)

                mask_t = self._detect_scratch_mask(tf_pil)  # (1, 1, H, W) in {0.0, 1.0}
                img_t = self.to_tensor(tf_pil).unsqueeze(0).to(self.device)  # [0, 1]
                # Synthesize white irregular holes on scratch mask & normalize to [-1, 1]
                hole_t = img_t * (1.0 - mask_t) + mask_t
                inp_t = (hole_t - 0.5) / 0.5
                gen = self._forward_global_scratch(inp_t, mask_t)
            else:
                ow, oh = work_img.size
                w1 = max(4, int(round(ow / 4) * 4))
                h1 = max(4, int(round(oh / 4) * 4))
                tf_pil = work_img if (w1 == ow and h1 == oh) else work_img.resize((w1, h1), Image.BILINEAR)
                inp_t = self.norm_rgb(self.to_tensor(tf_pil)).unsqueeze(0).to(self.device)
                gen = self._forward_global_quality(inp_t)

            restored_s1 = (
                (((gen[0].detach().cpu().clamp(-1.0, 1.0) + 1.0) * 0.5) * 255.0)
                .round()
                .to(torch.uint8)
                .permute(1, 2, 0)
                .contiguous()
                .numpy()
            )
            s1_h, s1_w, _ = restored_s1.shape

            # --- Stage 2: Single-Pass Face Detection & Alignment ---
            faces = self.face_detector(restored_s1)

            # Prepare final output canvas (preserves original resolution up to max_output_dim)
            if len(faces) == 0:
                if (s1_w, s1_h) != target_out_size and max(orig_w, orig_h) > max_stage1_dim:
                    final_rgb = cv2.resize(
                        restored_s1, target_out_size, interpolation=cv2.INTER_LANCZOS4
                    )
                else:
                    final_rgb = restored_s1
            else:
                if (s1_w, s1_h) != target_out_size and max(orig_w, orig_h) > max_stage1_dim:
                    canvas_rgb = cv2.resize(
                        restored_s1, target_out_size, interpolation=cv2.INTER_LANCZOS4
                    )
                else:
                    canvas_rgb = restored_s1
                can_h, can_w, _ = canvas_rgb.shape
                sx = can_w / float(s1_w)
                sy = can_h / float(s1_h)

                aligned_faces_u8: List[np.ndarray] = []
                canvas_affines: List[SimilarityTransform] = []

                for face_rect in faces:
                    landmarks = self.landmark_predictor(restored_s1, face_rect)
                    fl_s1 = _extract_5_landmarks(landmarks)

                    aff_s1 = SimilarityTransform()
                    aff_s1.estimate(TARGET_FACE_PTS, fl_s1)
                    aligned = warp(restored_s1, aff_s1.params, output_shape=(256, 256, 3))
                    aligned_faces_u8.append(img_as_ubyte(aligned))

                    if sx == 1.0 and sy == 1.0:
                        canvas_affines.append(aff_s1)
                    else:
                        fl_can = fl_s1.copy()
                        fl_can[:, 0] *= sx
                        fl_can[:, 1] *= sy
                        aff_can = SimilarityTransform()
                        aff_can.estimate(TARGET_FACE_PTS, fl_can)
                        canvas_affines.append(aff_can)

                # --- Stage 3: Batched SPADE Face Enhancement ---
                face_tensors = [
                    self.norm_rgb(self.to_tensor(Image.fromarray(af))) for af in aligned_faces_u8
                ]
                enhanced_faces_u8: List[np.ndarray] = []
                for start in range(0, len(face_tensors), 4):
                    batch = torch.stack(face_tensors[start : start + 4], dim=0).to(self.device)
                    if self.use_channels_last:
                        batch = batch.contiguous(memory_format=torch.channels_last)
                    labels = self.zero_label_buf[: batch.size(0)]
                    gen_faces = self.face_netG(labels, batch, z=None).contiguous().detach().cpu()
                    gen_u8 = (
                        (((gen_faces.clamp(-1.0, 1.0) + 1.0) * 0.5) * 255.0)
                        .round()
                        .to(torch.uint8)
                        .permute(0, 2, 3, 1)
                        .contiguous()
                        .numpy()
                    )
                    for b_idx in range(gen_u8.shape[0]):
                        enhanced_faces_u8.append(gen_u8[b_idx])

                # --- Stage 4: Histogram Color Match & Seamless Feather Blending ---
                blended = canvas_rgb.astype(np.float64)
                ones_mask = np.ones((can_h, can_w, 3), dtype=np.uint8)

                for aff_can, orig_face_u8, enh_face_u8 in zip(
                    canvas_affines, aligned_faces_u8, enhanced_faces_u8
                ):
                    forward_mask = warp(
                        ones_mask, aff_can, output_shape=(256, 256, 3), order=0, preserve_range=True
                    )
                    aff_inv = aff_can.inverse

                    ref_bgr = cv2.cvtColor(orig_face_u8, cv2.COLOR_RGB2BGR)
                    src_bgr = cv2.cvtColor(enh_face_u8, cv2.COLOR_RGB2BGR)
                    matched_bgr = _match_histograms_fast(src_bgr, ref_bgr)
                    cur_face_rgb = cv2.cvtColor(matched_bgr, cv2.COLOR_BGR2RGB)

                    warped_back = warp(
                        cur_face_rgb,
                        aff_inv,
                        output_shape=(can_h, can_w, 3),
                        order=3,
                        preserve_range=True,
                    )
                    backward_mask = warp(
                        forward_mask,
                        aff_inv,
                        output_shape=(can_h, can_w, 3),
                        order=0,
                        preserve_range=True,
                    )
                    blended = _blur_blending_cv2(warped_back, blended, backward_mask) * 255.0

                final_rgb = img_as_ubyte(np.clip(blended / 255.0, 0.0, 1.0))

        final_bgr = cv2.cvtColor(final_rgb, cv2.COLOR_RGB2BGR)
        ok, encoded = cv2.imencode(".png", final_bgr, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        if not ok:
            raise RuntimeError("Failed to encode restored PNG image.")
        return encoded.tobytes()
