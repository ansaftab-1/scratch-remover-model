import os
import sys


def patch_repo(repo_dir: str) -> None:
    run_py = os.path.join(repo_dir, "run.py")
    if os.path.exists(run_py):
        with open(run_py, "r", encoding="utf-8") as f:
            code = f.read()
        if "import os" in code and "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD" not in code:
            patch = 'import os\nos.environ["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = "1"\n'
            code = code.replace("import os\n", patch, 1)
            with open(run_py, "w", encoding="utf-8") as f:
                f.write(code)
            print(f"[+] Patched {run_py}")

    nl_old = (
        "        f = torch.matmul(theta_x, phi_x)\n\n"
        "        f /= self.temperature\n\n"
        "        f_div_C = F.softmax(f, dim=2)\n\n"
        "        tmp = 1 - mask\n"
        '        mask = F.interpolate(mask, (x.size(2), x.size(3)), mode="bilinear")\n'
        "        mask[mask > 0] = 1.0\n"
        "        mask = 1 - mask\n\n"
        "        tmp = F.interpolate(tmp, (x.size(2), x.size(3)))\n"
        "        mask *= tmp\n\n"
        "        mask_expand = mask.view(batch_size, 1, -1)\n"
        "        mask_expand = mask_expand.repeat(1, x.size(2) * x.size(3), 1)\n\n"
        "        # mask = 1 - mask\n"
        "        # mask=F.interpolate(mask,(x.size(2),x.size(3)))\n"
        "        # mask_expand=mask.view(batch_size,1,-1)\n"
        "        # mask_expand=mask_expand.repeat(1,x.size(2)*x.size(3),1)\n\n"
        "        if self.use_self:\n"
        "            mask_expand[:, range(x.size(2) * x.size(3)), range(x.size(2) * x.size(3))] = 1.0\n\n"
        "        #    print(mask_expand.shape)\n"
        "        #    print(f_div_C.shape)\n\n"
        "        f_div_C = mask_expand * f_div_C\n"
        "        if self.renorm:\n"
        "            f_div_C = F.normalize(f_div_C, p=1, dim=2)\n\n"
        "        ###########################\n\n"
        "        y = torch.matmul(f_div_C, g_x)"
    )
    nl_new = (
        "        f = torch.matmul(theta_x, phi_x)\n"
        "        del theta_x, phi_x\n\n"
        "        f.div_(self.temperature)\n"
        "        f_div_C = F.softmax(f, dim=2)\n"
        "        del f\n\n"
        "        tmp = 1 - mask\n"
        '        mask = F.interpolate(mask, (x.size(2), x.size(3)), mode="bilinear")\n'
        "        mask[mask > 0] = 1.0\n"
        "        mask = 1 - mask\n\n"
        "        tmp = F.interpolate(tmp, (x.size(2), x.size(3)))\n"
        "        mask *= tmp\n\n"
        "        mask_flat = mask.view(batch_size, 1, -1)\n"
        "        if self.use_self:\n"
        "            idx = torch.arange(x.size(2) * x.size(3), device=f_div_C.device)\n"
        "            diag_vals = f_div_C[:, idx, idx].clone()\n"
        "            f_div_C.mul_(mask_flat)\n"
        "            f_div_C[:, idx, idx] = diag_vals\n"
        "        else:\n"
        "            f_div_C.mul_(mask_flat)\n"
        "        if self.renorm:\n"
        "            f_div_C.div_(f_div_C.abs().sum(dim=2, keepdim=True).clamp_min(1e-12))\n\n"
        "        ###########################\n\n"
        "        y = torch.matmul(f_div_C, g_x)\n"
        "        del f_div_C"
    )

    patched_count = 0
    for root, _, files in os.walk(repo_dir):
        for file in files:
            file_path = os.path.join(root, file)
            if file == "networks.py":
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                changed = False
                target = "from detection_models.sync_batchnorm import DataParallelWithCallback"
                replacement = (
                    "try:\n"
                    "    from detection_models.sync_batchnorm import DataParallelWithCallback\n"
                    "except ImportError:\n"
                    "    from torch.nn import DataParallel as DataParallelWithCallback"
                )
                if target in content and replacement not in content:
                    content = content.replace(target, replacement)
                    changed = True
                norm_str = content.replace("\r\n", "\n")
                if nl_old in norm_str:
                    content = norm_str.replace(nl_old, nl_new)
                    changed = True
                if changed:
                    with open(file_path, "w", encoding="utf-8") as f:
                        f.write(content)
                    print(f"[+] Patched {file_path}")
                    patched_count += 1
            elif file == "normalization.py":
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                target = "from models.networks.sync_batchnorm import SynchronizedBatchNorm2d"
                replacement = (
                    "try:\n"
                    "    from models.networks.sync_batchnorm import SynchronizedBatchNorm2d\n"
                    "except ImportError:\n"
                    "    from torch.nn import BatchNorm2d as SynchronizedBatchNorm2d"
                )
                if target in content and replacement not in content:
                    content = content.replace(target, replacement)
                    with open(file_path, "w", encoding="utf-8") as f:
                        f.write(content)
                    print(f"[+] Patched {file_path}")
                    patched_count += 1
            elif file in ("align_warp_back_multiple_dlib.py", "align_warp_back_multiple_dlib_HR.py"):
                with open(file_path, "r", encoding="utf-8") as f:
                    content = f.read()
                old_blend = "def blur_blending_cv2(im1, im2, mask):\n\n    mask *= 255.0"
                new_blend = 'def blur_blending_cv2(im1, im2, mask):\n\n    mask = mask.astype("float64") * 255.0'
                norm_str = content.replace("\r\n", "\n")
                if old_blend in norm_str:
                    with open(file_path, "w", encoding="utf-8") as f:
                        f.write(norm_str.replace(old_blend, new_blend))
                    print(f"[+] Patched {file_path}")
                    patched_count += 1

    print(f"Patch complete. Patched {patched_count} files.")


if __name__ == "__main__":
    target_dir = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.path.join(os.path.dirname(__file__), "bringing-old-photos-back-to-life")
    )
    patch_repo(os.path.abspath(target_dir))
