import argparse
import os
import torch
from torch import autocast
import numpy as np
from omegaconf import OmegaConf
from PIL import Image
from einops import rearrange
from pytorch_lightning import seed_everything
from contextlib import nullcontext
import copy
import torchvision.transforms as transforms
import pickle
import time

from ldm.util import instantiate_from_config
from ldm.models.diffusion.ddim import DDIMSampler
from dataset import TripleImageDataset, SingleImageDataset

feat_maps = []

# run_ori.py와 동일한 해상도 정책을 사용해야 precomputed feature shape가 정확히 맞음.
SUPPORTED_INFERENCE_HW = {
    (512, 512),
    (512, 1024),
    (1024, 512),
    (1024, 1024),
}


def resolve_runtime_resolution(opt, model_config):
    """
    실행 해상도(H, W)를 model_config 기본값 + CLI override 규칙으로 결정.
    generate_pkl_only.py와 run_ori.py가 반드시 같은 규칙을 써야 함.
    """
    cfg_h, cfg_w = None, None
    if model_config is not None and "inference" in model_config:
        inference_cfg = model_config.inference
        cfg_h = inference_cfg.get("default_h", None)
        cfg_w = inference_cfg.get("default_w", None)
        if (cfg_h is None or cfg_w is None) and "default_hw" in inference_cfg:
            default_hw = inference_cfg.get("default_hw")
            if default_hw is not None and len(default_hw) == 2:
                cfg_h = default_hw[0]
                cfg_w = default_hw[1]

    h = opt.H if opt.H is not None else (cfg_h if cfg_h is not None else 512)
    w = opt.W if opt.W is not None else (cfg_w if cfg_w is not None else 512)
    return int(h), int(w)


def validate_runtime_resolution(h, w, f):
    """
    지원 해상도 조합과 latent downsampling 계수(f) 정합성 검사.
    """
    if (h, w) not in SUPPORTED_INFERENCE_HW:
        raise ValueError(
            f"지원하지 않는 해상도 조합입니다: ({h}, {w}). "
            f"지원 해상도: {sorted(SUPPORTED_INFERENCE_HW)}"
        )
    if h % f != 0 or w % f != 0:
        raise ValueError(f"H/W는 f={f}의 배수여야 합니다. 현재 H={h}, W={w}, f={f}")


def get_resolution_scoped_precomputed_dir(base_dir, h, w):
    """
    feature pkl 저장 경로 규칙:
    - 512x512: 기존 실험 자산과 호환되도록 base_dir 그대로 사용
    - 그 외 지원 해상도: {base_dir}/{H}x{W} 하위 폴더 사용
    """
    if (h, w) == (512, 512):
        return base_dir
    return os.path.join(base_dir, f"{h}x{w}")


def center_crop_tensor_hw(x, target_h, target_w):
    """
    4D tensor(B, C, H, W)를 target_h x target_w로 중앙 crop합니다.
    dataset.py는 그대로 두고, 여기서 실행 해상도에 맞춰 최종 정렬합니다.
    """
    if x.ndim != 4:
        raise ValueError(f"center_crop_tensor_hw는 4D tensor만 지원합니다. 현재 shape={tuple(x.shape)}")
    _, _, h, w = x.shape
    if target_h > h or target_w > w:
        raise ValueError(
            f"target crop 크기가 입력보다 큽니다. input=({h}, {w}), target=({target_h}, {target_w})"
        )
    top = (h - target_h) // 2
    left = (w - target_w) // 2
    return x[:, :, top:top + target_h, left:left + target_w]


def load_img(path, target_h=512, target_w=512):
    image = Image.open(path).convert("RGB")
    x, y = image.size
    print(f"Loaded input image of size ({x}, {y}) from {path}")
    # 먼저 정사각형(max(H,W))으로 맞춘 뒤 중앙 crop으로 최종 직사각형을 만듦.
    square_side = max(target_h, target_w)
    image = transforms.CenterCrop(min(x, y))(image)
    image = image.resize((square_side, square_side), resample=Image.Resampling.LANCZOS)
    image = np.array(image).astype(np.float32) / 255.0
    image = image[None].transpose(0, 3, 1, 2)
    image = torch.from_numpy(image)
    image = 2. * image - 1.
    image = center_crop_tensor_hw(image, target_h, target_w)
    return image


def load_model_from_config(config, ckpt, verbose=False):
    print(f"Loading model from {ckpt}")
    # PyTorch 2.6+ 호환: weights_only=False 명시
    pl_sd = torch.load(ckpt, map_location="cpu", weights_only=False)
    if "global_step" in pl_sd:
        print(f"Global Step: {pl_sd['global_step']}")
    sd = pl_sd["state_dict"]
    model = instantiate_from_config(config.model)
    m, u = model.load_state_dict(sd, strict=False)
    if len(m) > 0 and verbose:
        print("missing keys:")
        print(m)
    if len(u) > 0 and verbose:
        print("unexpected keys:")
        print(u)

    model.cuda()
    model.eval()
    return model


def run_inversion_folder(
    folder_path: str,
    feat_path_root: str,
    suffix: str,                 # "_cnt" or "_sty"
    dataset_image_size: int,
    opt,
    device,
    model,
    sampler,
    uc,
    time_idx_dict,
    idx_time_dict,
    save_feature_timesteps,
    ddim_inversion_steps,
    start_step,
    callback_fn,
):
    """
    folder_path 안의 이미지들에 대해 DDIM inversion 수행 후 pkl 저장.
    - suffix로 content/style 저장 파일명 구분.
    - 매 이미지마다 feat_maps를 반드시 리셋해서 누적/오염을 방지.
    """
    if folder_path is None:
        return
    if not os.path.isdir(folder_path):
        raise FileNotFoundError(f"Folder not found: {folder_path}")

    dataset = SingleImageDataset(folder_path, image_size=dataset_image_size, device=device)

    for idx in range(len(dataset)):
        img, img_path = dataset[idx]
        img = center_crop_tensor_hw(img, opt.H, opt.W).to(device, non_blocking=True)

        base = os.path.splitext(os.path.basename(img_path))[0]
        feat_name = os.path.join(feat_path_root, f"{base}{suffix}.pkl")

        if os.path.isfile(feat_name):
            print(f"Precomputed exists: {feat_name}")
            continue

        # ★ 중요: 매 이미지마다 초기화 (이전 이미지 feature가 남아있는 문제 방지)
        global feat_maps
        feat_maps = [{'config': {'T': 1.5}} for _ in range(50)]

        init_latent = model.get_first_stage_encoding(model.encode_first_stage(img))

        _z_enc, _ = sampler.encode_ddim(
            init_latent.clone(),
            num_steps=ddim_inversion_steps,
            unconditional_conditioning=uc,
            end_step=time_idx_dict[ddim_inversion_steps - 1 - start_step],
            callback_ddim_timesteps=save_feature_timesteps,
            img_callback=callback_fn
        )

        with open(feat_name, "wb") as f:
            pickle.dump(copy.deepcopy(feat_maps), f)
        print(f"Saved: {feat_name}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cnt', default=None, help='Content image folder path')
    parser.add_argument('--sty', default=None, help='Style image folder path')
    parser.add_argument('--ddim_inv_steps', type=int, default=50)
    parser.add_argument('--save_feat_steps', type=int, default=50, help='DDIM steps')
    parser.add_argument('--start_step', type=int, default=49)
    parser.add_argument('--ddim_eta', type=float, default=0.0)
    # CLI에서 생략되면 model_config의 inference 기본값을 사용.
    parser.add_argument('--H', type=int, default=None)
    parser.add_argument('--W', type=int, default=None)
    parser.add_argument('--C', type=int, default=4)
    parser.add_argument('--f', type=int, default=8)
    parser.add_argument("--attn_layer", type=str, default='6,7,8,9,10,11', help='injection attention feature layers')
    parser.add_argument('--model_config', type=str, default='models/ldm/stable-diffusion-v1/v1-inference.yaml')
    parser.add_argument('--precomputed', type=str, default='/PROJECT/0325120118_A/precomputed_feats_k')
    parser.add_argument('--ckpt', type=str, default='/PROJECT/0325120118_A/sd_model/model.ckpt')
    parser.add_argument('--precision', type=str, default='autocast', help='choices: ["full", "autocast"]')
    parser.add_argument("--seed", default=22, type=int)
    parser.add_argument('--data_root', type=str, default='/PROJECT/0325120118_A/dataset')  # 유지 (호환용)
    opt = parser.parse_args()

    if opt.cnt is None and opt.sty is None:
        raise ValueError("You must provide at least one of --cnt or --sty.")

    seed_everything(opt.seed)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    model_config = OmegaConf.load(opt.model_config)
    # run_ori.py와 동일한 규칙으로 해상도를 결정해야 pkl shape mismatch를 피할 수 있음.
    opt.H, opt.W = resolve_runtime_resolution(opt, model_config)
    validate_runtime_resolution(opt.H, opt.W, opt.f)
    print(f"Runtime resolution for precompute: H={opt.H}, W={opt.W}")

    feat_path_root = get_resolution_scoped_precomputed_dir(opt.precomputed, opt.H, opt.W)
    os.makedirs(feat_path_root, exist_ok=True)

    model = load_model_from_config(model_config, opt.ckpt).to(device)
    unet_model = model.model.diffusion_model
    sampler = DDIMSampler(model)

    # CrossAttention에 gen_pkl 플래그 및 base_latent_hw 주입
    for name, module in unet_model.named_modules():
        if module.__class__.__name__ == "CrossAttention":
            module.gen_pkl = True
            module.base_latent_hw = (opt.H // opt.f, opt.W // opt.f)
            # 너무 많이 찍히면 시끄러우면 아래 print 주석해도 됨.
            print(f"Set gen_pkl=True for {name}")

    self_attn_output_block_indices = list(map(int, opt.attn_layer.split(',')))
    ddim_inversion_steps = opt.ddim_inv_steps
    save_feature_timesteps = ddim_steps = opt.save_feat_steps

    sampler.make_schedule(ddim_num_steps=ddim_steps, ddim_eta=opt.ddim_eta, verbose=False)
    time_range = np.flip(sampler.ddim_timesteps)

    idx_time_dict = {}
    time_idx_dict = {}
    for i, t in enumerate(time_range):
        idx_time_dict[t] = i
        time_idx_dict[i] = t

    # feat_maps는 run_inversion_folder에서 매 이미지마다 리셋

    def save_feature_map(feature_map, filename, time):
        global feat_maps
        cur_idx = idx_time_dict[time]
        feat_maps[cur_idx][f"{filename}"] = feature_map

    def save_feature_maps(blocks, i, feature_type="input_block"):
        for block_idx, block in enumerate(blocks):
            if len(block) > 1 and "SpatialTransformer" in str(type(block[1])):
                if block_idx in self_attn_output_block_indices:
                    q = block[1].transformer_blocks[0].attn1.q.detach().cpu()
                    k = block[1].transformer_blocks[0].attn1.k.detach().cpu()
                    v = block[1].transformer_blocks[0].attn1.v.detach().cpu()
                    save_feature_map(q, f"{feature_type}_{block_idx}_self_attn_q", i)
                    save_feature_map(k, f"{feature_type}_{block_idx}_self_attn_k", i)
                    save_feature_map(v, f"{feature_type}_{block_idx}_self_attn_v", i)

    def save_feature_maps_callback(i):
        save_feature_maps(unet_model.output_blocks, i, "output_block")

    def save_feature_map_z(xt, name, time):
        global feat_maps
        cur_idx = idx_time_dict[time]
        feat_maps[cur_idx][name] = xt.detach().cpu()

    # style용 callback (기본 feature + z_enc 저장)
    def ddim_sampler_callback(pred_x0, xt, i):
        save_feature_maps_callback(i)
        save_feature_map_z(xt, 'z_enc', i)

    # content용 callback (추가로 output_block_{i}_cnt_h 저장)
    # NOTE: 이 callback은 residuals_all을 참조하지만, 저장 목적이 아니라면 없어도 됨.
    def residual_injection_callback(pred_x0, xt, t):
        save_feature_maps_callback(t)
        save_feature_map_z(xt, 'z_enc', t)

        # content에만 cnt_h까지 저장하고 싶을 때만 사용
        t_int = int(t)
        for block_id in range(6, 12):
            if block_id >= len(unet_model.output_blocks):
                break
            for module in reversed(unet_model.output_blocks[block_id]):
                if module.__class__.__name__.endswith("ResBlock"):
                    if hasattr(module, 'out_h') and module.out_h is not None:
                        h = module.out_h.detach().cpu()
                        key_h = f"output_block_{block_id}_cnt_h"
                        save_feature_map(h, key_h, t_int)
                        print(f"[Callback] t={t_int}, saved {key_h}")
                    break

    start_step = opt.start_step
    uc = model.get_learned_conditioning([""])

    dataset_image_size = max(opt.H, opt.W)

    # === CNT 생성 ===
    if opt.cnt is not None:
        print(f"[CNT] generating from: {opt.cnt}")
        run_inversion_folder(
            folder_path=opt.cnt,
            feat_path_root=feat_path_root,
            suffix="_cnt",
            dataset_image_size=dataset_image_size,
            opt=opt,
            device=device,
            model=model,
            sampler=sampler,
            uc=uc,
            time_idx_dict=time_idx_dict,
            idx_time_dict=idx_time_dict,
            save_feature_timesteps=save_feature_timesteps,
            ddim_inversion_steps=ddim_inversion_steps,
            start_step=start_step,
            callback_fn=residual_injection_callback,  # content는 cnt_h까지 저장
        )
    else:
        print("No --cnt provided. Skipping content generation.")

    # === STY 생성 ===
    if opt.sty is not None:
        print(f"[STY] generating from: {opt.sty}")
        run_inversion_folder(
            folder_path=opt.sty,
            feat_path_root=feat_path_root,
            suffix="_sty",
            dataset_image_size=dataset_image_size,
            opt=opt,
            device=device,
            model=model,
            sampler=sampler,
            uc=uc,
            time_idx_dict=time_idx_dict,
            idx_time_dict=idx_time_dict,
            save_feature_timesteps=save_feature_timesteps,
            ddim_inversion_steps=ddim_inversion_steps,
            start_step=start_step,
            callback_fn=ddim_sampler_callback,  # style은 기본 feature만
        )
    else:
        print("No --sty provided. Skipping style generation.")


if __name__ == "__main__":
    main()