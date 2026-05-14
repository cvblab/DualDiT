import os
import torch
from torchvision.utils import make_grid
from tqdm import tqdm
from scheduler.linear_noise_scheduler import LinearNoiseScheduler
from utils.config_utils import get_config_value
import matplotlib.pyplot as plt
from torch import nn
from accelerate import Accelerator
import torch.nn.functional as F


def sample(accelerator: Accelerator,
           model: nn.Module,
           vae: nn.Module,
           im_size: int,
           scheduler: LinearNoiseScheduler,
           train_config: dict,
           diffusion_model_config: dict,
           diffusion_config: dict,
           dataset_config: dict,
           epoch_idx: int) -> None:
    model.eval()
    vae.eval()

    device = accelerator.device

    # ===============================
    # 1) Initial noise in latent space
    # ===============================
    H = dataset_config["latent_h"]
    W = dataset_config["latent_w"]
    z_ch = dataset_config["z_channels"]
    B = train_config["num_samples"]

    xt = torch.randn((B, z_ch, H, W), device=device, dtype=torch.float32)

    # ===============================
    # 2) Class conditioning (one-hot)
    # ===============================
    num_total_classes = model.num_classes   
    num_real_classes = num_total_classes - 1
    null_class_id = num_real_classes

    class_labels = diffusion_model_config["params"]["condition_types"]["class_condition_config"]["class_labels"]

    if len(class_labels) != num_real_classes:
        raise ValueError(
            f"class_labels tiene longitud {len(class_labels)}, "
            f"pero num_real_classes={num_real_classes}"
        )

    sample_classes = torch.randint(
        0, num_real_classes, (B,), device=device, dtype=torch.long
    )

    print(f'Generating images for {list(sample_classes.detach().cpu().tolist())}')

    cond_input = {
        'class': F.one_hot(sample_classes, num_classes=num_total_classes).float()
    }

    uncond_classes = torch.full_like(sample_classes, fill_value=null_class_id)
    uncond_input = {
        'class': F.one_hot(uncond_classes, num_classes=num_total_classes).float()
    }


    # ====================
    # 3) Reverse diffusion 
    # ====================
    cf_guidance_scale = float(get_config_value(train_config, 'cf_guidance_scale', 4.0))
    T = diffusion_config['num_timesteps']

    with torch.no_grad():
        for i in tqdm(reversed(range(T)), total=T):
            t_i = torch.full((B,), i, device=device, dtype=torch.long)

            with accelerator.autocast():
                eps_cond = model(xt, t_i, cond_input)
                if cf_guidance_scale > 1.0:
                    eps_uncond = model(xt, t_i, uncond_input)
                    eps = eps_uncond + cf_guidance_scale * (eps_cond - eps_uncond)
                else:
                    eps = eps_cond

            if torch.isnan(eps).any() or torch.isinf(eps).any():
                mn, mx = eps.nan_to_num().amin().item(), eps.nan_to_num().amax().item()
                print(f"⚠️ NaN/Inf in eps in step i={i}. eps range approx: [{mn:.4f}, {mx:.4f}]")
                break
            if torch.isnan(xt).any() or torch.isinf(xt).any():
                mn, mx = xt.nan_to_num().amin().item(), xt.nan_to_num().amax().item()
                print(f"⚠️ NaN/Inf in xt BEFORE scheduler in step i={i}. xt range approx: [{mn:.4f}, {mx:.4f}]")
                break

            xt_f = xt.float()
            eps_f = eps.float()

            xt_new, x0_pred = scheduler.sample_prev_timestep(xt_f, eps_f, t_i)

            if torch.isnan(xt_new).any() or torch.isinf(xt_new).any():
                mn, mx = xt_new.nan_to_num().amin().item(), xt_new.nan_to_num().amax().item()
                print(f"⚠️ NaN/Inf in xt AFTER scheduler in step i={i}. xt_new range approx: [{mn:.4f}, {mx:.4f}]")
                break

            xt = xt_new  # ya float32

    # ===============================
    # 4) VAE decoding
    # ===============================
    latent_scale = float(vae.config.scaling_factor)

    with torch.no_grad():
        # Separar imagen y máscara (4 + 4 canales)
        if xt.shape[1] != 8:
            raise ValueError(f"Expected 8 channels (img+mask), but xt has {xt.shape[1]} channels")

        z_img = xt[:, :4, :, :] / latent_scale
        z_mk  = xt[:, 4:, :, :] / latent_scale

        if hasattr(vae, "module"):
            ims = vae.module.decode(z_img).sample
            mks = vae.module.decode(z_mk).sample
        else:
            ims = vae.decode(z_img).sample
            mks = vae.decode(z_mk).sample

    ims = torch.clamp(ims[:, 0:1, :, :], -1., 1.).detach().cpu()
    mks = torch.clamp(mks[:, 0:1, :, :], -1., 1.).detach().cpu()
    ims = (ims + 1) / 2
    mks = (mks + 1) / 2

    # ===============================
    # 5) Saving grids
    # ===============================
    nrow = 2
    output_dir = os.path.join(train_config['task_name'], "cond_class_samples")
    os.makedirs(output_dir, exist_ok=True)

    grid = make_grid(ims, nrow=nrow)
    grid_np = grid.permute(1, 2, 0).numpy()

    fig, axes = plt.subplots(figsize=(12, 12))
    axes.imshow(grid_np)
    axes.axis("off")

    _, _, HH, WW = ims.shape
    for idx in range(B):
        label = class_labels[sample_classes[idx].item()]
        row, col = divmod(idx, nrow)
        x_offset = col * WW + WW // 2
        y_offset = row * HH - 10
        axes.text(
            x_offset, y_offset, label,
            color="white", fontsize=10,
            ha="center", va="bottom",
            backgroundcolor="black"
        )

    fig.savefig(os.path.join(output_dir, f"x{epoch_idx}_grid.png"), bbox_inches="tight")
    plt.close(fig)

    grid_mask = make_grid(mks, nrow=nrow)
    grid_mask_np = grid_mask.permute(1, 2, 0).numpy()

    fig2, axes2 = plt.subplots(figsize=(12, 12))
    axes2.imshow(grid_mask_np)
    axes2.axis("off")

    fig2.savefig(os.path.join(output_dir, f"x{epoch_idx}_grid_mask.png"), bbox_inches="tight")
    plt.close(fig2)


def infer_class_or_text_cond(config: dict,
                            accelerator: Accelerator,
                            model: nn.Module,
                            vae: nn.Module,
                            scheduler: LinearNoiseScheduler,
                            epoch_idx: int) -> None:
    
    diffusion_config = config['diffusion_params']
    dataset_config = config['dataset_params']
    diffusion_model_config = config['unet']
    train_config = config['train_params']

    if not os.path.exists(train_config['task_name']):
        os.makedirs(train_config['task_name'], exist_ok=True)

    with torch.no_grad():
        sample(accelerator, model, vae,
               dataset_config["latent_size"],
               scheduler,
               train_config,
               diffusion_model_config,
               diffusion_config,
               dataset_config,
               epoch_idx)
