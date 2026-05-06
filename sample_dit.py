import os
import torch
from torchvision.utils import make_grid
from tqdm import tqdm
from scheduler.linear_noise_scheduler import LinearNoiseScheduler
from utils.config_utils import get_config_value
import matplotlib.pyplot as plt
from torch import nn
from accelerate import Accelerator
 

def sample(
    accelerator: Accelerator,
    model: nn.Module,
    vae: nn.Module,
    scheduler: LinearNoiseScheduler,
    train_config: dict,
    diffusion_config: dict,
    dataset_config: dict,
    epoch_idx: int
):
    model.eval()
    vae.eval()
    device = accelerator.device

    # ===============================
    # 1) Inicializar ruido
    # ===============================
    B = train_config["num_samples"]
    H, W = dataset_config["latent_h"], dataset_config["latent_w"]
    z_ch = dataset_config["z_channels"]
    xt = torch.randn((B, z_ch, H, W), device=device, dtype=torch.float32)

    # ===============================
    # 2) Condición de clase
    # ===============================
    num_classes = model.num_classes
    sample_classes = torch.randint(0, num_classes, (B,), device=device, dtype=torch.long)
    class_labels = train_config["class_labels"]
    null_label = torch.full_like(sample_classes, fill_value=num_classes)

    y_cond, y_uncond = sample_classes, null_label

    print(f"Generando imágenes para clases: {sample_classes.cpu().tolist()}")

    # ===============================
    # 3) Reverse diffusion
    # ===============================
    cf_guidance_scale = float(get_config_value(train_config, "cf_guidance_scale", 4.0))
    T = diffusion_config["num_timesteps"]

    with torch.no_grad():
        for i in tqdm(reversed(range(T)), total=T):
            t_i = torch.full((B,), i, device=device, dtype=torch.long)

            with accelerator.autocast():
                eps_cond = model(xt, t_i, y_cond)
                if cf_guidance_scale > 1.0:
                    eps_uncond = model(xt, t_i, y_uncond)
                    eps = eps_uncond + cf_guidance_scale * (eps_cond - eps_uncond)
                else:
                    eps = eps_cond

            # Checks NaN / Inf
            if torch.isnan(eps).any() or torch.isinf(eps).any():
                mn, mx = eps.nan_to_num().amin().item(), eps.nan_to_num().amax().item()
                print(f"⚠️ NaN/Inf en eps en step {i}. Range approx: [{mn:.4f}, {mx:.4f}]")
                break
            if torch.isnan(xt).any() or torch.isinf(xt).any():
                mn, mx = xt.nan_to_num().amin().item(), xt.nan_to_num().amax().item()
                print(f"⚠️ NaN/Inf en xt antes del scheduler en step {i}. Range approx: [{mn:.4f}, {mx:.4f}]")
                break

            xt_f, eps_f = xt.float(), eps.float()
            xt_new, x0_pred = scheduler.sample_prev_timestep(xt_f, eps_f, t_i)

            if torch.isnan(xt_new).any() or torch.isinf(xt_new).any():
                mn, mx = xt_new.nan_to_num().amin().item(), xt_new.nan_to_num().amax().item()
                print(f"⚠️ NaN/Inf en xt después del scheduler en step {i}. Range approx: [{mn:.4f}, {mx:.4f}]")
                break

            xt = xt_new

    # ===============================
    # 4) Decodificación VAE
    # ===============================
    latent_scale = float(vae.config.scaling_factor)
    with torch.no_grad():
        if xt.shape[1] != 8:
            raise ValueError(f"Se esperaban 8 canales (img+mask), pero xt tiene {xt.shape[1]}")

        z_img = xt[:, :4, :, :] / latent_scale
        z_mk = xt[:, 4:, :, :] / latent_scale

        if hasattr(vae, "module"):
            ims = vae.module.decode(z_img).sample
            mks = vae.module.decode(z_mk).sample
        else:
            ims = vae.decode(z_img).sample
            mks = vae.decode(z_mk).sample

    ims = torch.clamp(ims[:, 0:1, :, :], -1., 1.).cpu()
    mks = torch.clamp(mks[:, 0:1, :, :], -1., 1.).cpu()
    ims = (ims + 1) / 2
    mks = (mks + 1) / 2

    # ===============================
    # 5) Guardado de grids
    # ===============================
    nrow = 2
    output_dir = os.path.join(train_config['task_name'], "cond_class_samples")
    os.makedirs(output_dir, exist_ok=True)

    # Imagen
    grid = make_grid(ims, nrow=nrow)
    grid_np = grid.permute(1, 2, 0).numpy()
    fig, ax = plt.subplots(figsize=(12, 12))
    ax.imshow(grid_np)
    ax.axis("off")
    _, _, HH, WW = ims.shape
    for idx in range(B):
        label = class_labels[sample_classes[idx].item()]
        row, col = divmod(idx, nrow)
        ax.text(col*WW+WW//2, row*HH-10, label, color="white", fontsize=10, ha="center", va="bottom", backgroundcolor="black")
    fig.savefig(os.path.join(output_dir, f"x{epoch_idx}_grid.png"), bbox_inches="tight")
    plt.close(fig)

    # Máscara
    grid_mask = make_grid(mks, nrow=nrow)
    grid_mask_np = grid_mask.permute(1, 2, 0).numpy()
    fig2, ax2 = plt.subplots(figsize=(12, 12))
    ax2.imshow(grid_mask_np)
    ax2.axis("off")
    fig2.savefig(os.path.join(output_dir, f"x{epoch_idx}_grid_mask.png"), bbox_inches="tight")
    plt.close(fig2)


def infer_class_or_text_cond(config, accelerator, model, vae, scheduler, epoch_idx):
    diffusion_config = config['diffusion_params']
    dataset_config = config['dataset_params']
    train_config = config['train_params']

    if not os.path.exists(train_config['task_name']):
        os.makedirs(train_config['task_name'], exist_ok=True)

    with torch.no_grad():
        sample(
            accelerator, model, vae, scheduler,
            train_config, diffusion_config, dataset_config, epoch_idx
        )