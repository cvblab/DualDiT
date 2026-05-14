import os
import torch
from torchvision.utils import make_grid
from tqdm import tqdm
from scheduler.linear_noise_scheduler import LinearNoiseScheduler
from utils.config_utils import get_config_value
import matplotlib.pyplot as plt
from torch import nn
from accelerate import Accelerator


def sample(accelerator: Accelerator,
           model: nn.Module,
           image_size: int,
           scheduler: LinearNoiseScheduler,
           train_config: dict,
           diffusion_model_config: dict,
           diffusion_config: dict,
           dataset_config: dict,
           epoch_idx: int):

    model.eval()
    device = accelerator.device

    # ===============================
    # 1) Initial noise in image space
    # ===============================
    B = train_config["num_samples"]
    C = 2
    H = image_size
    W = image_size // 2

    xt = torch.randn((B, C, H, W), device=device, dtype=torch.float32)

    # ===============================
    # 2) Class conditioning 
    # ===============================
    num_classes = train_config['num_classes']   # solo clases reales
    sample_classes = torch.randint(0, num_classes, (B,), device=device, dtype=torch.long)
    null_label = torch.full_like(sample_classes, fill_value=num_classes)

    print('Generating images for classes:', sample_classes.detach().cpu().tolist())

    # ===============================
    # 3) Reverse diffusion
    # ===============================
    cf_guidance_scale = float(get_config_value(train_config, 'cf_guidance_scale', 4.0))
    T = diffusion_config['num_timesteps']

    with torch.no_grad():
        for i in tqdm(reversed(range(T)), total=T):
            t_i = torch.full((B,), i, device=device, dtype=torch.long)

            eps_cond = model(xt, t_i, sample_classes)

            if cf_guidance_scale > 1.0:
                eps_uncond = model(xt, t_i, null_label)
                eps = eps_uncond + cf_guidance_scale * (eps_cond - eps_uncond)
            else:
                eps = eps_cond

            xt_f = xt.float()
            eps_f = eps.float()
            xt, _ = scheduler.sample_prev_timestep(xt_f, eps_f, t_i)

    # ===============================
    # 4) Clamp to [-1,1] and convert to [0,1]
    # ===============================
    xt = torch.clamp(xt, -1., 1.).detach().cpu()
    xt = (xt + 1) / 2

    ims = xt[:, 0:1, :, :]
    mks = xt[:, 1:2, :, :]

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

    for idx in range(B):
        label = sample_classes[idx].item()
        row, col = divmod(idx, nrow)
        x_offset = col * ims.shape[3] + ims.shape[3] // 2
        y_offset = row * ims.shape[2] - 10
        axes.text(
            x_offset, y_offset, str(label),
            color="white", fontsize=10, ha="center", va="bottom",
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
                            scheduler: LinearNoiseScheduler,
                            epoch_idx: int):

    diffusion_config = config['diffusion_params']
    dataset_config = config['dataset_params']
    diffusion_model_config = config['ddpm']
    train_config = config['train_params']

    if not os.path.exists(train_config['task_name']):
        os.makedirs(train_config['task_name'], exist_ok=True)

    image_size = diffusion_model_config["params"]["image_size"]

    with torch.no_grad():
        sample(accelerator, model,
               image_size,
               scheduler,
               train_config,
               diffusion_model_config,
               diffusion_config,
               dataset_config,
               epoch_idx)