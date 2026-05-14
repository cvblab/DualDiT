import argparse
import numpy as np
from tqdm import tqdm
import os
import torch
from torch.optim import Adam, AdamW
from torch.utils.data import DataLoader
from accelerate import Accelerator, DataLoaderConfiguration
from diffusers import AutoencoderKL
from utils.diffusion_utils import instantiate_from_config
from scheduler.linear_noise_scheduler import LinearNoiseScheduler
from torch.nn import SyncBatchNorm
import yaml
from torchvision import transforms
from PIL import Image
from copy import deepcopy
torch.cuda.empty_cache()
print(torch.__version__)
print()

def _to_nchw(x: torch.Tensor) -> torch.Tensor:
    """
    Asegura formato NCHW.
    - Si viene como NHWC (última dimensión pequeña 1/3/4), permuta.
    - Si ya viene NCHW, no toca.
    """
    if x.ndim != 4:
        return x
    if x.shape[-1] in (1, 2, 3, 4) and x.shape[1] not in (1, 2, 3, 4):
        return x.permute(0, 3, 1, 2).contiguous()
    return x


def _ensure_3ch(x: torch.Tensor) -> torch.Tensor:
    """Si C==1, repite a 3. Si C==3, deja. Si otra cosa, error explícito."""
    if x.ndim != 4:
        raise ValueError(f"Expected 4D tensor BCHW, got shape {tuple(x.shape)}")
    c = x.shape[1]
    if c == 1:
        return x.repeat(1, 3, 1, 1)
    if c == 3:
        return x
    raise ValueError(f"Expected 1 or 3 channels before VAE, got C={c} with shape {tuple(x.shape)}")


def _norm(x: torch.Tensor) -> torch.Tensor:
    """
    Muchos VAEs tipo SD esperan [-1,1].
    Si detectamos que está en [0,1], lo convertimos a [-1,1].
    Si ya parece estar en [-1,1], lo dejamos.
    """
    xmin = float(x.amin().detach().cpu())
    xmax = float(x.amax().detach().cpu())
    if 0.0 <= xmin and xmax <= 1.0:
        return x * 2.0 - 1.0
    return x

def update_ema(ema_model, model, beta=0.999):
    with torch.no_grad():
        for ema_p, model_p in zip(ema_model.parameters(), model.parameters()):
            ema_p.data.mul_(beta).add_(model_p.data, alpha=1-beta)

class TrainerDDPM:
    """
    Clase para entrenar un modelo Latent Diffusion Model (LDM).
    """
    def __init__(self, config_path: str):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

        self.accelerator = Accelerator(
            dataloader_config=DataLoaderConfiguration(split_batches=True),
            mixed_precision="no",
        )

        self._initialize_components()
        from sample_ddpm import infer_class_or_text_cond
        self.infer_class_or_text_cond_ddpm = infer_class_or_text_cond

    def _initialize_components(self):
        cfg = self.config

        num_workers = 0

        self.diffusion_config = cfg['diffusion_params']
        self.train_config = cfg['train_params']
        self.dataset_config = cfg['dataset_params']
        
        self.diffusion_model_config = cfg['ddpm']

        self.scheduler = LinearNoiseScheduler(
            num_timesteps=self.diffusion_config['num_timesteps'],
            beta_start=self.diffusion_config['beta_start'],
            beta_end=self.diffusion_config['beta_end'],
        )

        preprocess = transforms.Compose([
            transforms.Resize(self.dataset_config['params']['transform'], interpolation=Image.NEAREST),
        ])
        self.dataset_config['params']['transform'] = preprocess

        self.im_dataset = instantiate_from_config(self.dataset_config)
        self.data_loader = DataLoader(
            self.im_dataset,
            batch_size=self.train_config['batch_size'],
            shuffle=True,
            pin_memory=True,
            num_workers=num_workers,
        )
        self.data_loader = self.accelerator.prepare(self.data_loader)

        self.model = instantiate_from_config(self.diffusion_model_config)
        self.model = SyncBatchNorm.convert_sync_batchnorm(self.model)

        task_dir = self.train_config['task_name']
        os.makedirs(task_dir, exist_ok=True)

        yaml_txt_path = os.path.join(task_dir, "config_dump.txt")
        with open(yaml_txt_path, "w", encoding="utf-8") as f:
            f.write(f"# Trainer used: {self.__class__.__name__}\n\n")
            f.write(yaml.dump(self.config, default_flow_style=False))
                
        yaml_file_path = os.path.join(task_dir, "config_dump.yaml")
        with open(yaml_file_path, "w", encoding="utf-8") as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)

        ckpt_path = os.path.join(self.train_config['task_name'], self.train_config['ldm_ckpt_name'])
        if os.path.exists(ckpt_path) and self.train_config['resume_training']:
            print('Loaded ddpm checkpoint')
            state_dict = torch.load(ckpt_path, map_location="cpu")
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            self.model.load_state_dict(new_state_dict, strict=True)

        self.model = self.accelerator.prepare(self.model)

        # Opt
        self.optimizer = Adam(self.model.parameters(), lr=self.train_config['lr'])
        self.criterion = torch.nn.MSELoss()

        self.num_epochs = self.train_config['epochs']

    def train(self):
        torch.cuda.empty_cache()
        for epoch in range(self.num_epochs):
            self.model.train()
            torch.cuda.empty_cache()
            self.forward_epoch(epoch)

            if (epoch+1) % self.train_config["validate_epochs"] == 0:
                if self.accelerator.is_main_process:
                    with torch.no_grad():
                        self.forward_validation((epoch+1))

                if self.accelerator.is_main_process:
                    self.infer_class_or_text_cond_ddpm(self.config, self.accelerator, self.model, self.scheduler, (epoch+1))

    def forward_epoch(self, epoch: int):
        losses = []
        for batch in tqdm(self.data_loader, desc=f"Epoch {epoch + 1}/{self.num_epochs}"):
            loss = self.forward_batch(batch)
            losses.append(loss)

        avg_loss = np.mean(losses) if len(losses) else 0.0
        print(f'Epoch {epoch + 1} completed. Loss: {avg_loss:.4f}')

    def forward_batch(self, batch):
        self.optimizer.zero_grad()

        im = batch[0][0].float()
        mk = batch[0][1].float()
        labels = batch[1].long()

        im = _norm(im)
        mk = _norm(mk)

        # ---------------------
        # CFG label dropout
        # ---------------------
        num_classes = getattr(self.model, "num_classes", None)
        if num_classes is None:
            raise AttributeError("El modelo debe exponer `num_classes` para CFG.")

        null_label = torch.full_like(labels, fill_value=num_classes)

        p_uncond = self.train_config.get("p_uncond", 0.1)
        drop_mask = torch.rand(labels.shape, device=labels.device) < p_uncond

        labels_cf = torch.where(drop_mask, null_label, labels)

        # ---------------------

        x = torch.cat((im, mk), dim=1)
        x = x.float()

        noise = torch.randn_like(x, dtype=torch.float32)

        t = torch.randint(
            0,
            self.diffusion_config['num_timesteps'],
            (x.shape[0],),
            device=self.accelerator.device,
            dtype=torch.long
        )

        noisy_x = self.scheduler.add_noise(x, noise, t)

        noise_pred = self.model(noisy_x, t, labels_cf)

        loss = self.criterion(noise_pred.float(), noise)

        self.accelerator.backward(loss)
        self.optimizer.step()

        return float(loss.item())

    def forward_validation(self, epoch: int):
        best_model_path = os.path.join(self.train_config['task_name'], f'ddpm_{epoch}_ckpt.pth')
        torch.save(self.model.state_dict(), best_model_path)


class TrainerLDM:
    """
    Clase para entrenar un modelo Latent Diffusion Model (LDM).
    """


    def __init__(self, config_path: str):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

        self.accelerator = Accelerator(
            dataloader_config=DataLoaderConfiguration(split_batches=True),
            mixed_precision="no",
        )

        self._initialize_components()
        from sample_ldm import infer_class_or_text_cond
        self.infer_class_or_text_cond_ldm = infer_class_or_text_cond

    def _initialize_components(self):
        cfg = self.config

        num_workers = 0

        self.diffusion_config = cfg['diffusion_params']
        self.train_config = cfg['train_params']
        self.dataset_config = cfg['dataset_params']
        self.diffusion_model_config = cfg['unet']

        self.scheduler = LinearNoiseScheduler(
            num_timesteps=self.diffusion_config['num_timesteps'],
            beta_start=self.diffusion_config['beta_start'],
            beta_end=self.diffusion_config['beta_end'],
        )

        preprocess = transforms.Compose([
            transforms.Resize(self.dataset_config['params']['transform'], interpolation=Image.NEAREST),
        ])
        self.dataset_config['params']['transform'] = preprocess

        self.im_dataset = instantiate_from_config(self.dataset_config)
        self.data_loader = DataLoader(
            self.im_dataset,
            batch_size=self.train_config['batch_size'],
            shuffle=True,
            pin_memory=True,
            num_workers=num_workers,
        )
        self.data_loader = self.accelerator.prepare(self.data_loader)

        self.model = instantiate_from_config(self.diffusion_model_config)
        self.model = SyncBatchNorm.convert_sync_batchnorm(self.model)

        # ---------------------
        # EMA model
        # ---------------------
        self.ema = deepcopy(self.model)
        self.ema.to(self.accelerator.device)

        for p in self.ema.parameters():
            p.requires_grad_(False)

        self.ema.eval()

        task_dir = self.train_config['task_name']
        os.makedirs(task_dir, exist_ok=True)

        yaml_txt_path = os.path.join(task_dir, "config_dump.txt")
        with open(yaml_txt_path, "w", encoding="utf-8") as f:
            f.write(f"# Trainer used: {self.__class__.__name__}\n\n")
            f.write(yaml.dump(self.config, default_flow_style=False))

        yaml_file_path = os.path.join(task_dir, "config_dump.yaml")
        with open(yaml_file_path, "w", encoding="utf-8") as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)

        ckpt_path = os.path.join(self.train_config['task_name'], self.train_config['ldm_ckpt_name'])
        if os.path.exists(ckpt_path) and self.train_config['resume_training']:
            print('Loaded unet checkpoint')
            state_dict = torch.load(ckpt_path, map_location="cpu")
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            self.model.load_state_dict(new_state_dict, strict=True)

        self.model = self.accelerator.prepare(self.model)

        # VAE
        vae = AutoencoderKL.from_pretrained(
            "stabilityai/sd-vae-ft-ema",
            cache_dir="/workspace/.cache/huggingface"
        ).to(self.accelerator.device)
        vae.eval()
        for p in vae.parameters():
            p.requires_grad_(False)
        self.vae = self.accelerator.prepare(vae)

        # Opt
        self.optimizer = Adam(self.model.parameters(), lr=self.train_config['lr'])
        self.criterion = torch.nn.MSELoss()

        self.num_epochs = self.train_config['epochs']

    def train(self):
        torch.cuda.empty_cache()
        for epoch in range(self.num_epochs):
            self.model.train()
            torch.cuda.empty_cache()
            self.forward_epoch(epoch)

            if (epoch+1) % self.train_config["validate_epochs"] == 0:
                if self.accelerator.is_main_process:
                    with torch.no_grad():
                        self.forward_validation((epoch+1))


                if self.accelerator.is_main_process:
                    self.infer_class_or_text_cond_ldm(
                        self.config,
                        self.accelerator,
                        self.ema,
                        self.vae,
                        self.scheduler,
                        epoch + 1
                                        )

    def forward_epoch(self, epoch: int):
        losses = []
        for batch in tqdm(self.data_loader, desc=f"Epoch {epoch + 1}/{self.num_epochs}"):
            loss = self.forward_batch(batch)
            losses.append(loss)

        avg_loss = np.mean(losses) if len(losses) else 0.0
        print(f'Epoch {epoch + 1} completed. Loss: {avg_loss:.4f}')

    def forward_batch(self, batch):
        self.optimizer.zero_grad()
        is_multi_process = self.accelerator.num_processes > 1

        im = batch[0][0].float()
        mk = batch[0][1].float()
        labels = batch[1].long()

        im = _to_nchw(im)
        mk = _to_nchw(mk)

        im = _ensure_3ch(im)
        mk = _ensure_3ch(mk)

        im = _norm(im)
        mk = _norm(mk)

        num_classes = getattr(self.model, "num_classes", None)
        if num_classes is None:
            raise AttributeError("Tu UNet no expone `num_classes`. Ajusta aquí para leerlo de config.")
        num_classes = getattr(self.model, "num_classes", None)
        if num_classes is None:
            raise AttributeError("Tu UNet no expone `num_classes`.")


        null_label_id = num_classes - 1

        p_uncond = self.train_config.get("p_uncond", 0.1)
        drop_mask = torch.rand(labels.shape, device=labels.device) < p_uncond

        labels_cf = torch.where(
            drop_mask,
            torch.full_like(labels, fill_value=null_label_id),
            labels
        ).view(-1).long()

        labels_onehot = torch.nn.functional.one_hot(labels_cf, num_classes=num_classes).float()
        cond = {'class': labels_onehot}# shape = (batch_size, num_classes)

        latent_scale = float(self.vae.config.scaling_factor)

        im = im.float()
        mk = mk.float()

        if not self.dataset_config["load_latents"]:
            with torch.no_grad():
                if is_multi_process:
                    z_im = self.vae.module.encode(im).latent_dist.sample()
                    z_mk = self.vae.module.encode(mk).latent_dist.sample()
                else:
                    z_im = self.vae.encode(im).latent_dist.sample()
                    z_mk = self.vae.encode(mk).latent_dist.sample()

            z_im = z_im * latent_scale
            z_mk = z_mk * latent_scale
        else:
            z_im, z_mk = im, mk

        # Concat 
        x = torch.cat((z_im, z_mk), dim=1)

        x = x.float()
        noise = torch.randn_like(x, dtype=torch.float32)

        t = torch.randint(
            0,
            self.diffusion_config['num_timesteps'],
            (x.shape[0],),
            device=self.accelerator.device,
            dtype=torch.long
        )

        noisy_x = self.scheduler.add_noise(x, noise, t)

        noise_pred = self.model(noisy_x, t, cond)
        loss = self.criterion(noise_pred.float(), noise)

        self.accelerator.backward(loss)
        self.optimizer.step()

        # ---------------------
        # EMA update
        # ---------------------
        update_ema(self.ema, self.model)

        return float(loss.item())

    def forward_validation(self, epoch: int):
        best_model_path = os.path.join(self.train_config['task_name'], f'ldm_{epoch}_ckpt.pth')
        torch.save(self.model.state_dict(), best_model_path)
        ema_path = os.path.join(self.train_config['task_name'], f'ldm_ema_{epoch}_ckpt.pth')
        torch.save(self.ema.state_dict(), ema_path)


class TrainerDualDiT:

    def __init__(self, config_path: str):
        with open(config_path, 'r') as file:
            self.config = yaml.safe_load(file)

        self.accelerator = Accelerator(
            dataloader_config=DataLoaderConfiguration(split_batches=True),
            mixed_precision="no",
        )

        self._initialize_components()
        from sample_dit import infer_class_or_text_cond
        self.infer_class_or_text_cond_dit = infer_class_or_text_cond

    def _initialize_components(self):
        cfg = self.config
        num_workers = 0

        self.diffusion_config = cfg['diffusion_params']
        self.train_config = cfg['train_params']
        self.dataset_config = cfg['dataset_params']
        self.diffusion_model_config = cfg['dit']

        self.scheduler = LinearNoiseScheduler(
            num_timesteps=self.diffusion_config['num_timesteps'],
            beta_start=self.diffusion_config['beta_start'],
            beta_end=self.diffusion_config['beta_end'],
        )

        preprocess = transforms.Compose([
            transforms.Resize(self.dataset_config['params']['transform'], interpolation=Image.NEAREST),
        ])
        self.dataset_config['params']['transform'] = preprocess

        self.im_dataset = instantiate_from_config(self.dataset_config)
        self.data_loader = DataLoader(
            self.im_dataset,
            batch_size=self.train_config['batch_size'],
            shuffle=True,
            pin_memory=True,
            num_workers=num_workers,
        )
        self.data_loader = self.accelerator.prepare(self.data_loader)

        self.model = instantiate_from_config(self.diffusion_model_config)
        self.model = SyncBatchNorm.convert_sync_batchnorm(self.model)

        task_dir = self.train_config['task_name']
        os.makedirs(task_dir, exist_ok=True)

        yaml_txt_path = os.path.join(task_dir, "config_dump.txt")
        with open(yaml_txt_path, "w", encoding="utf-8") as f:
            f.write(f"# Trainer used: {self.__class__.__name__}\n\n")
            f.write(yaml.dump(self.config, default_flow_style=False))

        yaml_file_path = os.path.join(task_dir, "config_dump.yaml")
        with open(yaml_file_path, "w", encoding="utf-8") as f:
            yaml.dump(self.config, f, default_flow_style=False, allow_unicode=True)

        ckpt_path = os.path.join(task_dir, self.train_config['ldm_ckpt_name'])
        if os.path.exists(ckpt_path) and self.train_config['resume_training']:
            print('Loaded dit checkpoint')
            state_dict = torch.load(ckpt_path, map_location="cpu")
            new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
            self.model.load_state_dict(new_state_dict, strict=True)

        # ---------------------
        # EMA model
        # ---------------------
        self.ema = deepcopy(self.model)
        self.ema.to(self.accelerator.device) 
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.ema.eval()

        self.model = self.accelerator.prepare(self.model)

        # VAE
        vae = AutoencoderKL.from_pretrained(
            "stabilityai/sd-vae-ft-ema",
            cache_dir="/workspace/.cache/huggingface"
        ).to(self.accelerator.device)
        vae.eval()
        for p in vae.parameters():
            p.requires_grad_(False)
        self.vae = self.accelerator.prepare(vae)

        self.optimizer = AdamW(self.model.parameters(), lr=self.train_config['lr'])
        self.criterion = torch.nn.MSELoss()

        self.num_epochs = self.train_config['epochs']

    def train(self):
        torch.cuda.empty_cache()
        for epoch in range(self.num_epochs):
            self.model.train()
            torch.cuda.empty_cache()
            self.forward_epoch(epoch)

            if (epoch + 1) % self.train_config["validate_epochs"] == 0:
                if self.accelerator.is_main_process:
                    with torch.no_grad():
                        self.forward_validation(epoch + 1)

                if self.accelerator.is_main_process:
                    # Sampling con EMA
                    self.infer_class_or_text_cond_dit(
                        self.config,
                        self.accelerator,
                        self.ema,
                        self.vae,
                        self.scheduler,
                        epoch + 1
                    )

    def forward_epoch(self, epoch: int):
        losses = []
        for batch in tqdm(self.data_loader, desc=f"Epoch {epoch + 1}/{self.num_epochs}"):
            loss = self.forward_batch(batch)
            losses.append(loss)
        avg_loss = np.mean(losses) if len(losses) else 0.0
        print(f'Epoch {epoch + 1} completed. Loss: {avg_loss:.4f}')

    def forward_batch(self, batch):
        self.optimizer.zero_grad()
        is_multi_process = self.accelerator.num_processes > 1

        im = batch[0][0].float()
        mk = batch[0][1].float()
        labels = batch[1].long()

        im = _to_nchw(im)
        mk = _to_nchw(mk)

        im = _ensure_3ch(im)
        mk = _ensure_3ch(mk)

        im = _norm(im)
        mk = _norm(mk)

        y = labels
        null_label = torch.full_like(y, fill_value=self.model.num_classes)
        p_uncond = self.train_config.get("p_uncond", 0.1)
        drop_mask = (torch.rand(y.shape, device=y.device) < p_uncond)
        y_cf = torch.where(drop_mask, null_label, y)
        model_kwargs = dict(y=y_cf)

        latent_scale = float(self.vae.config.scaling_factor)

        if not self.dataset_config["load_latents"]:
            with torch.no_grad():
                if is_multi_process:
                    z_im = self.vae.module.encode(im).latent_dist.sample()
                    z_mk = self.vae.module.encode(mk).latent_dist.sample()
                else:
                    z_im = self.vae.encode(im).latent_dist.sample()
                    z_mk = self.vae.encode(mk).latent_dist.sample()
            z_im = z_im * latent_scale
            z_mk = z_mk * latent_scale
        else:
            z_im, z_mk = im, mk

        x = torch.cat((z_im, z_mk), dim=1)
        x = x.float()
        noise = torch.randn_like(x, dtype=torch.float32)
        t = torch.randint(
            0,
            self.diffusion_config['num_timesteps'],
            (x.shape[0],),
            device=self.accelerator.device,
            dtype=torch.long
        )
        noisy_x = self.scheduler.add_noise(x, noise, t)
        noise_pred = self.model(noisy_x, t, **model_kwargs)
        loss = self.criterion(noise_pred.float(), noise)

        self.accelerator.backward(loss)
        self.optimizer.step()

        # ---------------------
        # EMA update
        # ---------------------
        update_ema(self.ema, self.model)

        return float(loss.item())

    def forward_validation(self, epoch: int):
        # model_path = os.path.join(self.train_config['task_name'], f'dit_{epoch}_ckpt.pth')
        # torch.save(self.model.state_dict(), model_path)
        ema_path = os.path.join(self.train_config['task_name'], f'dit_ema_{epoch}_ckpt.pth')
        torch.save(self.ema.state_dict(), ema_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Training...')
    parser.add_argument('--config', dest='config_path',
                        default='/workspace/data/code/3_Generation/DiffusionFGarciaModels/config/sequoia.yaml', type=str)
    parser.add_argument('--model', dest='model_type', default='dualdit', type=str, choices=['ddpm', 'ldm', 'dualdit'], type=str)
    args = parser.parse_args()

    if args.model_type == 'ddpm':
        trainer = TrainerDDPM(args.config_path)
    elif args.model_type == 'ldm':
        trainer = TrainerLDM(args.config_path)
    elif args.model_type == 'dualdit':
        trainer = TrainerDualDiT(args.config_path)
    trainer.train()
