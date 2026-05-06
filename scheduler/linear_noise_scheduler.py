import torch


class LinearNoiseScheduler:
    r"""
    Linear noise scheduler for DDPM-like diffusion.
    """

    def __init__(self, num_timesteps, beta_start, beta_end):
        self.num_timesteps = int(num_timesteps)
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)

        # Mimicking how compvis repo creates schedule
        betas = (torch.linspace(self.beta_start ** 0.5, self.beta_end ** 0.5, self.num_timesteps) ** 2)

        alphas = 1.0 - betas
        alpha_cum_prod = torch.cumprod(alphas, dim=0)

        # Store as 1D buffers on CPU by default; move/cast at extraction time
        self.betas = betas                  # (T,)
        self.alphas = alphas                # (T,)
        self.alpha_cum_prod = alpha_cum_prod  # (T,)

        self.sqrt_alpha_cum_prod = torch.sqrt(alpha_cum_prod)                 # (T,)
        self.sqrt_one_minus_alpha_cum_prod = torch.sqrt(1.0 - alpha_cum_prod) # (T,)

    def _extract(self, a: torch.Tensor, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """
        Extract coefficients at timesteps t and reshape for broadcasting.

        a: (T,) 1D
        t: () scalar long OR (B,) long
        x: (B, ...) tensor to match dtype/device and broadcast shape

        returns: (B, 1, 1, 1) (or (B, 1, 1, 1, ...) to match x.ndim)
        """
        if t.ndim == 0:
            t = t[None]  # (1,)
        t = t.to(device=x.device, dtype=torch.long)

        out = a.to(device=x.device, dtype=x.dtype).gather(0, t)  # (B,)
        # reshape to (B, 1, 1, 1, ...) with same ndim as x
        return out.view(-1, *([1] * (x.ndim - 1)))

    def add_noise(self, original: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """
        Forward diffusion: x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1-alpha_bar_t) * noise
        """
        sqrt_ab = self._extract(self.sqrt_alpha_cum_prod, t, original)
        sqrt_omab = self._extract(self.sqrt_one_minus_alpha_cum_prod, t, original)
        return sqrt_ab * original + sqrt_omab * noise

    def sample_prev_timestep(self, xt: torch.Tensor, noise_pred: torch.Tensor, t: torch.Tensor):
        """
        Reverse step: predict x0 and sample x_{t-1} given x_t and predicted noise.
        Works with t as scalar or (B,) vector.
        """
        # Coeffs with correct broadcast
        sqrt_ab = self._extract(self.sqrt_alpha_cum_prod, t, xt)
        sqrt_omab = self._extract(self.sqrt_one_minus_alpha_cum_prod, t, xt)

        betas_t = self._extract(self.betas, t, xt)
        alphas_t = self._extract(self.alphas, t, xt)
        alpha_bar_t = self._extract(self.alpha_cum_prod, t, xt)

        # Predict x0
        x0 = (xt - sqrt_omab * noise_pred) / torch.clamp(sqrt_ab, min=1e-12)
        x0 = torch.clamp(x0, -1.0, 1.0)

        # Mean of p(x_{t-1} | x_t)
        mean = xt - (betas_t * noise_pred) / torch.clamp(sqrt_omab, min=1e-12)
        mean = mean / torch.clamp(torch.sqrt(alphas_t), min=1e-12)

        # If t==0 -> return mean (no noise). Need to handle batch-wise.
        if t.ndim == 0:
            if int(t.item()) == 0:
                return mean, x0
        else:
            # mask where t==0
            if torch.all(t == 0):
                return mean, x0

        # Variance term for t>0
        # variance = beta_t * (1 - alpha_bar_{t-1}) / (1 - alpha_bar_t)
        # We need alpha_bar_{t-1}. For vector t, gather t-1 safely.
        t_minus_1 = t - 1
        alpha_bar_t_minus_1 = self._extract(self.alpha_cum_prod, t_minus_1, xt)

        variance = (1.0 - alpha_bar_t_minus_1) / torch.clamp((1.0 - alpha_bar_t), min=1e-12)
        variance = variance * betas_t
        sigma = torch.sqrt(torch.clamp(variance, min=0.0))

        z = torch.randn_like(xt)

        # If some elements have t==0 (rare in your loop), don't add noise there.
        if t.ndim != 0:
            mask0 = (t == 0).view(-1, *([1] * (xt.ndim - 1)))  # (B,1,1,1)
            xt_prev = mean + sigma * z
            xt_prev = torch.where(mask0, mean, xt_prev)
            return xt_prev, x0

        return mean + sigma * z, x0
