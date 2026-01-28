import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


# ==================== AAPL / RICL Optimized Implementation ====================

def get_aapl_training_config(epoch, total_epochs, num_interp=3, beta=1.0, grad_guide_start=0.0):

    progress = epoch / total_epochs
    use_gradient_guide = progress >= grad_guide_start

    return {
        'num_interp': num_interp,
        'use_gradient_guide': use_gradient_guide,
        'beta': beta
    }


def compute_ricl_loss_aapl(model, inputs_clean, inputs_adv,
                           num_interp=3, epoch=1, total_epochs=1000,
                           use_gradient_guide=True, bn_name_adv='pgd',
                           num_probe=5):  # <--- Added num_probe argument

    batch_size = inputs_clean.size(0)
    device = inputs_clean.device
    diagnostics = {}


    model.eval()
    with torch.no_grad():
        z_clean = extract_features(model, inputs_clean, 'normal')
        z_adv = extract_features(model, inputs_adv, bn_name_adv)

        z_clean_norm = F.normalize(z_clean, dim=1, p=2)
        z_adv_norm = F.normalize(z_adv, dim=1, p=2)

    if use_gradient_guide:

        lambdas = adaptive_lambda_sampling(
            model, inputs_clean, inputs_adv, num_interp, batch_size,
            num_probe=num_probe # <--- Pass num_probe
        )
        diagnostics['sampling'] = 'grad'
    else:
        lambdas_dist = torch.distributions.Beta(3.0, 3.0)
        lambdas = lambdas_dist.sample((batch_size, num_interp)).to(device)
        diagnostics['sampling'] = 'beta'


    lambdas_view = lambdas.view(batch_size, num_interp, 1, 1, 1)

    inputs_clean_exp = inputs_clean.unsqueeze(1)
    inputs_adv_exp = inputs_adv.unsqueeze(1)

    inputs_interp = (lambdas_view * inputs_clean_exp + (1 - lambdas_view) * inputs_adv_exp)

    inputs_interp = inputs_interp.view(batch_size * num_interp, *inputs_clean.shape[1:])


    with torch.no_grad():
        z_interp_target = slerp_batch(z_clean_norm, z_adv_norm, lambdas)
        z_interp_target = z_interp_target.view(batch_size * num_interp, -1)


    model.train()
    features_interp = extract_features(model, inputs_interp, 'normal')
    z_interp_student = F.normalize(features_interp, dim=1, p=2)


    cosine_sim = (z_interp_student * z_interp_target).sum(dim=1)
    loss_per_sample = 1 - cosine_sim


    lambdas_flat = lambdas.view(-1)
    weights = 1 - 4 * (lambdas_flat - 0.5) ** 2


    loss_ricl = (loss_per_sample * weights).mean()

    return loss_ricl, diagnostics


def slerp_batch(z_start, z_end, lambdas):
    """
    Batch Spherical Linear Interpolation
    z_start, z_end: [B, D] (Normalized)
    lambdas: [B, num_interp]
    Returns: [B, num_interp, D]
    """

    z_start = z_start.unsqueeze(1)
    z_end = z_end.unsqueeze(1)


    dot = (z_start * z_end).sum(dim=-1, keepdim=True)  # [B, 1, 1]
    dot = torch.clamp(dot, -1.0, 1.0)
    theta = torch.acos(dot)

    sin_theta = torch.sin(theta)


    epsilon = 1e-6
    lambdas = lambdas.unsqueeze(-1)  # [B, num_interp, 1]

    scale0 = torch.sin((1 - lambdas) * theta) / (sin_theta + epsilon)
    scale1 = torch.sin(lambdas * theta) / (sin_theta + epsilon)

    z_interp = scale0 * z_start + scale1 * z_end


    mask = sin_theta < epsilon
    if mask.any():
        linear_interp = (1 - lambdas) * z_start + lambdas * z_end
        mask = mask.expand_as(z_interp)
        z_interp = torch.where(mask, linear_interp, z_interp)

    return F.normalize(z_interp, dim=-1)


def adaptive_lambda_sampling(model, inputs_clean, inputs_adv, num_interp, batch_size, num_probe=5):
    """
    Gradient-guided sampling: Find interpolation points where the model's
    representation changes most drastically (highest gradient).
    """
    device = inputs_clean.device

    probe_lambdas = torch.linspace(0.1, 0.9, num_probe, device=device)
    vulnerability_scores = torch.zeros(batch_size, num_probe, device=device)


    training_state = model.training
    model.eval()

    with torch.enable_grad():
        for i, lam in enumerate(probe_lambdas):

            x_probe = lam * inputs_clean + (1 - lam) * inputs_adv
            x_probe.detach_()
            x_probe.requires_grad_(True)


            z_probe = extract_features(model, x_probe, 'normal')


            grad_outputs = torch.ones_like(z_probe)
            grads = torch.autograd.grad(z_probe, x_probe, grad_outputs, create_graph=False)[0]

            # [B, C, H, W] -> [B]
            vulnerability_scores[:, i] = grads.view(batch_size, -1).norm(dim=1)


    model.train(training_state)


    vulnerability_probs = F.softmax(vulnerability_scores / 0.1, dim=1)
    lambdas = torch.zeros(batch_size, num_interp, device=device)


    for b in range(batch_size):
        indices = torch.multinomial(vulnerability_probs[b], num_interp, replacement=True)
        sampled_vals = probe_lambdas[indices]

        noise = torch.randn(num_interp, device=device) * 0.05
        lambdas[b] = torch.clamp(sampled_vals + noise, 0.05, 0.95)

    return lambdas


def extract_features(model, inputs, bn_name):
    """
    Helper to extract features using the full model (including Projection Head).
    Compared to original com_grad.py, this DOES NOT remove the FC layer.
    """

    if hasattr(model, 'module'):
        real_model = model.module
    else:
        real_model = model


    try:
        features = real_model(inputs, bn_name)
    except TypeError:

        features = real_model(inputs)

    return features