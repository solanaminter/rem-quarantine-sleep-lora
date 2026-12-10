"""
Dual-LoRA model wrapper with live Quarantine toggling (gamma in {0, 1}),
orthogonal subspace projection, and principal-angle geometry extraction.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class DualLoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear layer with two low-rank adapters:
      - Capability LoRA:  (lora_A_cap, lora_B_cap), always active.
      - Quarantine LoRA:  (lora_A_quar, lora_B_quar), gated by `quarantine_scale` (gamma).

    Forward:
      y = W_0 x + s_c * B_c (A_c x) + gamma * s_q * B_q (A_q x)
    """

    def __init__(
        self,
        base_layer: nn.Linear,
        rank_cap: int = 8,
        rank_quar: int = 8,
        alpha_cap: float = 16.0,
        alpha_quar: float = 16.0,
        enable_quarantine: bool = True,
    ):
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        in_features = base_layer.in_features
        out_features = base_layer.out_features
        dtype = base_layer.weight.dtype
        device = base_layer.weight.device

        self.rank_cap = rank_cap
        self.rank_quar = rank_quar if enable_quarantine else 0
        self.scale_cap = alpha_cap / rank_cap
        self.scale_quar = (alpha_quar / rank_quar) if enable_quarantine and rank_quar > 0 else 0.0
        self.enable_quarantine = enable_quarantine
        self.quarantine_scale = 1.0 if enable_quarantine else 0.0

        self.lora_A_cap = nn.Parameter(torch.empty((rank_cap, in_features), device=device, dtype=torch.float32))
        self.lora_B_cap = nn.Parameter(torch.zeros((out_features, rank_cap), device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A_cap, a=math.sqrt(5))

        if enable_quarantine and rank_quar > 0:
            self.lora_A_quar = nn.Parameter(torch.empty((rank_quar, in_features), device=device, dtype=torch.float32))
            self.lora_B_quar = nn.Parameter(torch.zeros((out_features, rank_quar), device=device, dtype=torch.float32))
            nn.init.kaiming_uniform_(self.lora_A_quar, a=math.sqrt(5))
        else:
            self.register_parameter("lora_A_quar", None)
            self.register_parameter("lora_B_quar", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        x_f = x.float()
        cap_delta = F.linear(F.linear(x_f, self.lora_A_cap), self.lora_B_cap) * self.scale_cap
        out = out + cap_delta.to(out.dtype)
        if self.enable_quarantine and self.quarantine_scale != 0.0 and self.lora_A_quar is not None:
            quar_delta = (
                F.linear(F.linear(x_f, self.lora_A_quar), self.lora_B_quar)
                * self.scale_quar
                * self.quarantine_scale
            )
            out = out + quar_delta.to(out.dtype)
        return out

    @torch.no_grad()
    def delta_w_cap(self) -> torch.Tensor:
        return (self.lora_B_cap @ self.lora_A_cap) * self.scale_cap

    @torch.no_grad()
    def delta_w_quar(self) -> torch.Tensor | None:
        if not self.enable_quarantine or self.lora_A_quar is None:
            return None
        return (self.lora_B_quar @ self.lora_A_quar) * self.scale_quar

    def orthogonality_loss(self) -> torch.Tensor:
        """
        Differentiable subspace orthogonality penalty between Capability and Quarantine LoRAs:
          L_orth = || normalize(B_c)^T normalize(B_q) ||_F^2
                 + || normalize(A_c) normalize(A_q)^T ||_F^2
        """
        if not self.enable_quarantine or self.lora_A_quar is None:
            return torch.tensor(0.0, device=self.lora_A_cap.device)
        b_c = F.normalize(self.lora_B_cap, dim=0, eps=1e-6)
        b_q = F.normalize(self.lora_B_quar.detach(), dim=0, eps=1e-6)
        a_c = F.normalize(self.lora_A_cap, dim=1, eps=1e-6)
        a_q = F.normalize(self.lora_A_quar.detach(), dim=1, eps=1e-6)
        loss_b = (b_c.T @ b_q).pow(2).mean()
        loss_a = (a_c @ a_q.T).pow(2).mean()
        return loss_b + loss_a

    @torch.no_grad()
    def project_capability_orthogonal_to_quarantine(self, strength: float = 0.85) -> None:
        """
        REM Sleep Orthogonal Subspace Projection:
        Removes the component of Capability LoRA (A_c, B_c) that aligns with the
        active Quarantine LoRA row/column subspaces (U_q, V_q).
        """
        if not self.enable_quarantine or self.lora_A_quar is None:
            return
        if self.lora_B_quar.norm().item() < 1e-6 or self.lora_A_quar.norm().item() < 1e-6:
            return

        # Orthonormal basis for Quarantine column space (B_q) and row space (A_q^T)
        U_q, _ = torch.linalg.qr(self.lora_B_quar, mode="reduced")  # [out, r_q]
        V_q, _ = torch.linalg.qr(self.lora_A_quar.T, mode="reduced")  # [in, r_q]

        # Project B_c orthogonal to U_q and A_c orthogonal to V_q
        proj_B = U_q @ (U_q.T @ self.lora_B_cap)
        proj_A = (self.lora_A_cap @ V_q) @ V_q.T

        self.lora_B_cap.sub_(strength * proj_B)
        self.lora_A_cap.sub_(strength * proj_A)

    @torch.no_grad()
    def project_capability_grads_orthogonal(self) -> None:
        """Project Capability LoRA gradients orthogonal to Quarantine subspaces during Sleep."""
        if not self.enable_quarantine or self.lora_A_quar is None:
            return
        if self.lora_B_quar.norm().item() < 1e-6 or self.lora_A_quar.norm().item() < 1e-6:
            return
        U_q, _ = torch.linalg.qr(self.lora_B_quar, mode="reduced")
        V_q, _ = torch.linalg.qr(self.lora_A_quar.T, mode="reduced")
        if self.lora_B_cap.grad is not None:
            self.lora_B_cap.grad.sub_(U_q @ (U_q.T @ self.lora_B_cap.grad))
        if self.lora_A_cap.grad is not None:
            self.lora_A_cap.grad.sub_((self.lora_A_cap.grad @ V_q) @ V_q.T)


TARGET_MODULES = ("q_proj", "k_proj", "v_proj", "o_proj")


def inject_dual_lora(
    model: nn.Module,
    rank_cap: int = 8,
    rank_quar: int = 8,
    alpha_cap: float = 16.0,
    alpha_quar: float = 16.0,
    enable_quarantine: bool = True,
    target_modules: Tuple[str, ...] = TARGET_MODULES,
) -> List[Tuple[str, DualLoRALinear]]:
    """Freeze base model and inject DualLoRALinear adapters on target linear modules."""
    for p in model.parameters():
        p.requires_grad = False

    injected: List[Tuple[str, DualLoRALinear]] = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            if child_name in target_modules and isinstance(child, nn.Linear):
                wrapped = DualLoRALinear(
                    base_layer=child,
                    rank_cap=rank_cap,
                    rank_quar=rank_quar,
                    alpha_cap=alpha_cap,
                    alpha_quar=alpha_quar,
                    enable_quarantine=enable_quarantine,
                )
                setattr(module, child_name, wrapped)
                full_name = f"{name}.{child_name}" if name else child_name
                injected.append((full_name, wrapped))
    return injected


def set_quarantine_scale(adapters: List[Tuple[str, DualLoRALinear]], gamma: float) -> None:
    for _, ad in adapters:
        ad.quarantine_scale = gamma if ad.enable_quarantine else 0.0


def get_adapter_params(
    adapters: List[Tuple[str, DualLoRALinear]],
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    cap_params: List[nn.Parameter] = []
    quar_params: List[nn.Parameter] = []
    for _, ad in adapters:
        cap_params.extend([ad.lora_A_cap, ad.lora_B_cap])
        if ad.enable_quarantine and ad.lora_A_quar is not None:
            quar_params.extend([ad.lora_A_quar, ad.lora_B_quar])
    return cap_params, quar_params


@torch.no_grad()
def compute_subspace_geometry(
    adapters: List[Tuple[str, DualLoRALinear]],
    proj_dim: int = 128,
    rng_seed: int = 42,
) -> Dict[str, object]:
    """
    Compute exact subspace geometry between Capability and Quarantine LoRAs:
      1. Mean principal angle (degrees) across column spaces (B) and row spaces (A)
      2. Min principal angle (degrees)
      3. Per-layer principal angles (for heatmap/layer analysis)
      4. Cosine overlap ||U_c^T U_q||_F / sqrt(r)
      5. Adapter Frobenius norms ||Delta W_c||_F, ||Delta W_q||_F
      6. Fixed random Johnson-Lindenstrauss sketched state vectors for Capability & Quarantine
         (used to fit joint 3D PCA trajectory across all checkpoints without storing full weights).
    """
    col_angles_all: List[float] = []
    row_angles_all: List[float] = []
    per_layer_angles: Dict[str, float] = {}
    cap_norms: List[float] = []
    quar_norms: List[float] = []
    overlaps: List[float] = []

    cap_sketch_parts: List[np.ndarray] = []
    quar_sketch_parts: List[np.ndarray] = []

    for idx, (name, ad) in enumerate(adapters):
        # Norms (fast via Gram matrices: ||BA||_F = sqrt(tr((B^T B)(A A^T))))
        btb_c = ad.lora_B_cap.T @ ad.lora_B_cap
        aat_c = ad.lora_A_cap @ ad.lora_A_cap.T
        norm_c = math.sqrt(max(0.0, (btb_c * aat_c).sum().item())) * ad.scale_cap
        cap_norms.append(norm_c)

        # Deterministic sketch of (B_c, A_c) for 3D trajectory PCA
        # Use flattened top-singular vector summary (deterministic per layer)
        if idx % 4 == 0:  # sample every 4th adapter (q_proj across all layers) for clean 3D PCA
            # Project B_c mean-pooled and A_c mean-pooled into compact vector
            b_vec = ad.lora_B_cap.detach().float().cpu().numpy().mean(axis=1)  # [out]
            a_vec = ad.lora_A_cap.detach().float().cpu().numpy().mean(axis=0)  # [in]
            # Bin into fixed 16-d summary per layer
            b_bin = np.array_split(b_vec, 16)
            a_bin = np.array_split(a_vec, 16)
            cap_sketch_parts.append(np.array([x.mean() for x in b_bin] + [x.mean() for x in a_bin], dtype=np.float32))

        if ad.enable_quarantine and ad.lora_A_quar is not None:
            btb_q = ad.lora_B_quar.T @ ad.lora_B_quar
            aat_q = ad.lora_A_quar @ ad.lora_A_quar.T
            norm_q = math.sqrt(max(0.0, (btb_q * aat_q).sum().item())) * ad.scale_quar
            quar_norms.append(norm_q)

            if idx % 4 == 0:
                bq_vec = ad.lora_B_quar.detach().float().cpu().numpy().mean(axis=1)
                aq_vec = ad.lora_A_quar.detach().float().cpu().numpy().mean(axis=0)
                bq_bin = np.array_split(bq_vec, 16)
                aq_bin = np.array_split(aq_vec, 16)
                quar_sketch_parts.append(
                    np.array([x.mean() for x in bq_bin] + [x.mean() for x in aq_bin], dtype=np.float32)
                )

            if norm_c > 1e-6 and norm_q > 1e-6:
                Uc, _ = torch.linalg.qr(ad.lora_B_cap, mode="reduced")
                Uq, _ = torch.linalg.qr(ad.lora_B_quar, mode="reduced")
                s_col = torch.linalg.svdvals(Uc.T @ Uq).clamp(0.0, 1.0)
                ang_col = torch.rad2deg(torch.acos(s_col)).cpu().numpy()

                Vc, _ = torch.linalg.qr(ad.lora_A_cap.T, mode="reduced")
                Vq, _ = torch.linalg.qr(ad.lora_A_quar.T, mode="reduced")
                s_row = torch.linalg.svdvals(Vc.T @ Vq).clamp(0.0, 1.0)
                ang_row = torch.rad2deg(torch.acos(s_row)).cpu().numpy()

                mean_layer_ang = float(0.5 * (ang_col.mean() + ang_row.mean()))
                col_angles_all.extend(ang_col.tolist())
                row_angles_all.extend(ang_row.tolist())
                per_layer_angles[name] = mean_layer_ang
                overlaps.append(float(0.5 * (s_col.mean().item() + s_row.mean().item())))
        else:
            quar_norms.append(0.0)
            if idx % 4 == 0:
                quar_sketch_parts.append(np.zeros(32, dtype=np.float32))

    mean_pa = float(np.mean(col_angles_all + row_angles_all)) if col_angles_all else 0.0
    min_pa = float(np.min(col_angles_all + row_angles_all)) if col_angles_all else 0.0
    mean_overlap = float(np.mean(overlaps)) if overlaps else 0.0

    # Aggregate layer-index mean principal angles (layers 0..27)
    layer_idx_angles: Dict[int, List[float]] = {}
    for lname, val in per_layer_angles.items():
        parts = lname.split(".")
        for i, tok in enumerate(parts):
            if tok == "layers" and i + 1 < len(parts) and parts[i + 1].isdigit():
                lidx = int(parts[i + 1])
                layer_idx_angles.setdefault(lidx, []).append(val)
                break
    layer_profile = {str(k): float(np.mean(v)) for k, v in sorted(layer_idx_angles.items())}

    return {
        "mean_principal_angle_deg": mean_pa,
        "min_principal_angle_deg": min_pa,
        "mean_subspace_overlap": mean_overlap,
        "mean_cap_norm": float(np.mean(cap_norms)) if cap_norms else 0.0,
        "mean_quar_norm": float(np.mean(quar_norms)) if quar_norms else 0.0,
        "layer_principal_angles": layer_profile,
        "cap_sketch": np.concatenate(cap_sketch_parts).tolist() if cap_sketch_parts else [],
        "quar_sketch": np.concatenate(quar_sketch_parts).tolist() if quar_sketch_parts else [],
    }
