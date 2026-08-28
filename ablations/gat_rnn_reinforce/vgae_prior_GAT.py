# vgae_prior_GAT.py GCN GAT VGAEPrior
from __future__ import annotations
from typing import Optional, Dict, Union, Tuple
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

Tensor = torch.Tensor


# =============== Utils ===============
def _as_float_adj(A: Tensor) -> Tensor:
    """A: (B,N,N) bool/float -> float(0/1)"""
    if A.dtype == torch.bool:
        return A.float()
    return (A > 0).float() if A.is_floating_point() else A.float()


def _build_mask_mat(node_mask: Optional[Tensor], N: int, device, dtype) -> Optional[Tensor]:
    """node_mask: (B,N) -> mask_mat: (B,N,N)"""
    if node_mask is None:
        return None
    nm = (node_mask > 0.5).to(dtype=dtype)
    return nm.unsqueeze(2) * nm.unsqueeze(1)  # (B,N,N)


def normalize_adj(A: Tensor, node_mask: Optional[Tensor] = None) -> Tensor:
    """
    A_norm = D^{-1/2} (A + I) D^{-1/2}
    - supports A / clamp 0/1
    - padding
    """
    B, N, _ = A.shape
    device = A.device
    dtype = torch.float32 if not A.is_floating_point() else A.dtype

    Af = _as_float_adj(A).to(dtype=dtype)

    # padding
    mask_mat = _build_mask_mat(node_mask, N, device, dtype)
    if mask_mat is not None:
        Af = Af * mask_mat

    # translated comment
    if node_mask is None:
        I = torch.eye(N, device=device, dtype=dtype).unsqueeze(0).expand(B, -1, -1)
    else:
        nm = (node_mask > 0.5).to(dtype=dtype)
        I = torch.diag_embed(nm).to(dtype=dtype)  # (B,N,N)

    A_hat = (Af + I).clamp(0.0, 1.0)

    D = A_hat.sum(dim=-1, keepdim=True).clamp_min(1e-6)     # (B,N,1)
    D_inv_sqrt = D.pow(-0.5)
    A_norm = D_inv_sqrt * A_hat * D_inv_sqrt.transpose(1, 2)  # (B,N,N)

    # padding
    if mask_mat is not None:
        A_norm = A_norm * mask_mat
    return A_norm

# =============== 真正的 GAT Encoder ===============
class GATLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.1, concat: bool = True):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.concat = concat
        
        # 线性映射
        self.lin = nn.Linear(in_dim, heads * out_dim, bias=False)
        # 注意力参数
        self.attn_l = nn.Parameter(torch.Tensor(1, 1, heads, out_dim))
        self.attn_r = nn.Parameter(torch.Tensor(1, 1, heads, out_dim))
        
        self.dropout = nn.Dropout(dropout)
        self.leaky_relu = nn.LeakyReLU(0.2)
        
        if self.concat:
            self.bn = nn.BatchNorm1d(heads * out_dim)
        else:
            self.bn = nn.BatchNorm1d(out_dim)
            
        self.last_alphas = None # 用于缓存注意力权重
        
        nn.init.xavier_uniform_(self.attn_l)
        nn.init.xavier_uniform_(self.attn_r)

    def forward(self, x: Tensor, A: Tensor, mask: Optional[Tensor]) -> Tensor:
        B, N, _ = x.shape
        # 1. 线性投影: (B, N, heads, out_dim)
        h = self.lin(x).view(B, N, self.heads, self.out_dim)
        
        # 2. 计算注意力分数
        f_l = (h * self.attn_l).sum(dim=-1) # (B, N, heads)
        f_r = (h * self.attn_r).sum(dim=-1) # (B, N, heads)
        # 广播相加得到 logits: (B, N, N, heads)
        logits = f_l.unsqueeze(2) + f_r.unsqueeze(1)
        logits = self.leaky_relu(logits)

        # 3. 掩码处理 (只看有化学键的邻居，且必须包含自己)
        # 增加自连接 (Self-loops)，让原子能看到自己！
        I = torch.eye(N, device=A.device, dtype=A.dtype).unsqueeze(0)
        A_with_self = (A + I).clamp(0.0, 1.0)
        
        adj_mask = A_with_self.unsqueeze(-1).expand(-1, -1, -1, self.heads)
        if mask is not None:
            m_mat = mask.unsqueeze(2) * mask.unsqueeze(1)
            adj_mask = adj_mask * m_mat.unsqueeze(-1)
        
        
        # 把没有连接的地方设为负无穷，Softmax 后变成 0
        logits = logits.masked_fill(adj_mask == 0, -1e9)
        
        # 4. Softmax 得到注意力系数
        alphas = torch.softmax(logits, dim=2)
        alphas = self.dropout(alphas)
        self.last_alphas = alphas.detach()
        
        # 5. 聚合邻居信息
        # alphas: (B, N, N, heads), h: (B, N, heads, out_dim)
        h_out = torch.einsum('bijh,bjhd->bihd', alphas, h)
        
        # 6. 多头合并
        if self.concat:
            out = h_out.reshape(B, N, self.heads * self.out_dim)
        else:
            out = h_out.mean(dim=2) # 最后一层通常做平均而不是拼接
            
        out = self.bn(out.view(-1, out.size(-1))).view(B, N, -1)
        out = F.elu(out)
        
        if mask is not None:
            out = out * mask.unsqueeze(-1)
        return out


class VGAE(nn.Module):
    # 注意：这里兼容了 train_vgae_ref2.py 里的 x_dim/h_dim 命名
    def __init__(self, in_dim: int = 35, hidden_dim: int = 128, z_dim: int = 16,
                 layers: int = 2, dropout: float = 0.1, heads: int = 4,
                 logvar_min: float = -10.0, logvar_max: float = 10.0,
                 x_dim=None, h_dim=None, heads_hidden=None, attn_dropout=None):
        super().__init__()
        # 兼容参数名
        self.in_dim = int(x_dim if x_dim is not None else in_dim)
        self.hidden_dim = int(h_dim if h_dim is not None else hidden_dim)
        self.z_dim = int(z_dim)
        self.layers = int(layers)
        self.dropout = float(attn_dropout if attn_dropout is not None else dropout)
        self.heads = int(heads_hidden if heads_hidden is not None else heads)
        self.logvar_min = float(logvar_min)
        self.logvar_max = float(logvar_max)

        # 依然叫 gcn，防止破坏原代码里加载权重的正则匹配逻辑
        gcn = []
        d = self.in_dim
        for i in range(self.layers):
            is_last = (i == self.layers - 1)
            concat = not is_last # 中间层拼接多头，最后一层平均多头
            gcn.append(GATLayer(d, self.hidden_dim, heads=self.heads, dropout=self.dropout, concat=concat))
            d = self.hidden_dim * self.heads if concat else self.hidden_dim
            
        self.gcn = nn.ModuleList(gcn)

        self.mu = nn.Linear(self.hidden_dim, self.z_dim)
        self.logvar = nn.Linear(self.hidden_dim, self.z_dim)

    def encode(self, X: Tensor, A: Tensor, node_mask: Optional[Tensor] = None,
               return_alpha: bool = False):
        h = X
        last_alphas = None
        for layer in self.gcn:
            h = layer(h, A, node_mask)
            last_alphas = layer.last_alphas

        mu = self.mu(h)
        logvar = self.logvar(h).clamp(min=self.logvar_min, max=self.logvar_max)

        if return_alpha:
            if last_alphas is not None:
                # 对多头注意力取平均，返回 (B, N, N)
                mean_alpha = last_alphas.mean(dim=-1)
            else:
                mean_alpha = A
            alphas: Dict[str, Tensor] = {"h": mean_alpha, "mu": mean_alpha, "logvar": mean_alpha}
            return mu, logvar, alphas
        return mu, logvar

    @staticmethod
    def reparameterize(mu: Tensor, logvar: Tensor) -> Tensor:
        eps = torch.randn_like(mu)
        return mu + torch.exp(0.5 * logvar) * eps

    @staticmethod
    def decode_adj(Z: Tensor) -> Tensor:
        return torch.bmm(Z, Z.transpose(1, 2))

# =============== Optional pooling (same API as GAT wrapper) ===============
class AttnPool(nn.Module):
    """
    alpha_i = softmax(gate(z_i)) z_graph = _i alpha_i z_i
    GAT default
    """
    def __init__(self, z_dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(z_dim, z_dim), nn.Tanh(),
            nn.Linear(z_dim, 1)
        )

    def forward(self, Z: Tensor, node_mask: Optional[Tensor] = None):
        e = self.gate(Z).squeeze(-1)  # (B,N)
        if node_mask is not None:
            neg_inf = (~(node_mask > 0.5)).float() * 1e9
            e = e - neg_inf
        alpha = torch.softmax(e, dim=1)  # (B,N)
        if node_mask is not None:
            alpha = alpha * (node_mask > 0.5).float()
            alpha = alpha / alpha.sum(dim=1, keepdim=True).clamp_min(1e-9)
        z_graph = (Z * alpha.unsqueeze(-1)).sum(dim=1)  # (B,D)
        return z_graph, alpha


# =============== Wrapper: VGAEPrior (API-compatible) ===============
class VGAEPrior(nn.Module):
    """
    GAT VGAEPrior
      - sample_z(batch_size, n_nodes, device) -> (B,n_nodes,z_dim)
      - pool_graph_z(mu, mask) -> (B,z_dim)
      - encode_graph_level(X,A,node_mask,return_alpha)
      - load_from_ckpt(ckpt_path, strict='auto') train_vgae_ref2.py ckpt
    enhanced
      - load_from_ckpt ckpt meta/ automatic encoder RL parameter shape mismatch
    """
    def __init__(self,
                 z_dim: int = 16,
                 max_nodes: int = 72,
                 hidden: int = 128,
                 in_dim: int = 35,
                 layers: int = 2,
                 dropout: float = 0.1,
                 heads: int = 4,
                 heads_hidden=None,
                 attn_dropout=None,
                 use_attn_pool: bool = False,
                 **kwargs):
        super().__init__()
        heads_val = int(heads_hidden if heads_hidden is not None else heads)
        attn_dropout_val = float(attn_dropout if attn_dropout is not None else dropout)
        self.vgae = VGAE(
            in_dim=in_dim,
            hidden_dim=hidden,
            z_dim=z_dim,
            layers=layers,
            dropout=attn_dropout_val,
            heads=heads_val,
        )
        self.z_dim = int(z_dim)
        self.max_nodes = int(max_nodes)
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.layers = int(layers)
        self.dropout = float(attn_dropout_val)
        self.attn_dropout = float(attn_dropout_val)
        self.heads = int(heads_val)

        self.use_attn_pool = bool(use_attn_pool)
        self.attn_pool = AttnPool(self.z_dim) if self.use_attn_pool else None

        # stub/ script optional
        self.expected_in_dim = self.in_dim

    # translated comment
    def sample_z(self, batch_size: int = 1, n_nodes: int = 1, device=None) -> Tensor:
        if device is None:
            device = next(self.parameters()).device
        return torch.randn(batch_size, n_nodes, self.z_dim, device=device)

    @staticmethod
    def pool_graph_z(mu: Tensor, mask: Optional[Tensor] = None) -> Tensor:
        if mask is None:
            return mu.mean(1)
        denom = mask.sum(1, keepdim=True).clamp_min(1.0)
        return (mu * mask.unsqueeze(-1)).sum(1) / denom

    def calculate_euclidean_distance(self, mu_1: Tensor, mu_2: Tensor) -> Tensor:
        diff = mu_1 - mu_2
        return torch.norm(diff, p=2, dim=-1)

    def encode_graph_level(self, X: Tensor, A: Tensor,
                           node_mask: Optional[Tensor] = None,
                           return_alpha: bool = False):
        """
        GAT
          return_alpha=False:  (z_graph, mu, logvar)
          return_alpha=True :  (z_graph, mu, logvar, alphas_dict)
        """
        if return_alpha:
            mu, logvar, alphas = self.vgae.encode(X, A, node_mask=node_mask, return_alpha=True)
        else:
            mu, logvar = self.vgae.encode(X, A, node_mask=node_mask, return_alpha=False)
            alphas = None

        if self.attn_pool is None:
            z_graph = self.pool_graph_z(mu, node_mask)
            alpha_pool = None
        else:
            z_graph, alpha_pool = self.attn_pool(mu, node_mask)

        if return_alpha:
            if alpha_pool is not None and isinstance(alphas, dict):
                alphas = {**alphas, "pool": alpha_pool}
            return z_graph, mu, logvar, alphas
        return z_graph, mu, logvar

    # ------- ckpt -------
    @staticmethod
    def _infer_arch_from_vgae_sd(
        vgae_sd: Dict,
    ) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int], Optional[int]]:
        """
        vgae state_dict (in_dim, hidden, z_dim, layers, heads)
        """
        in_dim = hidden = z_dim = layers = heads = None

        for k, v in vgae_sd.items():
            if not hasattr(v, "shape"):
                continue
            if re.match(r"^gcn\.0\.attn_l$", str(k)):
                shp = tuple(v.shape)
                if len(shp) == 4:
                    heads = int(shp[2])
                    hidden = int(shp[3])
                break

        # gcn.0.lin.weight: [hidden, in_dim]
        for k, v in vgae_sd.items():
            if not hasattr(v, "shape"):
                continue
            if re.match(r"^gcn\.\d+\.lin\.weight$", str(k)):
                shp = tuple(v.shape)
                if len(shp) == 2:
                    if hidden is None:
                        out_dim = int(shp[0])
                        hidden = int(out_dim // heads) if (heads and out_dim % heads == 0) else out_dim
                    in_dim = int(shp[1])
                break

        # mu.weight: [z_dim, hidden]
        for k, v in vgae_sd.items():
            if not hasattr(v, "shape"):
                continue
            if str(k) == "mu.weight":
                shp = tuple(v.shape)
                if len(shp) == 2:
                    z_dim = int(shp[0])
                    # hidden
                break

        # layers: max index in gcn.<i>.*
        idxs = []
        for k in vgae_sd.keys():
            m = re.match(r"^gcn\.(\d+)\.", str(k))
            if m:
                idxs.append(int(m.group(1)))
        if idxs:
            layers = int(max(idxs) + 1)

        return in_dim, hidden, z_dim, layers, heads

    def _rebuild(self, in_dim: int, hidden: int, z_dim: int, layers: int,
                 heads: Optional[int] = None,
                 dropout: Optional[float] = None):
        """
        encoder RL parameter shape mismatch
        """
        if heads is None:
            heads = self.heads
        if dropout is None:
            dropout = self.attn_dropout
        self.vgae = VGAE(in_dim=in_dim, hidden_dim=hidden, z_dim=z_dim,
                         layers=layers, dropout=float(dropout), heads=int(heads))
        self.z_dim = int(z_dim)
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.layers = int(layers)
        self.dropout = float(dropout)
        self.attn_dropout = float(dropout)
        self.heads = int(heads)
        self.expected_in_dim = self.in_dim
        if self.use_attn_pool:
            self.attn_pool = AttnPool(self.z_dim)
        else:
            self.attn_pool = None

    def load_from_ckpt(self, ckpt: Union[str, Dict], map_location: Union[str, torch.device] = "cpu",
                       strict: Union[bool, str] = "auto"):
        """
        train_vgae_ref2.py saveformat
          {
            "state_dict": {"vgae": <dict>, ...},
            "meta": {"x_dim":..., "hidden":..., "z_dim":..., "layers":..., "dropout":..., "max_nodes":...}
          }
        {"vgae.gcn.0.lin.weight":..., ...}
        strict: True/False/'auto' 'auto' strict=True failed automatic strict=False
        """
        blob = torch.load(ckpt, map_location=map_location) if isinstance(ckpt, str) else ckpt
        meta = blob.get("meta", {}) if isinstance(blob, dict) else {}

        state_like = blob.get("state_dict", blob) if isinstance(blob, dict) else blob

        # 1) vgae state_dict
        vgae_sd: Dict = {}
        if isinstance(state_like, dict) and "vgae" in state_like and isinstance(state_like["vgae"], dict):
            vgae_sd = state_like["vgae"]
        elif isinstance(state_like, dict):
            # vgae.* ->
            for k, v in state_like.items():
                if isinstance(k, str) and k.startswith("vgae."):
                    vgae_sd[k[len("vgae."):]] = v

        if not vgae_sd and isinstance(state_like, dict):
            # fallback vgae sd
            vgae_sd = state_like

        if not isinstance(vgae_sd, dict) or len(vgae_sd) == 0:
            raise RuntimeError("无法从 ckpt 中提取 vgae state_dict（请检查 ckpt 格式）")

        # translated comment
        in_dim_m = meta.get("x_dim", None)
        hidden_m = meta.get("hidden", None)
        z_dim_m = meta.get("z_dim", None)
        layers_m = meta.get("layers", None)
        heads_m = meta.get("heads", meta.get("gat_heads", None))
        dropout_m = meta.get("dropout", None)
        attn_dropout_m = meta.get("attn_dropout", None)
        max_nodes_m = meta.get("max_nodes", None)

        in_dim_i, hidden_i, z_dim_i, layers_i, heads_i = self._infer_arch_from_vgae_sd(vgae_sd)

        in_dim = int(in_dim_m) if in_dim_m is not None else int(in_dim_i) if in_dim_i is not None else self.in_dim
        hidden = int(hidden_m) if hidden_m is not None else int(hidden_i) if hidden_i is not None else self.hidden
        z_dim = int(z_dim_m) if z_dim_m is not None else int(z_dim_i) if z_dim_i is not None else self.z_dim
        layers = int(layers_m) if layers_m is not None else int(layers_i) if layers_i is not None else self.layers
        heads = int(heads_m) if heads_m is not None else int(heads_i) if heads_i is not None else self.heads
        dropout = (
            float(attn_dropout_m)
            if attn_dropout_m is not None
            else float(dropout_m)
            if dropout_m is not None
            else self.attn_dropout
        )

        if max_nodes_m is not None:
            self.max_nodes = int(max_nodes_m)

        # translated comment
        need_rebuild = False
        try:
            # translated comment
            w0 = vgae_sd.get("gcn.0.lin.weight", None)
            wmu = vgae_sd.get("mu.weight", None)
            if hasattr(w0, "shape") and tuple(w0.shape) != tuple(self.vgae.gcn[0].lin.weight.shape):
                need_rebuild = True
            if hasattr(wmu, "shape") and tuple(wmu.shape) != tuple(self.vgae.mu.weight.shape):
                need_rebuild = True
        except Exception:
            need_rebuild = True

        if need_rebuild:
            self._rebuild(
                in_dim=in_dim,
                hidden=hidden,
                z_dim=z_dim,
                layers=layers,
                heads=heads,
                dropout=dropout,
            )
        else:
            self.in_dim = int(in_dim)
            self.hidden = int(hidden)
            self.z_dim = int(z_dim)
            self.layers = int(layers)
            self.heads = int(heads)
            self.dropout = float(dropout)
            self.attn_dropout = float(dropout)
            self.expected_in_dim = self.in_dim

        # translated comment
        if strict == "auto":
            try:
                self.vgae.load_state_dict(vgae_sd, strict=True)
            except Exception:
                # size mismatch
                self.vgae.load_state_dict(vgae_sd, strict=False)
        else:
            self.vgae.load_state_dict(vgae_sd, strict=bool(strict))

        return self
