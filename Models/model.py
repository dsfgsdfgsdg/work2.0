import copy
import random
import numpy as np
import logging
import torch
from torch import nn
import torch.nn.functional as F
from Models.Attention import *


logger = logging.getLogger('__main__')
def Encoder_factory(config):
    method = config.get('eeg2rep_method', config.get('ssl_variant', 'enhanced'))
    if method == 'original':
        model = EEG2RepOriginal(config, num_classes=config['num_labels'])
    else:
        model = EEG2Rep(config, num_classes=config['num_labels'])
    return model


class AdaptiveFrequencyTimeAttention(nn.Module):
    """Lightweight adaptive frequency-time representation for EEG windows."""

    def __init__(self, channel_size, hidden_dim, output_dim, freq_bins=64, dropout=0.1):
        super().__init__()
        self.freq_bins = freq_bins
        self.time_encoder = nn.Sequential(
            nn.Conv1d(channel_size, hidden_dim, kernel_size=15, padding=7),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=7, padding=3, groups=hidden_dim),
            nn.GELU(),
        )
        self.time_attention = nn.Sequential(
            nn.Conv1d(hidden_dim, max(1, hidden_dim // 2), kernel_size=1),
            nn.GELU(),
            nn.Conv1d(max(1, hidden_dim // 2), 1, kernel_size=1)
        )
        self.freq_encoder = nn.Sequential(
            nn.Linear(freq_bins, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        self.freq_gate = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Sigmoid()
        )
        self.out = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim)
        )

    def _encode_freq(self, x):
        x = x.float()
        power = torch.fft.rfft(x, dim=-1).abs().pow(2)
        power = torch.log1p(power).mean(dim=1)
        power = F.interpolate(
            power.unsqueeze(1),
            size=self.freq_bins,
            mode='linear',
            align_corners=False
        ).squeeze(1)
        return self.freq_encoder(power)

    def forward(self, x):
        x = x.float()
        time_feat = self.time_encoder(x)
        time_weight = torch.softmax(self.time_attention(time_feat), dim=-1)
        time_summary = (time_feat * time_weight).sum(dim=-1)
        freq_summary = self._encode_freq(x)
        fused = time_summary * self.freq_gate(freq_summary) + freq_summary
        return self.out(fused)

    def get_patch_saliency(self, x, target_len):
        """
        Return patch-level spectral-aware saliency in [0, 1], shape (B, target_len).
        This is used as SAMG prior.
        """
        x = x.float()
        time_feat = self.time_encoder(x)
        time_weight = torch.softmax(self.time_attention(time_feat), dim=-1).squeeze(1)  # (B, T)
        freq_summary = self._encode_freq(x)
        freq_strength = self.freq_gate(freq_summary).mean(dim=1, keepdim=True)  # (B, 1)

        saliency = time_weight * freq_strength
        saliency = F.interpolate(
            saliency.unsqueeze(1),
            size=target_len,
            mode='linear',
            align_corners=False
        ).squeeze(1)
        saliency = saliency - saliency.min(dim=1, keepdim=True).values
        saliency = saliency / saliency.max(dim=1, keepdim=True).values.clamp_min(1e-6)
        return saliency.clamp(0.0, 1.0)


class EEG2Rep(nn.Module):
    def __init__(self, config, num_classes):
        super().__init__()
        self.config = config 
        """
         channel_size: number of EEG channels
         seq_len: number of timepoints in a window
        """
        # Parameters Initialization -----------------------------------------------
        channel_size, seq_len = config['Data_shape'][1], config['Data_shape'][2]
        emb_size = config['emb_size']  # d_x
        # Embedding Layer -----------------------------------------------------------
        # --- 修改点 1：解耦硬编码，使用传入的 patch_size ---
        self.pooling_size = config.get('patch_size', 2)
        config['pooling_size'] = self.pooling_size
        # config['pooling_size'] = 2  # Max pooling size in input embedding

        # 重新计算序列长度 (l)
        self.patch_num = int(seq_len / self.pooling_size)
        seq_len = self.patch_num # 更新给后续使用
        # seq_len = int(seq_len / config['pooling_size'])  # Number of patches (l) 池化后的序列长度

        self.InputEmbedding = InputEmbedding(config)  # input (Batch,Channel, length) -> output (Batch, l, d_x)
        # self.PositionalEncoding = PositionalEmbedding(seq_len, emb_size)
        self.PositionalEncoding = PositionalEmbedding(self.patch_num, emb_size)
        # -------------------------------------------------------------------------
        self.momentum = config['momentum']
        self.device = config['device']
        self.mask_ratio = config['mask_ratio']
        self.mask_len = int(config['mask_ratio'] * seq_len)
        self.mask_token = nn.Parameter(torch.randn(emb_size, ))  #掩码令牌，可学习变量，替代mask部分
        self.contex_encoder = Encoder(config)
        self.target_encoder = copy.deepcopy(self.contex_encoder)
        self.Predictor = Predictor(emb_size, config['num_heads'], config['dim_ff'], 1, config['pre_layers'])
        self.predict_head = None
        self.Norm = nn.LayerNorm(emb_size)
        self.Norm2 = nn.LayerNorm(emb_size)
        self.gap = nn.AdaptiveAvgPool1d(1)#全局平均池化，将任意长度序列转换成一个向量
        self.attn_pool = nn.Linear(config['emb_size'], 1)
        # ===== 修改projector维度 =====
        self.proj_dim = 64
        ssl_variant = config.get('eeg2rep_method', config.get('ssl_variant', 'enhanced'))
        requested_use_content = bool(config.get('use_content', True)) and ssl_variant != 'original'
        # ===== 新增：潜在解耦参数 =====
        # use_content=1: half split content/style; use_content=0: use full representation (no disentanglement).
        self.disentangle_dim = config['emb_size'] // 2 if requested_use_content else config['emb_size']
        self.sampling_rate = config.get('sampling_rate', 256)
        self.freq_bands = config.get(
            'freq_bands',
            [(0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0)]
        )
        self.band_feature_dim = len(self.freq_bands) * 2
        self.spectral_module = config.get(
            'spectral_module',
            'band' if bool(config.get('use_band', True)) else 'none'
        )
        # ===== projector =====
        projector_input_dim = self.disentangle_dim  # 使用配置中的emb_size
        self.projector = nn.Sequential(
            nn.Linear(projector_input_dim, 256),  # 只投影内容部分
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, self.proj_dim)
        )
        self.band_projector = nn.Sequential(
            nn.Linear(self.band_feature_dim, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Linear(64, self.disentangle_dim)
        )
        if self.spectral_module == 'afta':
            self.afta = AdaptiveFrequencyTimeAttention(
                channel_size=channel_size,
                hidden_dim=max(32, config['emb_size'] * 4),
                output_dim=self.disentangle_dim,
                freq_bins=config.get('afta_freq_bins', 64),
                dropout=config['dropout']
            )
        logger.info(f"✅ Projector配置: 输入维度={projector_input_dim}, 输出维度={self.proj_dim}")
        self.mask_generator = SemanticAwareMaskGenerator(
            embed_dim=config['emb_size'],
            hidden_dim=128,
            target_ratio=self.mask_ratio,
            strategy=config.get('mask_strategy', 'topk')
        )
        self.samg_semantic_source = config.get('samg_semantic_source', 'shallow')
        self.samg_semantic_layers = max(0, int(config.get('samg_semantic_layers', 1)))
        self.samg_spectral_guidance_epochs = max(0, int(config.get('samg_spectral_guidance_epochs', 20)))
        self.current_epoch = 0
        # ===== MoCo Queue =====
        self.K = 4096
        self.register_buffer("queue", torch.randn(self.proj_dim, self.K))
        self.queue = F.normalize(self.queue, dim=0)
        self.register_buffer("content_queue", torch.randn(self.proj_dim, self.K))
        self.content_queue = F.normalize(self.content_queue, dim=0)
        self.register_buffer("queue_ptr", torch.zeros(1, dtype=torch.long))
        self.register_buffer("content_queue_ptr", torch.zeros(1, dtype=torch.long))
        self.temp_projector = copy.deepcopy(self.projector)
        # ===== 模块开关 =====
        if ssl_variant == 'original':
            self.use_SAMG = False
            self.use_Temporal = False
            self.use_VICReg = False
            self.use_Orthogonal = False
            self.use_Band = False
            self.use_AFTA = False
            self.use_Spectral = False
            self.spectral_module = 'none'
            self.use_Content = False
            self.mask_strategy = 'random'
        else:
            self.use_SAMG = bool(config.get('use_samg', True))
            self.use_Temporal = bool(config.get('use_temporal', True))
            self.use_VICReg = bool(config.get('use_vicreg', True))
            self.use_Orthogonal = bool(config.get('use_orthogonal', True))
            self.use_Band = self.spectral_module == 'band'
            self.use_AFTA = self.spectral_module == 'afta'
            self.use_Spectral = self.spectral_module in ['band', 'afta']
            self.use_Content = requested_use_content
            self.mask_strategy = config.get('mask_strategy', 'topk')
        self.mask_generator.strategy = self.mask_strategy
        self.samg_spectral_fusion = config.get('samg_spectral_fusion', 'none')
        self.samg_spectral_scale = float(config.get('samg_spectral_scale', 1.0))
        self.samg_spectral_align_weight = float(config.get('samg_spectral_align_weight', 0.0))
        if (not self.use_SAMG) or (not self.use_Spectral):
            self.samg_spectral_fusion = 'none'
            self.samg_spectral_align_weight = 0.0
        self.classifier_mode = config.get('classifier_mode', 'full')
        if self.classifier_mode == 'content' and not self.use_Content:
            self.classifier_mode = 'full'
        if self.classifier_mode == 'content_spectral' and not self.use_Content:
            self.classifier_mode = 'full_spectral'
        if self.classifier_mode in ['content_spectral', 'full_spectral'] and not self.use_Spectral:
            self.classifier_mode = 'content' if self.use_Content else 'full'
        classifier_dim = self._classifier_feature_dim(emb_size)
        self.predict_head = nn.Linear(classifier_dim, config['num_labels'])

    #目标网络和上下文网络的参数同步初始化
    def copy_weight(self):
        with torch.no_grad():
            for (param_a, param_b) in zip(self.contex_encoder.parameters(), self.target_encoder.parameters()):
                param_b.data = param_a.data
#控制目标编码器的更新速度，平滑、缓慢跟随上下文编码器变化，保证训练稳定
    def momentum_update(self):
        with torch.no_grad():
            for (param_a, param_b) in zip(self.contex_encoder.parameters(), self.target_encoder.parameters()):
                param_b.data = self.momentum * param_b.data + (1 - self.momentum) * param_a.data

    def _pool_representation(self, rep):
        weights = torch.softmax(self.attn_pool(rep), dim=1)
        return (weights * rep).sum(dim=1)

    def _classifier_feature_dim(self, emb_size):
        if self.classifier_mode == 'content':
            return self.disentangle_dim
        if self.classifier_mode == 'content_spectral':
            if self.use_Spectral:
                return self.disentangle_dim * 2
            return self.disentangle_dim
        if self.classifier_mode == 'full_spectral':
            if self.use_Spectral:
                return emb_size + self.disentangle_dim
            return emb_size
        return emb_size

    def _compose_classifier_feature(self, x, pooled):
        if self.classifier_mode == 'full':
            return pooled

        content = pooled[:, :self.disentangle_dim]
        if self.classifier_mode == 'content':
            return content

        if self.classifier_mode == 'content_spectral':
            spectral_feat = self.extract_spectral_features(x)
            if spectral_feat is None:
                return content
            return torch.cat([content, spectral_feat], dim=1)
        if self.classifier_mode == 'full_spectral':
            spectral_feat = self.extract_spectral_features(x)
            if spectral_feat is None:
                return pooled
            return torch.cat([pooled, spectral_feat], dim=1)

        return pooled

    @staticmethod
    def _normalize_patch_prior(prior):
        prior = prior - prior.min(dim=1, keepdim=True).values
        prior = prior / prior.max(dim=1, keepdim=True).values.clamp_min(1e-6)
        return prior.clamp(0.0, 1.0)

    def _extract_mask_semantic_tokens(self, patches):
        source = getattr(self, 'samg_semantic_source', 'shallow')
        if source == 'raw':
            return patches

        with torch.no_grad():
            if source == 'deep':
                return self.contex_encoder(patches)

            rep = patches
            shallow_layers = min(self.samg_semantic_layers, len(self.contex_encoder.TRMs))
            if shallow_layers <= 0:
                return patches
            for layer_idx in range(shallow_layers):
                rep = self.contex_encoder.TRMs[layer_idx](rep, mask=None)
            return rep

    def _samg_guidance_factor(self):
        guidance_epochs = getattr(self, 'samg_spectral_guidance_epochs', 0)
        if guidance_epochs <= 0:
            return 0.0
        current_epoch = max(1, int(getattr(self, 'current_epoch', 1)))
        if current_epoch > guidance_epochs:
            return 0.0
        progress = (current_epoch - 1) / max(1, guidance_epochs)
        return max(0.0, 1.0 - progress)

    def extract_patch_spectral_prior(self, x, target_len):
        if not getattr(self, 'use_Spectral', False):
            return None

        if getattr(self, 'use_AFTA', False):
            return self.afta.get_patch_saliency(x, target_len)

        if getattr(self, 'use_Band', False):
            B, C, T = x.shape
            patch_len = max(1, T // target_len)
            usable_len = patch_len * target_len
            x_trim = x[..., :usable_len]
            patch_power = x_trim.reshape(B, C, target_len, patch_len).pow(2).mean(dim=(1, 3))
            band_feat = self.extract_bandpower_features(x)
            band_strength = band_feat[:, :len(self.freq_bands)].mean(dim=1, keepdim=True)
            prior = patch_power * torch.sigmoid(band_strength)
            return self._normalize_patch_prior(prior)

        return None

    def extract_bandpower_features(self, x):
        x = x.float()
        fft = torch.fft.rfft(x, dim=-1)
        power = fft.abs().pow(2)
        freqs = torch.fft.rfftfreq(x.size(-1), d=1.0 / self.sampling_rate).to(x.device)

        band_powers = []
        for low, high in self.freq_bands:
            band_mask = (freqs >= low) & (freqs < high)
            if band_mask.any():
                band_power = power[..., band_mask].mean(dim=-1)
            else:
                band_power = power.new_zeros(x.size(0), x.size(1))
            band_powers.append(torch.log1p(band_power))

        band_feat = torch.stack(band_powers, dim=-1)  # (B, C, Nb)
        band_feat = band_feat / band_feat.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        band_mean = band_feat.mean(dim=1)
        band_std = band_feat.std(dim=1, unbiased=False)
        return torch.cat([band_mean, band_std], dim=-1)

    def extract_spectral_features(self, x):
        if getattr(self, 'use_Band', False):
            return self.band_projector(self.extract_bandpower_features(x))
        if getattr(self, 'use_AFTA', False):
            return self.afta(x)
        return None

    def random_mask(self, patches):
        B, L, _ = patches.shape
        k = max(1, int(round(self.mask_ratio * L)))
        rand_score = torch.rand(B, L, device=patches.device)
        topk_idx = torch.topk(rand_score, k=k, dim=1, largest=True).indices
        mask = torch.zeros(B, L, dtype=torch.bool, device=patches.device)
        mask.scatter_(1, topk_idx, True)
        return mask

    def ssp_mask(self, patches):
        B, L, _ = patches.shape
        chunk_count = int(self.config.get('ssp_chunk_count', 2))
        keep_ratio = 1.0 - self.mask_ratio
        mask = torch.ones(B, L, dtype=torch.bool, device=patches.device)
        time_step_indices = list(range(L))

        for b in range(B):
            selected_chunks = Semantic_Subsequence_Preserving(
                time_step_indices,
                chunk_count=chunk_count,
                target_percentage=keep_ratio
            )
            keep_indices = [idx for chunk in selected_chunks for idx in chunk]
            if keep_indices:
                keep_indices = torch.tensor(keep_indices, dtype=torch.long, device=patches.device)
                mask[b, keep_indices] = False
        return mask

    def linear_prob(self, x, mode='full'):
        with (torch.no_grad()):
            patches = self.InputEmbedding(x)
            patches = self.Norm(patches)
            patches = patches + self.PositionalEncoding(patches)
            patches = self.Norm2(patches)
            out = self.contex_encoder(patches)
            pooled = self._pool_representation(out)
            content = pooled[:, :self.disentangle_dim]

            if mode == 'content':
                if not self.use_Content:
                    return pooled
                return content
            if mode == 'content_band':
                spectral_feat = self.extract_spectral_features(x)
                if spectral_feat is None:
                    return content if self.use_Content else pooled
                base = content if self.use_Content else pooled
                return torch.cat([base, spectral_feat], dim=1)
            if mode in ['content_spectral', 'content_afta']:
                spectral_feat = self.extract_spectral_features(x)
                if spectral_feat is None:
                    return content if self.use_Content else pooled
                base = content if self.use_Content else pooled
                return torch.cat([base, spectral_feat], dim=1)
            if mode == 'full_spectral':
                spectral_feat = self.extract_spectral_features(x)
                if spectral_feat is None:
                    return pooled
                return torch.cat([pooled, spectral_feat], dim=1)
            return pooled
    # ==========================================
    # 🔥 修复：增加 encoder 参数，使其支持 MoCo 动量编码
    # ==========================================
    def encode_temp(self, x_seg, encoder=None):
        # 如果没有明确传入 encoder，就默认使用 online 的 contex_encoder
        if encoder is None:
            encoder = self.contex_encoder
            
        patches = self.InputEmbedding(x_seg)
        patches = self.Norm(patches)
        patches = patches + self.PositionalEncoding(patches)
        patches = self.Norm2(patches)
        
        # 使用指定的 encoder 进行前向传播
        return encoder(patches)
    def pretrain_forward(self, x):
        
        # 如果全部模块都关掉，保证返回最基本的字典
        if not (
            self.use_SAMG
            or self.use_Temporal
            or self.use_VICReg
            or self.use_Orthogonal
            or getattr(self, 'use_Spectral', False)
            or self.use_Content
        ):
            patches = self.InputEmbedding(x)
            patches = self.Norm(patches) + self.PositionalEncoding(patches)
            patches = self.Norm2(patches)
            rep = self.contex_encoder(patches)
            pooled = self._pool_representation(rep)
            proj_input = pooled[:, :self.disentangle_dim] if self.use_Content else pooled
            z = self.projector(proj_input)
            return {
                "p1": z,
                "p2": z.clone(),
                "pred1": rep,
                "target1": rep.clone(),
                "pred2": rep,
                "target2": rep.clone(),
                "L_mask": torch.tensor(0.0),
                "k": z.clone(),
                "mask_prob": torch.tensor(0.0),
                "z_t1": z.clone(),
                "z_t2": z.clone(),
                "spectral_z1": None,
                "spectral_z2": None,
                "band_z1": None,
                "band_z2": None,
                "mask_spectral_prior": None,
                "mask_align_loss": torch.tensor(0.0, device=x.device)
            }


        # =============================== Step1: Patch Embedding ===============================
        patches = self.InputEmbedding(x)
        patches = self.Norm(patches)
        patches = patches + self.PositionalEncoding(patches)
        patches = self.Norm2(patches)

        B, L, D = patches.shape

        # =============================== Step1b: 初始化输出变量 ===============================
        pred1 = pred2 = target1 = target2 = None
        p1 = p2 = k = None
        L_mask = mask_prob = 0
        z_t1 = z_t2 = None
        z1_content = z2_content = None
        z1_style = z2_style = None
        spectral_z1 = spectral_z2 = None

        # =============================== Step2: Temporal Views ===============================
        if self.use_Temporal:
            seg1, seg2 = self.temporal_split(x, seg_len=128)
            rep_temp1 = self.encode_temp(seg1)
            with torch.no_grad():
                rep_temp2 = self.encode_temp(seg2, self.target_encoder)
            
            z_t1 = self._pool_representation(rep_temp1)
            z_t2 = self._pool_representation(rep_temp2)

            z_t1 = self.temp_projector(z_t1[:, :self.disentangle_dim])
            z_t2 = self.temp_projector(z_t2[:, :self.disentangle_dim])

        if getattr(self, 'use_Spectral', False):
            raw_view1 = x + 0.02 * torch.randn_like(x)
            raw_view2 = x + 0.02 * torch.randn_like(x)
            scale1 = 1.0 + 0.2 * (torch.rand(x.size(0), 1, 1, device=x.device) - 0.5)
            scale2 = 1.0 + 0.2 * (torch.rand(x.size(0), 1, 1, device=x.device) - 0.5)
            channel_keep1 = (torch.rand(x.size(0), x.size(1), 1, device=x.device) > 0.1).float()
            channel_keep2 = (torch.rand(x.size(0), x.size(1), 1, device=x.device) > 0.1).float()
            raw_view1 = raw_view1 * scale1
            raw_view2 = raw_view2 * scale2
            raw_view1 = raw_view1 * channel_keep1
            raw_view2 = raw_view2 * channel_keep2
            spectral_z1 = self.extract_spectral_features(raw_view1)
            spectral_z2 = self.extract_spectral_features(raw_view2)

        # =============================== Step3: Masked views ===============================
        mask_spectral_prior = None
        mask_align_loss = torch.tensor(0.0, device=x.device)
        if self.use_SAMG:
            guidance_factor = self._samg_guidance_factor()
            effective_fusion = self.samg_spectral_fusion if guidance_factor > 0 else 'none'
            effective_scale = self.samg_spectral_scale * guidance_factor
            effective_align_weight = self.samg_spectral_align_weight * guidance_factor
            mask_semantic_tokens = self._extract_mask_semantic_tokens(patches)
            if effective_fusion != 'none':
                mask_spectral_prior = self.extract_patch_spectral_prior(x, L)

            v_mask1, L_mask1, mask_prob1, prior1 = self.mask_generator(
                patches,
                semantic_tokens=mask_semantic_tokens,
                spectral_prior=mask_spectral_prior,
                fusion_mode=effective_fusion,
                spectral_scale=effective_scale
            )
            v_mask2, L_mask2, mask_prob2, prior2 = self.mask_generator(
                patches,
                semantic_tokens=mask_semantic_tokens,
                spectral_prior=mask_spectral_prior,
                fusion_mode=effective_fusion,
                spectral_scale=effective_scale
            )
            mask_prob = (mask_prob1 + mask_prob2) / 2
            L_mask = (L_mask1 + L_mask2) / 2
            if prior1 is not None and prior2 is not None:
                mask_spectral_prior = (prior1 + prior2) / 2
            if (
                mask_spectral_prior is not None
                and effective_align_weight > 0
            ):
                prob_for_align = self._normalize_patch_prior(mask_prob)
                mask_align_loss = F.mse_loss(prob_for_align, mask_spectral_prior.detach())
                L_mask = L_mask + effective_align_weight * mask_align_loss
        else:
            # SAMG ablation: keep reconstruction path but replace semantic mask with random mask.
            v_mask1 = self.random_mask(patches)
            v_mask2 = self.random_mask(patches)
            L_mask = torch.tensor(0.0, device=x.device)
            mask_prob = torch.full((B, L), self.mask_ratio, device=x.device)

        rep_mask_token = self.mask_token.unsqueeze(0).unsqueeze(0).expand(B, L, D)
        rep_mask_token = rep_mask_token + self.PositionalEncoding(patches)

        view1 = patches.clone() + 0.05 * torch.randn_like(patches)
        view2 = patches.clone() + 0.05 * torch.randn_like(patches)

        view1[v_mask1] = rep_mask_token[v_mask1]
        view2[v_mask2] = rep_mask_token[v_mask2]

        rep1 = self.contex_encoder(view1)
        rep2 = self.contex_encoder(view2)

        with torch.no_grad():
            rep1_t = self.target_encoder(view1)
            rep2_t = self.target_encoder(view2)

        mask_idx1 = v_mask1.unsqueeze(-1).expand_as(rep1)
        mask_idx2 = v_mask2.unsqueeze(-1).expand_as(rep2)

        pred1_full = self.Predictor(rep1, rep_mask_token)
        pred2_full = self.Predictor(rep2, rep_mask_token)

        pred1 = pred1_full[mask_idx1]
        target1 = rep2_t[mask_idx1]

        pred2 = pred2_full[mask_idx2]
        target2 = rep1_t[mask_idx2]

        z1 = self._pool_representation(rep1)
        z2 = self._pool_representation(rep2)

        # If use_Content is off, treat full representation as content branch (no disentanglement).
        z1_content = z1[:, :self.disentangle_dim]
        z2_content = z2[:, :self.disentangle_dim]
        if self.use_Content:
            z1_style = z1[:, self.disentangle_dim:]
            z2_style = z2[:, self.disentangle_dim:]
        else:
            z1_style = torch.zeros_like(z1_content)
            z2_style = torch.zeros_like(z2_content)

        proj_in1 = z1_content if self.use_Content else z1
        proj_in2 = z2_content if self.use_Content else z2
        p1 = self.projector(proj_in1)
        p2 = self.projector(proj_in2)

        with torch.no_grad():
            z2_t = self._pool_representation(rep2_t)
            key_input = z2_t[:, :self.disentangle_dim] if self.use_Content else z2_t
            k = self.projector(key_input).detach()

        return {
            "pred1": pred1, "target1": target1,
            "pred2": pred2, "target2": target2,
            "p1": p1, "p2": p2,
            "L_mask": L_mask,
            "k": k,
            "mask_prob": mask_prob,
            "z_t1": z_t1, "z_t2": z_t2,
            "spectral_z1": spectral_z1, "spectral_z2": spectral_z2,
            "band_z1": spectral_z1, "band_z2": spectral_z2,
            "mask_spectral_prior": mask_spectral_prior,
            "mask_align_loss": mask_align_loss,
            # 🔥 2. 必须把纯正的、等长的 content 和 style 吐给 trainer！
            "z1_content": z1_content, "z1_style": z1_style,
            "z2_content": z2_content, "z2_style": z2_style
        }
    @torch.no_grad()
    def _dequeue_and_enqueue(self, keys, queue_name="queue"):
        keys = F.normalize(keys, dim=1)
        batch_size = keys.shape[0]

        if queue_name == "queue":
            queue = self.queue
            ptr = int(self.queue_ptr)
        elif queue_name == "content_queue":
            queue = self.content_queue
            ptr = int(self.content_queue_ptr)
        else:
            raise ValueError("Unknown queue")

        if ptr + batch_size > self.K:
            batch_size = self.K - ptr
            keys = keys[:batch_size]

        queue[:, ptr:ptr + batch_size] = keys.T
        ptr = (ptr + batch_size) % self.K

        if queue_name == "queue":
            self.queue_ptr[0] = ptr
        else:
            self.content_queue_ptr[0] = ptr
    def forward(self, x):
        patches = self.InputEmbedding(x)
        patches = self.Norm(patches)
 
        patches = patches + self.PositionalEncoding(patches)

        patches = self.Norm2(patches)
        out = self.contex_encoder(patches)
        pooled = self._pool_representation(out)
        classifier_feat = self._compose_classifier_feature(x, pooled)
        return self.predict_head(classifier_feat)
    # =============================== 新增：Temporal Split ===============================
    def temporal_split(self, x, seg_len=128):
        """将EEG信号按时间维度切分为两个连续片段"""
        B, C, T = x.shape
        # 确保有足够的长度进行分割
        if T < 2 * seg_len:
            seg_len = T // 2
        
        start = torch.randint(0, T - 2*seg_len + 1, (B,), device=x.device)
        
        seg1 = torch.stack([
            x[i, :, start[i]:start[i]+seg_len] for i in range(B)
        ])
        
        seg2 = torch.stack([
            x[i, :, start[i]+seg_len:start[i]+2*seg_len] for i in range(B)
        ])
        return seg1, seg2


class EEG2RepOriginal(EEG2Rep):
    def __init__(self, config, num_classes):
        super().__init__(config, num_classes)
        emb_size = config['emb_size']
        self.disentangle_dim = emb_size
        self.projector = nn.Sequential(
            nn.Linear(emb_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, self.proj_dim)
        )
        self.temp_projector = copy.deepcopy(self.projector)
        self.use_SAMG = False
        self.use_Temporal = False
        self.use_VICReg = False
        self.use_Orthogonal = False
        self.use_Band = False
        self.use_AFTA = False
        self.use_Spectral = False
        self.spectral_module = 'none'
        self.use_Content = False
        self.mask_strategy = 'random'
        self.samg_spectral_fusion = 'none'
        self.samg_spectral_align_weight = 0.0
        self.classifier_mode = 'full'
        self.predict_head = nn.Linear(emb_size, config['num_labels'])
        self.mask_generator.strategy = 'random'

    def linear_prob(self, x, mode='full'):
        with torch.no_grad():
            patches = self.InputEmbedding(x)
            patches = self.Norm(patches)
            patches = patches + self.PositionalEncoding(patches)
            patches = self.Norm2(patches)
            out = self.contex_encoder(patches)
            out = out.transpose(2, 1)
            out = self.gap(out).squeeze(-1)
            return out

    def random_mask(self, patches):
        B, L, _ = patches.shape
        k = max(1, int(round(self.mask_ratio * L)))
        rand_score = torch.rand(B, L, device=patches.device)
        topk_idx = torch.topk(rand_score, k=k, dim=1, largest=True).indices
        mask = torch.zeros(B, L, dtype=torch.bool, device=patches.device)
        mask.scatter_(1, topk_idx, True)
        return mask

    def pretrain_forward(self, x):
        patches = self.InputEmbedding(x)
        patches = self.Norm(patches)
        patches = patches + self.PositionalEncoding(patches)
        patches = self.Norm2(patches)

        B, L, D = patches.shape
        v_mask1 = self.random_mask(patches)
        v_mask2 = self.random_mask(patches)
        rep_mask_token = self.mask_token.unsqueeze(0).unsqueeze(0).expand(B, L, D)
        rep_mask_token = rep_mask_token + self.PositionalEncoding(patches)

        view1 = patches.clone()
        view2 = patches.clone()
        view1[v_mask1] = rep_mask_token[v_mask1]
        view2[v_mask2] = rep_mask_token[v_mask2]

        rep1 = self.contex_encoder(view1)
        rep2 = self.contex_encoder(view2)
        with torch.no_grad():
            rep1_t = self.target_encoder(view1)
            rep2_t = self.target_encoder(view2)

        mask_idx1 = v_mask1.unsqueeze(-1).expand_as(rep1)
        mask_idx2 = v_mask2.unsqueeze(-1).expand_as(rep2)
        pred1_full = self.Predictor(rep1, rep_mask_token)
        pred2_full = self.Predictor(rep2, rep_mask_token)

        pred1 = pred1_full[mask_idx1]
        target1 = rep2_t[mask_idx1]
        pred2 = pred2_full[mask_idx2]
        target2 = rep1_t[mask_idx2]

        z1 = rep1.transpose(2, 1)
        z2 = rep2.transpose(2, 1)
        z1 = self.gap(z1).squeeze(-1)
        z2 = self.gap(z2).squeeze(-1)
        p1 = self.projector(z1)
        p2 = self.projector(z2)

        with torch.no_grad():
            z2_t = rep2_t.transpose(2, 1)
            z2_t = self.gap(z2_t).squeeze(-1)
            k = self.projector(z2_t).detach()

        L_mask = torch.tensor(0.0, device=x.device)
        mask_prob = torch.full((B, L), self.mask_ratio, device=x.device)
        return {
            "pred1": pred1, "target1": target1,
            "pred2": pred2, "target2": target2,
            "p1": p1, "p2": p2,
            "L_mask": L_mask,
            "k": k,
            "mask_prob": mask_prob,
            "z_t1": None, "z_t2": None,
            "spectral_z1": None, "spectral_z2": None,
            "band_z1": None, "band_z2": None,
            "mask_spectral_prior": None,
            "mask_align_loss": torch.tensor(0.0, device=x.device),
            "z1_content": None, "z1_style": None,
            "z2_content": None, "z2_style": None
        }


class InputEmbedding(nn.Module):
    def __init__(self, config):
        super().__init__()
        channel_size, seq_len = config['Data_shape'][1], config['Data_shape'][2]
        emb_size = config['emb_size']  # d_x (input embedding dimension)

        # --- 修改点 2：动态卷积核与池化 ---
        self.p_size = config['pooling_size']
        # # 如果 patch_size 很大，卷积核 k 也需要适度增大以捕捉局部特征
        # # 设定下限为 7，上限动态调整，确保为奇数
        # k = max(7, self.p_size) 
        # if k % 2 == 0: 
        #     k += 1
        k = 7
        # Embedding Layer -----------------------------------------------------------
        self.depthwise_conv = nn.Conv2d(in_channels=1, out_channels=emb_size, kernel_size=(channel_size, 1)) #空间维度卷积
        self.spatial_padding = nn.ReflectionPad2d((int(np.floor((k - 1) / 2)), int(np.ceil((k - 1) / 2)), 0, 0)) #反射填充，对时间维度填充，保证时序卷积后长度不变
        #对时间维度进行卷积，不处理空间
        self.spatialwise_conv1 = nn.Conv2d(in_channels=emb_size, out_channels=emb_size, kernel_size=(1, k), groups=emb_size)
        self.spatialwise_conv2 = nn.Conv2d(in_channels=emb_size, out_channels=emb_size, kernel_size=(1, k), groups=emb_size)
        self.SiLU = nn.SiLU(inplace=True)
        #对时间维度降采样，生成离散补丁
        # 使用传入的 p_size
        self.maxpool = nn.MaxPool2d(kernel_size=(1, self.p_size), stride=(1, self.p_size))
        # self.maxpool = nn.MaxPool2d(kernel_size=(1, config['pooling_size']), stride=(1, config['pooling_size']))

    def forward(self, x):
        out = x.unsqueeze(1)   #添加维度
        out = self.depthwise_conv(out)  # (bs, embedding, 1 , T)
        
        out = self.spatial_padding(out)
        out = self.spatialwise_conv1(out)  # (bs, 1, embedding, T)
        out = self.SiLU(out)
        out = self.maxpool(out)  # (bs, 1, embedding, T // m)
        out = self.spatial_padding(out)
        out = self.spatialwise_conv2(out)
        out = out.squeeze(2)  # (bs, embedding, T // m) 降维
        out = out.transpose(1, 2)  # (bs, T // m, embedding)
        patches = self.SiLU(out)
        return patches

#Transformer编码器
class Encoder(nn.Module):
    def __init__(self, config):
        super(Encoder, self).__init__()
        d_model = config['emb_size']
        attn_heads = config['num_heads']
        # d_ffn = 4 * d_model
        d_ffn = config['dim_ff']
        layers = config['layers']
        dropout = config['dropout']
        enable_res_parameter = True
        # TRMs
        self.TRMs = nn.ModuleList(
            [TransformerBlock(d_model, attn_heads, d_ffn, enable_res_parameter, dropout) for i in range(layers)])

    def forward(self, x):
        for TRM in self.TRMs:
            x = TRM(x, mask=None)
        return x

#语义子序列保留
def Semantic_Subsequence_Preserving(time_step_indices, chunk_count, target_percentage):
    # Get the total number of time steps 总时间步数
    total_time_steps = len(time_step_indices)
    # Calculate the desired total time steps for the selected chunks  要保留的总时间步数
    target_total_time_steps = int(total_time_steps * target_percentage)

    target_total_time_steps = max(1, min(total_time_steps, target_total_time_steps))
    chunk_count = max(1, min(chunk_count, target_total_time_steps))

    # Calculate the size of each chunk 每个块的大小
    base_chunk_size = max(1, target_total_time_steps // chunk_count)
    remainder = target_total_time_steps % chunk_count

    available_indices = list(time_step_indices)
    selected_chunks_indices = []
    for chunk_idx in range(chunk_count):
        chunk_size = base_chunk_size + (1 if chunk_idx < remainder else 0)
        if len(available_indices) < chunk_size:
            break
        start_pos = random.randint(0, len(available_indices) - chunk_size)
        selected_chunk = available_indices[start_pos:start_pos + chunk_size]
        selected_chunks_indices.append(selected_chunk)
        del available_indices[start_pos:start_pos + chunk_size]

    return selected_chunks_indices #返回保留块的索引


class Predictor(nn.Module):
    def __init__(self, d_model, attn_heads, d_ffn, enable_res_parameter, layers):
        super(Predictor, self).__init__()
        self.layers = nn.ModuleList(
            [CrossAttnTRMBlock(d_model, attn_heads, d_ffn, enable_res_parameter) for i in range(layers)])

    def forward(self, rep_visible, rep_mask_token):
        for TRM in self.layers:
            rep_mask_token = TRM(rep_visible, rep_mask_token)
        return rep_mask_token


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)



class SemanticAwareMaskGenerator(nn.Module):
    def __init__(self, embed_dim=256, hidden_dim=128, target_ratio=0.6, strategy='topk'):
        super().__init__()
        self.target_ratio = target_ratio
        self.strategy = strategy

        self.semantic_encoder = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.spectral_projector = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim)
        )
        self.semantic_gate = nn.Linear(hidden_dim, hidden_dim)

        self.mask_head = nn.Linear(hidden_dim, 1)

    def forward(
        self,
        x_full,
        semantic_tokens=None,
        spectral_prior=None,
        fusion_mode='none',
        spectral_scale=1.0
    ):
        """
        x_full: (B, L, D)
        semantic_tokens: patch-aligned semantic tokens used by SAMG
        """

        # ===============================
        # Step1: semantic feature（关键升级）
        # ===============================
        rep = semantic_tokens if semantic_tokens is not None else x_full

        z = self.semantic_encoder(rep)  # (B, L, hidden)

        # ===============================
        # Step2: mask probability
        # ===============================
        prior_for_return = spectral_prior
        if spectral_prior is not None and fusion_mode != 'none':
            spectral_prior = spectral_prior.to(z.dtype)
            spectral_prior_norm = spectral_prior - spectral_prior.mean(dim=1, keepdim=True)
            spectral_prior_norm = spectral_prior_norm / spectral_prior_norm.std(dim=1, keepdim=True).clamp_min(1e-6)
            prior_hidden = self.spectral_projector(spectral_prior_norm.unsqueeze(-1))
            if fusion_mode == 'add':
                z = z + spectral_scale * prior_hidden
            elif fusion_mode == 'gated':
                gate = torch.sigmoid(self.semantic_gate(z))
                z = z + spectral_scale * gate * prior_hidden
        logit = self.mask_head(z).squeeze(-1)
        logit = 3.0 * logit

        p = torch.sigmoid(logit)

        # ===============================
        # Step3: Top-k semantic masking
        # ===============================
        B, L = p.shape
        k = max(1, int(round(self.target_ratio * L)))
        if self.strategy == 'random':
            rand_score = torch.rand_like(p)
            topk_idx = torch.topk(rand_score, k=k, dim=1, largest=True).indices
            mask_hard = torch.zeros_like(p)
            mask_hard.scatter_(1, topk_idx, 1.0)
            mask = mask_hard
        elif self.strategy == 'threshold':
            if self.training:
                gumbel = -torch.log(-torch.log(torch.rand_like(p) + 1e-8))
                mask_soft = torch.sigmoid((logit + gumbel) / 0.3)
                mask_hard = (mask_soft > 0.5).float()
                mask = mask_hard.detach() - mask_soft.detach() + mask_soft
            else:
                mask_hard = (p > 0.5).float()
                mask = mask_hard
        else:
            if self.training:
                gumbel = -torch.log(-torch.log(torch.rand_like(logit).clamp_min(1e-8)).clamp_min(1e-8))
                score = logit + 0.5 * gumbel
            else:
                score = logit
            topk_idx = torch.topk(score, k=k, dim=1, largest=True).indices
            mask_hard = torch.zeros_like(p)
            mask_hard.scatter_(1, topk_idx, 1.0)
            mask = mask_hard.detach() - p.detach() + p

        # ===============================
        # Step4: Mask ratio loss（逐样本约束）
        # ===============================
        ratio = mask_hard.mean(dim=1)  # (B,)
        L_mask = torch.mean(torch.abs(ratio - self.target_ratio))

        return mask.bool(), L_mask, p, prior_for_return
