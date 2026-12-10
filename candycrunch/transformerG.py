
import numpy as np
import random
from torch import flatten
import torch.nn.functional as F
from torchvision import transforms
import torch
import torch.nn as nn
import copy
import inspect
# print(torch.__version__)
# print(inspect.getsource(nn.TransformerEncoderLayer))

def remove_low_intensity_peaks(array, removal_threshold, removal_percentage):
  candidate_indices = np.where(np.logical_and(array > 0.0001, array <= removal_threshold))[0]
  indices_to_remove = np.random.choice(candidate_indices, round(removal_percentage*len(candidate_indices)))
  array_copy = np.copy(array)
  array_copy[indices_to_remove] = 0
  return array_copy


def peak_intensity_jitter(array, augment_intensity):
  return array * np.random.uniform(1 - augment_intensity, 1 + augment_intensity, len(array)).astype(np.float32)


def new_peak_addition(array, n_noise_peaks, max_noise_intensity):
  idx_noise_peaks = np.random.choice(np.where(array == 0)[0], n_noise_peaks)
  new_values = max_noise_intensity * np.random.random(len(idx_noise_peaks))
  noisy_array = np.copy(array)
  noisy_array[idx_noise_peaks] = new_values
  return noisy_array


transform_mz = transforms.Compose([
  lambda x: remove_low_intensity_peaks(x, removal_threshold = 0.008, removal_percentage = 0.1),
  lambda x: peak_intensity_jitter(x, augment_intensity = 0.25),
  lambda x: new_peak_addition(x, n_noise_peaks = 10, max_noise_intensity = 0.005)
])


def rt_jitter(RT):
  return max(0, RT + random.uniform(-0.1, 0.1))


transform_rt = transforms.Compose([
    lambda x: rt_jitter(x)
])



class SimpleDataset(torch.utils.data.Dataset):

    def __init__(self, x, y, transform_mz=None, transform_rt=None):
        self.x = x
        self.y = y
        self.transform_mz = transform_mz
        self.transform_rt = transform_rt

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        mz = self.x[index][0]
        peak_list = self.x[index][1]
        mz_r = self.x[index][2]
        prec = self.x[index][3]
        glycan_type = self.x[index][4]
        RT = self.x[index][5]
        mode = self.x[index][6]
        lc = self.x[index][7]
        modification = self.x[index][8]
        trap = self.x[index][9]
        out = self.y[index]

        if self.transform_mz:
            mz = self.transform_mz(mz)

        if self.transform_rt:
            RT = self.transform_rt(RT)

        return (
            torch.FloatTensor(mz),
            torch.FloatTensor(peak_list),
            torch.FloatTensor(mz_r),
            torch.FloatTensor(prec),
            torch.LongTensor([glycan_type]),
            torch.FloatTensor([RT]),
            torch.LongTensor([mode]),
            torch.LongTensor([lc]),
            torch.LongTensor([modification]),
            torch.LongTensor([trap]),
            torch.LongTensor([out]),
        )

class SeqSimpleDataset(SimpleDataset):
    """SimpleDataset (CNN-style features + augmentation) plus BPE-tokenized decoder
    targets, for training either generative model. Keeps the integer class label
    (y_class) for the CNN decoder's optional auxiliary classification loss.

    y_class: list[int]  -- glycans.index(...) labels, same as SimpleDataset's `y`
    y_str:   list[str]  -- raw IUPAC strings, tokenized once here at construction
    """

    def __init__(self, x, y_class, y_str, tokenizer, transform_mz=None, transform_rt=None,
                 max_target_len=None):
        super().__init__(x, y_class, transform_mz=transform_mz, transform_rt=transform_rt)
        self.pad_id = tokenizer.vocab[tokenizer.special_tokens['pad_token']]
        ids = tokenizer.encode(list(y_str))["token_ids"]
        # BPETokenizer.encode() pads to its fixed max_seq_length (512); trim down to the
        # longest real sequence in this set so the decoder isn't wasting compute on padding.
        nonpad = (ids != self.pad_id).any(dim=0).nonzero().max().item() + 1
        if max_target_len is not None:
            nonpad = min(nonpad, max_target_len)
        self.encoded_targets = ids[:, :nonpad].contiguous()
        self.target_len = nonpad

    def __getitem__(self, index):
        base = super().__getitem__(index)
        tgt = self.encoded_targets[index]
        decoder_input_ids = tgt[:-1].clone()
        target_labels = tgt[1:].clone()
        tgt_key_padding_mask = (decoder_input_ids == self.pad_id)
        return base + (decoder_input_ids, tgt_key_padding_mask, target_labels)

#########################################################################################################
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-8):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


def make_norm(norm_type, dim):
    if norm_type == "layer":
        return nn.LayerNorm(dim)
    if norm_type == "rms":
        return RMSNorm(dim)
    raise ValueError(f"Unknown norm_type={norm_type!r}. Use 'layer' or 'rms'.")


def make_activation(name):
    if name == "relu":
        return nn.ReLU()
    if name == "gelu":
        return nn.GELU()
    if name == "leaky_relu":
        return nn.LeakyReLU()
    if name == "silu":
        return nn.SiLU()
    if name == "elu":
        return nn.ELU()
    raise ValueError(f"Unknown activation={name!r}.")


class DenseFeedForward(nn.Module):
    def __init__(self, d_model, ff_dim, dropout=0.2, activation="gelu"):
        super().__init__()
        self.net = nn.Sequential( nn.Linear(d_model, ff_dim),
                                  make_activation(activation),
                                  nn.Dropout(dropout),
                                  nn.Linear(ff_dim, d_model))
    def forward(self, x, padding_mask=None):
        return self.net(x)
    def get_aux_loss(self):
        return None


class MoEFeedForward(nn.Module):
    def __init__(self, d_model, ff_dim, num_experts=4, top_k=2, dropout=0.2, activation="gelu"):
        super().__init__()
        if top_k < 1 or top_k > num_experts:
            raise ValueError("top_k must be between 1 and num_experts.")
        self.num_experts = num_experts
        self.top_k = top_k
        self.last_aux_loss = None
        self.router = nn.Linear(d_model, num_experts)
        self.experts = nn.ModuleList([nn.Sequential(nn.Linear(d_model, ff_dim),
                                                    make_activation(activation),
                                                    nn.Dropout(dropout),
                                                    nn.Linear(ff_dim, d_model)) for _ in range(num_experts)])

    def load_balancing_loss(self, gate_probs, top_indices, padding_mask=None):
        selected_experts = F.one_hot(top_indices, num_classes=self.num_experts).float().sum(dim=-2)
        if padding_mask is not None:
            valid_mask = (~padding_mask).float().unsqueeze(-1)
            valid_count = valid_mask.sum().clamp_min(1.0)
            importance = (gate_probs * valid_mask).sum(dim=(0, 1)) / valid_count
            load = (selected_experts * valid_mask).sum(dim=(0, 1)) / (valid_count * self.top_k)
        else:
            importance = gate_probs.mean(dim=(0, 1))
            load = selected_experts.mean(dim=(0, 1)) / self.top_k
        return self.num_experts * torch.sum(importance * load)

    def forward(self, x, padding_mask=None):
        gate_logits = self.router(x)
        gate_probs = torch.softmax(gate_logits, dim=-1)
        top_weights, top_indices = torch.topk(gate_probs, k=self.top_k, dim=-1)
        top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True).clamp_min(1e-9)
        self.last_aux_loss = self.load_balancing_loss(gate_probs=gate_probs,
                                                      top_indices=top_indices,
                                                      padding_mask=padding_mask)
        expert_outputs = torch.stack([expert(x) for expert in self.experts], dim=2)
        gather_index = top_indices.unsqueeze(-1).expand(*top_indices.shape, x.size(-1))
        selected_outputs = torch.gather(expert_outputs, dim=2, index=gather_index)
        return (selected_outputs * top_weights.unsqueeze(-1)).sum(dim=2)

    def get_aux_loss(self):
        return self.last_aux_loss


class CandyTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model,nhead, ff_dim, encoder_type="dense", norm_type="layer", dropout=0.2,
                 activation="gelu", num_experts=4, moe_top_k=2, norm_first=True):
        super().__init__()

        self.norm_first = norm_first
        self.norm1 = make_norm(norm_type, d_model)
        self.norm2 = make_norm(norm_type, d_model)

        self.attn = nn.MultiheadAttention( embed_dim=d_model,
                                           num_heads=nhead,
                                           dropout=dropout,
                                           batch_first=True)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)

        if encoder_type == "dense":
            self.ff = DenseFeedForward(d_model=d_model,
                                       ff_dim=ff_dim,
                                       dropout=dropout,
                                       activation=activation)
        elif encoder_type == "moe":
            self.ff = MoEFeedForward(d_model=d_model,
                                     ff_dim=ff_dim,
                                     num_experts=num_experts,
                                     top_k=moe_top_k,
                                     dropout=dropout,
                                     activation=activation)
        else:
            raise ValueError(f"Unknown encoder_type={encoder_type!r}. Use 'dense' or 'moe'.")

    def _mask_padding(self, x, padding_mask):
        if padding_mask is not None:
            x = x.masked_fill(padding_mask.unsqueeze(-1), 0.0)
        return x

    def forward(self, src, src_mask=None, src_key_padding_mask=None, is_causal=False):
        if self.norm_first:
            attn_input = self.norm1(src)
            attn_out, _ = self.attn( attn_input, attn_input, attn_input, attn_mask=src_mask,
                                     key_padding_mask=src_key_padding_mask, need_weights=False, is_causal=is_causal )
            src = src + self.dropout1(attn_out)
            src = self._mask_padding(src, src_key_padding_mask)

            ff_out = self.ff(self.norm2(src), padding_mask=src_key_padding_mask)
            src = src + self.dropout2(ff_out)
            src = self._mask_padding(src, src_key_padding_mask)
        else:
            attn_out, _ = self.attn(src, src, src, attn_mask=src_mask, key_padding_mask=src_key_padding_mask,
                                    need_weights=False, is_causal=is_causal)
            src = self.norm1(src + self.dropout1(attn_out))
            src = self._mask_padding(src, src_key_padding_mask)

            ff_out = self.ff(src, padding_mask=src_key_padding_mask)
            src = self.norm2(src + self.dropout2(ff_out))
            src = self._mask_padding(src, src_key_padding_mask)

        return src

    def get_aux_loss(self):
        return self.ff.get_aux_loss()


class CandyTransformerEncoder(nn.Module):
    def __init__(self, encoder_layer, num_layers, norm=None):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(encoder_layer) for _ in range(num_layers)])
        self.norm = norm
        self.last_aux_loss = None

    def forward(self, src, mask=None, src_key_padding_mask=None, is_causal=False):
        output = src
        aux_losses = []
        for layer in self.layers:
            output = layer(output, src_mask=mask, src_key_padding_mask=src_key_padding_mask, is_causal=is_causal)
            aux_loss = layer.get_aux_loss()
            if aux_loss is not None:
                aux_losses.append(aux_loss)
        if self.norm is not None:
            output = self.norm(output)
        if aux_losses:
            self.last_aux_loss = torch.stack(aux_losses).mean()
        else:
            self.last_aux_loss = torch.tensor(0.0, device=output.device, dtype=output.dtype)
        return output
    def get_aux_loss(self):
        return self.last_aux_loss


class CandyCrunch_Transformer(nn.Module):
    """Encode a peak list and autoregressively decode an IUPAC token sequence."""

    def __init__(self, vocab_size, input_precursor_dim=None, heads=None, layers=None, ff_dim=None, peak_dim=2,
                 metadata_dim=24, dropout=0.2, peak_encoder="linear", encoder_type="dense",
                 norm_type="layer", activation="leaky_relu", encoder_activation="gelu", peak_hidden_dim=None,
                 lambda_min=10 ** -2.5, lambda_max=10 ** 3.3, use_resunits=False, num_experts=4, moe_top_k=2,
                 norm_first=True, encoder_final_norm=True, d_model=256, dec_heads=8, dec_layers=3,
                 dec_ff_dim=1024, dec_dropout=0.1, max_target_len=512,
                 pad_token_id=0, bos_token_id=1, eos_token_id=2):
        super().__init__()

        if ff_dim is None or heads is None or layers is None:
            raise ValueError("ff_dim, heads, and layers must be provided.")

        if peak_hidden_dim is None:
            peak_hidden_dim = ff_dim // 2

        if peak_hidden_dim % heads != 0:
            raise ValueError(
                f"peak_hidden_dim must be divisible by heads. "
                f"Got peak_hidden_dim={peak_hidden_dim}, heads={heads}.")

        self.peak_encoder = peak_encoder
        self.encoder_type = encoder_type
        self.norm_type = norm_type
        self.use_resunits = use_resunits
        self.lambda_min = lambda_min
        self.lambda_max = lambda_max
        self.vocab_size = vocab_size
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id

        if peak_encoder == "linear":
            self.peak_projection = nn.Sequential( nn.Linear(peak_dim, peak_hidden_dim),
                                                  make_norm(norm_type, peak_hidden_dim),
                                                  make_activation(activation))

        elif peak_encoder == "fourier":
            self.mz_encoding_dim = peak_hidden_dim
            self.peak_extra_dim = max(peak_dim - 1, 0)
            if self.mz_encoding_dim % 2 != 0:
                raise ValueError("mz_encoding_dim must be even.")

            self.mz_mlp = nn.Sequential( nn.Linear(self.mz_encoding_dim, peak_hidden_dim),
                                         make_norm(norm_type, peak_hidden_dim),
                                         make_activation(activation),
                                         nn.Linear(peak_hidden_dim, peak_hidden_dim),
                                         make_norm(norm_type, peak_hidden_dim),
                                         make_activation(activation))

            peak_mlp_input_dim = peak_hidden_dim + self.peak_extra_dim

            self.peak_mlp = nn.Sequential(nn.Linear(peak_mlp_input_dim, peak_hidden_dim),
                                          make_norm(norm_type, peak_hidden_dim),
                                          make_activation(activation),
                                          nn.Dropout(dropout),
                                          nn.Linear(peak_hidden_dim, peak_hidden_dim),
                                          make_norm(norm_type, peak_hidden_dim),
                                          make_activation(activation))
        else:
            raise ValueError(f"Unknown peak_encoder={peak_encoder!r}. Use 'linear' or 'fourier'.")

        self.cls_token = nn.Parameter(torch.zeros(1, 1, peak_hidden_dim))

        encoder_layer = CandyTransformerEncoderLayer( d_model=peak_hidden_dim,
                                                      nhead=heads,
                                                      ff_dim=ff_dim,
                                                      encoder_type=encoder_type,
                                                      norm_type=norm_type,
                                                      dropout=dropout,
                                                      activation=encoder_activation,
                                                      num_experts=num_experts,
                                                      moe_top_k=moe_top_k,
                                                      norm_first=norm_first)

        final_norm = make_norm(norm_type, peak_hidden_dim) if encoder_final_norm else None
        self.transformer = CandyTransformerEncoder(encoder_layer, num_layers=layers, norm=final_norm)

        self.type_emb = nn.Embedding(5, metadata_dim)
        self.mode_emb = nn.Embedding(3, metadata_dim)
        self.lc_emb = nn.Embedding(4, metadata_dim)
        self.modification_emb = nn.Embedding(4, metadata_dim)
        self.trap_emb = nn.Embedding(5, metadata_dim)

        self.prec_block = nn.Sequential(nn.Linear(input_precursor_dim, metadata_dim),
                                        make_norm(norm_type, metadata_dim),
                                        make_activation(activation))

        self.rt_block = nn.Sequential(nn.Linear(1, metadata_dim),
                                      make_norm(norm_type, metadata_dim),
                                      make_activation(activation))

        self.memory_proj = nn.Linear(peak_hidden_dim, d_model)
        self.meta_proj = nn.Linear(7 * metadata_dim, d_model)
        self.tgt_tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.tgt_pos_emb = nn.Embedding(max_target_len, d_model)
        decoder_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=dec_heads,
                                                   dim_feedforward=dec_ff_dim, dropout=dec_dropout,
                                                   batch_first=True, activation="gelu", norm_first=True)
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=dec_layers,
                                             norm=nn.LayerNorm(d_model))
        self.fc_out = nn.Linear(d_model, vocab_size)

    def encode_mz(self, mz):
        half_dim = self.mz_encoding_dim // 2
        wavelengths = (self.lambda_min * (self.lambda_max / self.lambda_min) **
                       (torch.arange(half_dim, dtype=mz.dtype, device=mz.device) / max(half_dim - 1, 1)))
        angles = 2.0 * torch.pi * mz / wavelengths.view(1, 1, half_dim)
        return torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    def make_peak_embedding(self, peak_list):
        if self.peak_encoder == "linear":
            return self.peak_projection(peak_list)
        if self.peak_encoder == "fourier":
            mz = peak_list[..., 0:1]
            mz_encoded = self.encode_mz(mz)
            mz_embedding = self.mz_mlp(mz_encoded)
            if self.peak_extra_dim > 0:
                peak_extra = peak_list[..., 1:1 + self.peak_extra_dim]
                return self.peak_mlp(torch.cat([mz_embedding, peak_extra], dim=-1))
            return self.peak_mlp(mz_embedding)
        raise ValueError(f"Unknown peak_encoder={self.peak_encoder!r}.")

    def get_aux_loss(self):
        aux_loss = self.transformer.get_aux_loss()
        if aux_loss is None:
            return torch.tensor(0.0, device=self.cls_token.device, dtype=self.cls_token.dtype)
        return aux_loss
    def encode(self, peak_list, precursor, glycan_type, rt, mode, lc, modification, trap):
        batch_size = peak_list.size(0)
        peak_padding_mask = peak_list.abs().sum(dim=-1) == 0
        peak_features = self.make_peak_embedding(peak_list)
        if self.use_resunits:
            peak_features = self.peak_res_block(peak_features,peak_padding_mask=peak_padding_mask)
        cls_token = self.cls_token.expand(batch_size, -1, -1)
        peak_features = torch.cat([cls_token, peak_features], dim=1)
        cls_padding = torch.zeros(batch_size, 1, dtype=torch.bool, device=peak_padding_mask.device)
        transformer_padding_mask = torch.cat([cls_padding, peak_padding_mask], dim=1)
        peak_features = self.transformer(peak_features,src_key_padding_mask=transformer_padding_mask)
        glycan_type = self.type_emb(glycan_type).squeeze(1)
        mode = self.mode_emb(mode).squeeze(1)
        lc = self.lc_emb(lc).squeeze(1)
        modification = self.modification_emb(modification).squeeze(1)
        trap = self.trap_emb(trap).squeeze(1)
        precursor = self.prec_block(precursor)
        rt = self.rt_block(rt)
        metadata = torch.cat([precursor, glycan_type, rt, mode, lc, modification, trap], dim=1)
        memory = torch.cat([self.memory_proj(peak_features), self.meta_proj(metadata).unsqueeze(1)], dim=1)
        memory_padding_mask = torch.cat([transformer_padding_mask, cls_padding], dim=1)
        return memory, memory_padding_mask

    def decode_step(self, memory, tgt_input_ids, tgt_key_padding_mask=None, memory_key_padding_mask=None):
        seq_len = tgt_input_ids.size(1)
        positions = torch.arange(seq_len, device=tgt_input_ids.device)
        tgt = self.tgt_tok_emb(tgt_input_ids) + self.tgt_pos_emb(positions).unsqueeze(0)
        causal_mask = nn.Transformer.generate_square_subsequent_mask(
            seq_len, device=tgt_input_ids.device, dtype=torch.bool)
        hidden = self.decoder(tgt=tgt, memory=memory, tgt_mask=causal_mask,
                              tgt_key_padding_mask=tgt_key_padding_mask,
                              memory_key_padding_mask=memory_key_padding_mask)
        return self.fc_out(hidden)

    def forward(self, peak_list, precursor, glycan_type, rt, mode, lc, modification, trap,
                tgt_input_ids, tgt_key_padding_mask=None):
        memory, memory_key_padding_mask = self.encode(
            peak_list, precursor, glycan_type, rt, mode, lc, modification, trap)
        return self.decode_step(memory, tgt_input_ids, tgt_key_padding_mask, memory_key_padding_mask)
