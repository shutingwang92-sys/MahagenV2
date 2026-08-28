#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import math
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F

# ---- graceful fallback for smiles augmentation ----
try:
    from smiles_enumerator import SmilesEnumerator  # optional
except Exception:
    class SmilesEnumerator:
        def randomize_smiles(self, s: str) -> str:
            return s

class InvalidArgumentError(Exception):
    pass

# ==========================================
# 核心补丁 1：加入 Transformer 必备的位置编码
# ==========================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe.unsqueeze(0))

    def forward(self, x):
        # x is [Batch, SeqLen, d_model]
        return x + self.pe[:, :x.size(1), :]


class StackAugmentedRNN(nn.Module):
    def __init__(self, input_size, hidden_size, output_size, layer_type='Transformer',
                 n_layers=1, is_bidirectional=False, has_stack=False,
                 stack_width=None, stack_depth=None, use_cuda=None,
                 optimizer_instance=torch.optim.Adam, lr=0.01,
                 cond_dim: int = 0, cond_scale: float = 1.0):
        super(StackAugmentedRNN, self).__init__()

        # 允许 Transformer 选项通过
        if layer_type not in ['GRU', 'LSTM', 'Transformer']:
            raise InvalidArgumentError('Layer type must be GRU, LSTM, or Transformer')
            
        self.layer_type = layer_type
        self.is_bidirectional = is_bidirectional
        self.num_dir = 2 if self.is_bidirectional else 1
        self.has_cell = (layer_type == 'LSTM')
        self.has_stack = has_stack
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        
        if self.has_stack:
            self.stack_width = stack_width
            self.stack_depth = stack_depth

        self.use_cuda = torch.cuda.is_available() if use_cuda is None else use_cuda
        self.n_layers = n_layers

        # ===== z 条件向量设置 =====
        self.cond_dim = int(cond_dim)
        self.cond_scale = float(cond_scale)
        self._cond_vec = None
        if self.cond_dim > 0:
            self.cond2h = nn.Linear(self.cond_dim, self.n_layers * self.num_dir * self.hidden_size, bias=False)
            self.cond2in = nn.Linear(self.cond_dim, self.hidden_size, bias=False)

        if self.has_stack and self.layer_type != 'Transformer':
            self.stack_controls_layer = nn.Linear(self.hidden_size * self.num_dir, 3)
            self.stack_input_layer = nn.Linear(self.hidden_size * self.num_dir, self.stack_width)

        self.encoder = nn.Embedding(input_size, hidden_size)
        rnn_input_size = hidden_size + (stack_width if self.has_stack and self.layer_type != 'Transformer' else 0)

        # ==========================================
        # 初始化模型骨架
        # ==========================================
        if self.layer_type == 'Transformer':
            self.pos_encoder = PositionalEncoding(hidden_size)
            nhead = 8 if hidden_size % 8 == 0 else 4
            encoder_layers = nn.TransformerEncoderLayer(
                d_model=hidden_size, nhead=nhead, dim_feedforward=hidden_size * 4,
                dropout=0.1, batch_first=True
            )
            self.transformer = nn.TransformerEncoder(encoder_layers, num_layers=n_layers)
        elif self.layer_type == 'LSTM':
            self.rnn = nn.LSTM(rnn_input_size, hidden_size, n_layers, bidirectional=self.is_bidirectional)
        else:
            self.rnn = nn.GRU(rnn_input_size, hidden_size, n_layers, bidirectional=self.is_bidirectional)

        self.decoder = nn.Linear(hidden_size * self.num_dir, output_size)
        self.log_softmax = torch.nn.LogSoftmax(dim=1)

        if self.use_cuda:
            self = self.cuda()
        self.criterion = nn.CrossEntropyLoss()
        self.lr = lr
        self.optimizer_instance = optimizer_instance
        self.optimizer = self.optimizer_instance(self.parameters(), lr=lr, weight_decay=0.00001)

    # ======= z 条件注入逻辑 =======
    def set_condition(self, z: torch.Tensor, scale: float = None):
        if self.cond_dim <= 0:
            return
        if z.dim() == 1:
            z = z.view(1, -1)
        if self.use_cuda:
            z = z.cuda()
        self._cond_vec = z.contiguous()
        if scale is not None:
            self.cond_scale = float(scale)

    def clear_condition(self):
        self._cond_vec = None

    def _cond_in_bias(self):
        if self.cond_dim <= 0 or self._cond_vec is None:
            return None
        b = self.cond2in(self._cond_vec) * self.cond_scale
        return b

    def _cond_h_bias(self):
        if self.cond_dim <= 0 or self._cond_vec is None:
            return None
        b = self.cond2h(self._cond_vec) * self.cond_scale
        b = b.view(self.n_layers * self.num_dir, 1, self.hidden_size)
        return b

    def load_model(self, path):
        weights = torch.load(path, map_location='cpu' if not self.use_cuda else None)
        self.load_state_dict(weights, strict=False)

    def save_model(self, path):
        torch.save(self.state_dict(), path)

    def change_lr(self, new_lr):
        self.optimizer = self.optimizer_instance(self.parameters(), lr=new_lr)
        self.lr = new_lr

    # ==========================================
    # 单步前向传播 (给采样和 PPO 用)
    # ==========================================
    def forward(self, inp, hidden, stack):
        if self.layer_type == 'Transformer':
            # 将历史隐状态和当前字符拼接
            seq = torch.cat([hidden, inp.view(1, 1)], dim=1) if hidden is not None else inp.view(1, 1)
            emb = self.encoder(seq)

            if self.cond_dim > 0 and self._cond_vec is not None:
                b = self._cond_in_bias()
                emb = emb + b.unsqueeze(1) 

            # 加入位置编码
            emb = self.pos_encoder(emb)

            # 生成因果掩码防作弊
            seq_len = seq.size(1)
            mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(emb.device)

            out = self.transformer(emb, mask=mask, is_causal=True)
            output = self.decoder(out[:, -1, :]) # 取最后一个位置去预测

            return output, seq, stack

        # --- RNN 老逻辑 ---
        emb = self.encoder(inp.view(1, -1))
        if self.cond_dim > 0 and self._cond_vec is not None:
            b = self._cond_in_bias()
            emb = emb + b.view(1, 1, -1)

        if self.has_stack:
            hidden_ = hidden[0] if self.has_cell else hidden
            hidden_2_stack = torch.cat((hidden_[0], hidden_[1]), dim=1) if self.is_bidirectional else hidden_.squeeze(0)
            stack_controls = F.softmax(self.stack_controls_layer(hidden_2_stack), dim=1)
            stack_input = torch.tanh(self.stack_input_layer(hidden_2_stack.unsqueeze(0)))
            stack = self.stack_augmentation(stack_input.permute(1, 0, 2), stack, stack_controls)
            stack_top = stack[:, 0, :].unsqueeze(0)
            emb = torch.cat((emb, stack_top), dim=2)

        output, next_hidden = self.rnn(emb.view(1, 1, -1), hidden)
        output = self.decoder(output.view(1, -1))
        return output, next_hidden, stack

    def stack_augmentation(self, input_val, prev_stack, controls):
        batch_size = prev_stack.size(0)
        controls = controls.view(-1, 3, 1, 1)
        zeros_at_the_bottom = torch.zeros(batch_size, 1, self.stack_width)
        zeros_at_the_bottom = Variable(zeros_at_the_bottom.cuda()) if self.use_cuda else Variable(zeros_at_the_bottom)
        a_push, a_pop, a_no_op = controls[:, 0], controls[:, 1], controls[:, 2]
        stack_down = torch.cat((prev_stack[:, 1:], zeros_at_the_bottom), dim=1)
        stack_up = torch.cat((input_val, prev_stack[:, :-1]), dim=1)
        new_stack = a_no_op * prev_stack + a_push * stack_up + a_pop * stack_down
        return new_stack

    def init_hidden(self):
        if self.layer_type == 'Transformer':
            # Transformer 用不到 RNN 的 hidden state，这里返回空历史作为开头
            return None

        t = torch.zeros(self.n_layers * self.num_dir, 1, self.hidden_size)
        h = Variable(t.cuda()) if self.use_cuda else Variable(t)
        if self.cond_dim > 0 and self._cond_vec is not None:
            h = h + self._cond_h_bias()
        return h

    def init_cell(self):
        t = torch.zeros(self.n_layers * self.num_dir, 1, self.hidden_size)
        c = Variable(t.cuda()) if self.use_cuda else Variable(t)
        return c

    def init_stack(self):
        result = torch.zeros(1, self.stack_depth, self.stack_width)
        return Variable(result.cuda()) if self.use_cuda else Variable(result)

    # ==========================================
    # 核心补丁 2：给预训练用的 Transformer 并行加速
    # ==========================================
    def train_step(self, inp, target, do_backward=True):
        if self.layer_type == 'Transformer':
            # 整句话直接并行计算，速度起飞！
            seq = inp.unsqueeze(0) # [1, SeqLen]
            emb = self.encoder(seq)
            
            if self.cond_dim > 0 and self._cond_vec is not None:
                emb = emb + self._cond_in_bias().unsqueeze(1)
            emb = self.pos_encoder(emb)

            seq_len = seq.size(1)
            mask = nn.Transformer.generate_square_subsequent_mask(seq_len).to(emb.device)
            
            out = self.transformer(emb, mask=mask, is_causal=True)
            logits = self.decoder(out.squeeze(0)) # [SeqLen, output_size]
            
            loss = self.criterion(logits, target)
            if do_backward:
                loss.backward()
            return float(loss.item())

        # --- RNN 老逻辑 ---
        hidden = self.init_hidden()
        if self.has_cell:
            cell = self.init_cell()
            hidden = (hidden, cell)
        stack = self.init_stack() if self.has_stack else None
    
        loss = 0.0
        for c in range(len(inp)):
            output, hidden, stack = self(inp[c], hidden, stack)
            loss = loss + self.criterion(output, target[c].unsqueeze(0))
    
        loss = loss / max(1, len(inp))
        if do_backward:
            loss.backward()  
        return float(loss.item())

    @torch.no_grad()
    def evaluate(self, data, prime_str='<', end_token='>', predict_len=100):
        hidden = self.init_hidden()
        if self.has_cell:
            cell = self.init_cell()
            hidden = (hidden, cell)
        stack = self.init_stack() if self.has_stack else None
    
        prime_input = data.char_tensor(prime_str)
        if self.use_cuda:                        
            prime_input = prime_input.cuda()      
        new_sample = prime_str
    
        for p in range(len(prime_str)-1):
            _, hidden, stack = self.forward(prime_input[p], hidden, stack)
        inp = prime_input[-1]
    
        for _ in range(predict_len):
            output, hidden, stack = self.forward(inp, hidden, stack)
            probs = torch.softmax(output, dim=1)
            top_i = torch.multinomial(probs.view(-1), 1)[0].cpu().numpy()
            predicted_char = data.all_characters[top_i]
            new_sample += predicted_char
            inp = data.char_tensor(predicted_char)
            if self.use_cuda:                    
                inp = inp.cuda()                  
            if predicted_char == end_token:
                break
        return new_sample