import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadPlusAttention(nn.Module):
    def __init__(self, n_heads, att_dim, att_out_dim, soft_temperature, dim_q, dim_k, dim_v, save_fig=True):
        super(MultiHeadPlusAttention, self).__init__()
        assert (att_dim % n_heads) == 0, "n_heads must divide att_dim"
        self.att_dim = att_dim
        self.att_out_dim = att_out_dim
        self.head_att_dim = att_dim // n_heads
        self.n_heads = n_heads
        self.temperature = self.head_att_dim ** 0.5 / soft_temperature
        self.save_fig = save_fig

        self.use_topk = False
        self.use_residual = False
        self.use_gate = False
        self.top_k = 7

        self.fc_q = nn.Linear(dim_q, self.att_dim, bias=False)
        self.fc_k = nn.Linear(dim_k, self.att_dim, bias=False)
        self.fc_v = nn.Linear(dim_v, self.att_dim)

        self.gate_fc = nn.Linear(self.att_dim, 1)
        self.layer_norm = nn.LayerNorm(self.head_att_dim)

        self.fc_final = nn.Linear(self.att_dim, self.att_out_dim)

    def forward(self, q, k, v):
        # q.shape = (batch, N, dim)
        batch_size = q.shape[0]
        # shape = (batch*N, att_dim)->(batch, N, heads, head_att_dim)->(batch, heads, N, head_att_dim)
        q = self.fc_q(q.view(-1, q.shape[2])).view(batch_size, -1, self.n_heads, self.head_att_dim).transpose(1, 2)
        k = self.fc_k(k.view(-1, k.shape[2])).view(batch_size, -1, self.n_heads, self.head_att_dim).transpose(1, 2)
        v = self.fc_v(v.view(-1, v.shape[2])).view(batch_size, -1, self.n_heads, self.head_att_dim).transpose(1, 2)
        # shape = (batch, heads, N, head_att_dim)*(batch, heads, head_att_dim, N)
        alpha = F.softmax(torch.matmul(q/self.temperature, k.transpose(-2, -1)), dim=-1)  # shape = (batch, heads, N, N)

        if self.use_topk:
            # topk 稀疏注意力，仅关注最有效的k个相互智能体
            top_k = min(self.top_k, alpha.shape[-1])
            val, idx = torch.topk(alpha, top_k, dim=-1)
            alpha = torch.zeros_like(alpha).scatter(-1, idx, F.softmax(val, dim=-1))

        heads_out = torch.matmul(alpha, v)  # shape = (batch, heads, N, head_att_dim)

        if self.use_residual:
            # residual 跨注意力，更好的建模智能体之间的交互关系
            self_att = F.softmax(torch.matmul(heads_out, heads_out.transpose(-2, -1)) / self.temperature, dim=-1)
            self_output = torch.matmul(self_att, heads_out)  # shape = (batch, heads, N, head_att_dim)
            heads_out = self.layer_norm(heads_out + self_output + q)

        # shape = (batch, heads, N, head_att_dim)->(batch, N, heads, head_att_dim)->(batch, N, att_dim)
        att_result = heads_out.transpose(1, 2).reshape(batch_size, -1, self.att_dim)

        if self.use_gate:
            # gate 门控注意力，过滤噪声信息
            gate = torch.sigmoid(self.gate_fc(att_result))  # shape = (batch, N, 1)
            # shape = (batch, heads, N, head_att_dim)*(batch, 1, N, 1)
            gated_output = heads_out * gate.unsqueeze(1) + q * (1-gate.unsqueeze(1))  # shape = (batch, heads, N, head_att_dim)
            att_result = gated_output.transpose(1, 2).reshape(batch_size, -1, self.att_dim)  # (batch, N, att_dim)

        result = self.fc_final(att_result)  # shape = (batch, N, att_out_dim)

        if self.save_fig:
            self.debug_cache = {
                "att_result": att_result.detach().cpu(),
                "result": result.detach().cpu(),
                # "gamma": gamma.detach().cpu(),
                # "task_embed": task_embed.detach().cpu(),
            }
        return result

    def get_debug_cache(self):
        return self.debug_cache
