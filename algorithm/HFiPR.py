import pdb
import torch
import torch.nn as nn
import torch.nn.functional as F
from util.net import *
from util.attention import MultiHeadAttention
from util.multihead import MultiHeadPlusAttention
# from algorithm.vdn_qmix import QMIX_Net
import numpy as np
import copy
import time
import math
from collections import deque
from sklearn.cluster import KMeans
from torch.optim.lr_scheduler import StepLR
# from kmeans_pytorch import kmeans


class ATT_MIX(nn.Module):
    '''
    net for attention mixed
    '''
    def __init__(self, args):
        super(ATT_MIX, self).__init__()
        self.args = args
        self.N = args.N
        self.state_dim = args.state_dim
        self.mix_input_dim = args.state_dim + args.N * args.att_out_dim
        self.batch_size = args.batch_size
        self.qmix_hidden_dim = args.qmix_hidden_dim
        self.hyper_hidden_dim = args.hyper_hidden_dim
        self.hyper_layers_num = args.hyper_layers_num

        self.state_fc = nn.Linear(args.state_dim, args.state_dim)
        self.state_gru = nn.GRUCell(args.state_dim, args.N*args.state_embed_dim)
        self.state_gru_hidden = None
        self.dim_q = args.state_embed_dim
        self.att_type = args.att_type
        self.save_att_fig = args.save_att_fig
        if self.att_type == 'base':
            self.attention_net = MultiHeadAttention(args.n_heads, args.att_dim, args.att_out_dim, args.soft_temperature,
                                                    self.dim_q, args.he2r_embedding_dim, args.he2r_embedding_dim)
        elif self.att_type == 'base_plus':
            self.attention_net = MultiHeadPlusAttention(args.n_heads, args.att_dim, args.att_out_dim, args.soft_temperature,
                                                        self.dim_q, args.he2r_embedding_dim, args.he2r_embedding_dim)
        else:
            self.attention_net = MultiHeadAttention(args.n_heads, args.att_dim, args.att_out_dim, args.soft_temperature,
                                                    self.dim_q, args.he2r_embedding_dim, args.he2r_embedding_dim)

        """
        w1:(N, qmix_hidden_dim)
        b1:(1, qmix_hidden_dim)
        w2:(qmix_hidden_dim, 1)
        b2:(1, 1)

        """
        if self.hyper_layers_num == 2:
            print("hyper_layers_num=2")
            self.hyper_w1 = nn.Sequential(nn.Linear(self.mix_input_dim, self.hyper_hidden_dim),
                                          nn.ReLU(),
                                          nn.Linear(self.hyper_hidden_dim, self.N * self.qmix_hidden_dim))
            self.hyper_w2 = nn.Sequential(nn.Linear(self.mix_input_dim, self.hyper_hidden_dim),
                                          nn.ReLU(),
                                          nn.Linear(self.hyper_hidden_dim, self.qmix_hidden_dim * 1))
        elif self.hyper_layers_num == 1:
            print("hyper_layers_num=1")
            self.hyper_w1 = nn.Linear(self.mix_input_dim, self.N * self.qmix_hidden_dim)
            self.hyper_w2 = nn.Linear(self.mix_input_dim, self.qmix_hidden_dim * 1)
        else:
            print("wrong!!!")

        self.hyper_b1 = nn.Linear(self.mix_input_dim, self.qmix_hidden_dim)
        self.hyper_b2 = nn.Sequential(nn.Linear(self.mix_input_dim, self.qmix_hidden_dim),
                                      nn.ReLU(),
                                      nn.Linear(self.qmix_hidden_dim, 1))

    def forward(self, q, s, att):
        # q.shape(batch_size, max_episode_len, N)
        # s.shape(batch_size, max_episode_len,state_dim)
        
        q = q.view(-1, 1, self.N)  # (batch_size * max_episode_len, 1, N)
        s = s.reshape(-1, self.state_dim)  # (batch_size * max_episode_len, state_dim)
        att = att.reshape(-1, att.shape[2])
        state = torch.cat([s, att], dim=-1)

        w1 = torch.abs(self.hyper_w1(state))  # (batch_size * max_episode_len, N * qmix_hidden_dim)
        b1 = self.hyper_b1(state)  # (batch_size * max_episode_len, qmix_hidden_dim)
        w1 = w1.view(-1, self.N, self.qmix_hidden_dim)  # (batch_size * max_episode_len, N,  qmix_hidden_dim)
        b1 = b1.view(-1, 1, self.qmix_hidden_dim)  # (batch_size * max_episode_len, 1, qmix_hidden_dim)

        # torch.bmm: 3 dimensional tensor multiplication
        q_hidden = F.elu(torch.bmm(q, w1) + b1)  # (batch_size * max_episode_len, 1, qmix_hidden_dim)

        w2 = torch.abs(self.hyper_w2(state))  # (batch_size * max_episode_len, qmix_hidden_dim * 1)
        b2 = self.hyper_b2(state)  # (batch_size * max_episode_len,1)
        w2 = w2.view(-1, self.qmix_hidden_dim, 1)  # (batch_size * max_episode_len, qmix_hidden_dim, 1)
        b2 = b2.view(-1, 1, 1)  # (batch_size * max_episode_len, 1， 1)

        q_total = torch.bmm(q_hidden, w2) + b2  # (batch_size * max_episode_len, 1， 1)
        q_total = q_total.view(self.batch_size, -1, 1)  # (batch_size, max_episode_len, 1)
        return q_total

class HFi_NET(nn.Module):
    '''
    network for agent and agent_role
    '''
    def __init__(self, args):
        super(HFi_NET, self).__init__()

        self.N = args.N
        self.agent_embedding_dim = args.agent_embedding_dim
        self.role_embedding_dim = args.he2r_embedding_dim
        self.action_dim = args.action_dim
        self.obs_dim = args.obs_dim
        self.state_dim = args.state_dim
        self.fea_type = args.fea_type

        self.obs_encoder = ObsEncoder(args)
        self.state_encoder = StateEncoder(args)

        self.obs_projector = Projector(args)
        self.state_projector = Projector(args)
        self.inverse_dynamics = InverseDynamicsNet(args)
        self.forward_dynamics = ForwardDynamicsNet(args)

        self.global_forward_dynamics = GlobalForwardDynamicsNet(args)
        self.global_inverse_dynamics = GlobalInverseDynamicsNet(args)
        self.coordination_head = CoordinationHeadNet(args)

        # 新增：轻量蒸馏头（用于输出对齐，保持轻量避免overhead）
        self.distill_head_o = torch.nn.Linear(args.emb_dim, self.N)  # Student Q头
        self.distill_head_s = torch.nn.Linear(args.emb_dim, self.N)  # Teacher Q头

        self.distill_head = nn.Sequential(
            nn.Linear(self.agent_embedding_dim, args.emb_hidden_dim),
            nn.ReLU(),
            nn.Linear(args.emb_hidden_dim, self.agent_embedding_dim)
        )

        # 新增: 重建投影头 (从 role_dim 回 agent_dim)
        self.recon_proj = nn.Linear(self.role_embedding_dim, self.agent_embedding_dim)

        # 新增: EMA 原型中心 (可选，但强烈推荐稳定标签)
        self.register_buffer('proto_centers', torch.zeros(args.cluster_num, self.agent_embedding_dim))
        self.proto_momentum = 0.9  # EMA α


    def new_agent_embedding_forward(self, obs, last_action, state=None, detach=False):
        '''
        :param obs: [batch, N, obs_dim]
        :param last_action: [batch, N, n_actions]
        :param state: [batch, state_dim]
        :param detach:
        :return: obs_emb: [batch, N, emb_dim]
        :return: state_emb: [batch, emb_dim]
        '''
        obs_emb = self.obs_encoder(obs, last_action)
        if detach:
            obs_emb = obs_emb.detach()
        state_emb = None
        if state is not None:
            state_emb = self.state_encoder(state)
            if detach:
                state_emb = state_emb.detach()
        return obs_emb, state_emb

    def get_contrastive_loss(self, obs_emb, state_emb):
        emb_dim = obs_emb.shape[-1]
        obs_emb = obs_emb.reshape(-1, self.N, emb_dim)
        batch_size = obs_emb.shape[0]
        obs_emb_pooled = obs_emb.mean(dim=1)  # [batch, emb_dim]
        z_obs = self.obs_projector(obs_emb_pooled)  # [batch, proj_dim]
        z_state = self.state_projector(state_emb)  # [batch, proj_dim]
        sim_matrix = torch.matmul(z_obs, z_state.T) / 0.1  # [batch, batch] / temperature
        labels = torch.arange(batch_size, device=sim_matrix.device)
        loss_o2s = F.cross_entropy(sim_matrix, labels)
        loss_s2o = F.cross_entropy(sim_matrix.T, labels)

        return (loss_o2s + loss_s2o) / 2

    def get_inverse_dynamics_loss(self, obs_emb_t, obs_emb_t1, action_t):
        '''
        :param obs_emb_t: [batch*N, emb_dim]
        :param obs_emb_t1: [batch*N, emb_dim]
        :param action_t: [batch, n_agents]
        :return:
        '''
        action_logits = self.inverse_dynamics(obs_emb_t, obs_emb_t1)
        action_logits_flat = action_logits.reshape(-1, self.action_dim)  # [batch*N, action_dim]
        action_t_flat = action_t.reshape(-1).long()
        inverse_loss = F.cross_entropy(action_logits_flat, action_t_flat)

        return inverse_loss

    def get_forward_dynamics_loss(self, obs_emb_t, action_t_onehot, obs_emb_t1):
        '''
        :param obs_emb_t: [batch*n_agents, emb_dim]
        :param action_t_onehot: [batch, n_agents, n_actions]
        :param obs_emb_t1: [batch*n_agents, emb_dim]
        :return:
        '''
        action_t_onehot = action_t_onehot.reshape(-1, self.action_dim)
        obs_emb_t1_pred = self.forward_dynamics(obs_emb_t, action_t_onehot)
        forward_loss = F.mse_loss(obs_emb_t1_pred, obs_emb_t1.detach())

        return forward_loss

    def get_global_forward_loss(self, state_emb_t, action_agg_onehot_flat, state_emb_t1):
        state_emb_t1_pred = self.global_forward_dynamics(state_emb_t, action_agg_onehot_flat)
        return F.mse_loss(state_emb_t1_pred, state_emb_t1.detach())

    def get_global_inverse_loss(self, state_emb_t, state_emb_t1, action_agg_flat):
        action_logits = self.global_inverse_dynamics(state_emb_t, state_emb_t1)  # [batch, N*action_dim]
        action_logits_flat = action_logits.view(-1, self.action_dim)
        inverse_loss = F.cross_entropy(action_logits_flat, action_agg_flat)
        return inverse_loss

    def get_coordination_loss(self, state_emb_t, true_coord):
        pred_coord = self.coordination_head(state_emb_t)
        return F.mse_loss(pred_coord, true_coord)


    # 新增：输出对齐损失（扩展contrastive为Q/策略对齐）   暂时没有使用
    def get_output_distill_loss(self, obs_emb, state_emb, actions=None):
        """
        :param obs_emb/state_emb: embeddings
        :param actions: [batch, N] 可选，监督Q
        :return: L_Q (KL or MSE)
        """
        q_o = self.distill_head_o(obs_emb.mean(dim=1))  # 平均到全局 [batch, n_actions]
        q_s = self.distill_head_s(state_emb.mean(dim=1))
        if actions is not None:
            # 监督MSE
            target_q = q_s.gather(1, actions.unsqueeze(1)).squeeze(1)
            output_loss = F.mse_loss(q_o, target_q)
        else:
            # 无监督KL (软对齐)
            tau = 0.1
            output_loss = F.kl_div(F.log_softmax(q_o / tau, dim=-1),
                                   F.softmax(q_s / tau, dim=-1), reduction='batchmean')
        return output_loss


    def get_parameters(self):
        params = []
        params += list(self.obs_encoder.parameters())
        params += list(self.state_encoder.parameters())
        params += list(self.obs_projector.parameters())
        params += list(self.state_projector.parameters())
        params += list(self.inverse_dynamics.parameters())
        params += list(self.forward_dynamics.parameters())
        params += list(self.global_forward_dynamics.parameters())
        params += list(self.global_inverse_dynamics.parameters())
        params += list(self.coordination_head.parameters())
        return params
    def get_o_parameters(self):
        params = []
        params += list(self.obs_encoder.parameters())
        params += list(self.obs_projector.parameters())
        params += list(self.state_projector.parameters())
        params += list(self.inverse_dynamics.parameters())
        params += list(self.forward_dynamics.parameters())
        return params
    def get_s_parameters(self):
        params = []
        params += list(self.state_encoder.parameters())
        params += list(self.global_forward_dynamics.parameters())
        params += list(self.global_inverse_dynamics.parameters())
        params += list(self.coordination_head.parameters())
        return params


class HFi_Agent(object):
    def __init__(self, args):
        self.args = args
        self.N = args.N
        self.fea_type = args.fea_type
        self.action_dim = args.action_dim
        self.obs_dim = args.obs_dim
        self.state_dim = args.state_dim
        self.he2r_embedding_dim = args.he2r_embedding_dim
        self.agent_embedding_dim = args.agent_embedding_dim
        self.att_out_dim = args.att_out_dim
        self.cluster_num = args.cluster_num
        self.add_last_action = args.add_last_action
        self.max_train_steps=args.max_train_steps
        self.lr = args.lr
        self.recl_lr = args.recl_lr
        self.agent_embedding_lr = args.agent_embedding_lr
        self.gamma = args.gamma
        
        self.batch_size = args.batch_size
        self.multi_steps = args.multi_steps
        self.target_update_freq = args.target_update_freq
        self.train_hfi_freq = args.train_hfi_freq

        self.train_qkmeans_freq = args.train_qkmeans_freq
        self.train_aux_qkmeans_freq = args.train_aux_qkmeans_freq

        self.att_fig_freq = args.att_fig_freq
        self.save_att_fig = args.save_att_fig
        self.tau = args.tau
        self.hfi_tau = args.hfi_tau
        self.use_hard_update = args.use_hard_update
        self.use_lr_decay = args.use_lr_decay
        self.lr_decay_steps = args.lr_decay_steps
        self.lr_decay_rate = args.lr_decay_rate
        self.algorithm = args.algorithm
        self.device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
        self.QMIX_input_dim = args.obs_dim
        if self.add_last_action:  # with last one-hot action or not
            print("------add last action------")
            self.QMIX_input_dim += self.action_dim
        self.QMIX_input_dim += self.he2r_embedding_dim

        # agent and agent_role net
        self.HFiN = HFi_NET(args)
        self.aux_optimizer = torch.optim.Adam(self.HFiN.get_parameters(), lr=self.agent_embedding_lr)
        self.aux_o_optimizer = torch.optim.Adam(self.HFiN.get_o_parameters(), lr=self.agent_embedding_lr)
        self.aux_s_optimizer = torch.optim.Adam(self.HFiN.get_s_parameters(), lr=self.agent_embedding_lr)

        # kmeans net
        self.he2r_embedding_net = HE2R_Embedding(args)  # Linear(agent_emb -> role_emb)
        self.he2r_embedding_target_net = HE2R_Embedding(args)
        self.he2r_embedding_target_net.load_state_dict(self.he2r_embedding_net.state_dict())
        self.he2r_net_parameters = list(self.he2r_embedding_net.parameters())
        self.he2r_optimizer = torch.optim.Adam(self.he2r_net_parameters, lr=self.lr)
        self.he2r_lr_decay = StepLR(self.he2r_optimizer, step_size=self.lr_decay_steps,
                                    gamma=self.lr_decay_rate)

        # Q-mix network
        self.eval_Q_net = Q_network_RNN(args, self.QMIX_input_dim)
        self.target_Q_net = Q_network_RNN(args, self.QMIX_input_dim)
        self.target_Q_net.load_state_dict(self.eval_Q_net.state_dict())

        # attention mix network
        self.eval_mix_net = ATT_MIX(args)
        self.target_mix_net = ATT_MIX(args)
        self.target_mix_net.load_state_dict(self.eval_mix_net.state_dict())
        
        # train for eval -- Q mix and attention mix
        self.eval_parameters = list(self.eval_mix_net.parameters()) + list(self.eval_Q_net.parameters())
        self.optimizer = torch.optim.Adam(self.eval_parameters, lr=self.lr)
        self.qmix_lr_decay = StepLR(self.optimizer, step_size=self.lr_decay_steps, gamma=self.lr_decay_rate)

        self.HFiN.to(self.device)
        self.he2r_embedding_net.to(self.device)
        self.he2r_embedding_target_net.to(self.device)
        self.target_Q_net.to(self.device)
        self.eval_Q_net.to(self.device)
        self.target_mix_net.to(self.device)
        self.eval_mix_net.to(self.device)

        self.train_step = 0
        self.total_steps = 0
        self.loss_weights = {
            'q': 1.0,
            'contrastive': self.args.w_contrastive,  # 0.5
            'inverse': self.args.w_inverse,  # 0.3
            'forward': self.args.w_forward,  # 0.2
            'key_state': self.args.w_key_state,
            'global_forward': 1.0,
            'global_inverse': 0.8,
            'coordination': 0.5  # easy:0.5;hard:0.3
        }

    def get_he2r_embedding(self, obs_n, last_a):
        '''
        :param obs_n: no batch
        :param last_a: no batch
        :return: single kmeans_embedding
        '''
        he2r_obs = torch.tensor(np.array(obs_n), dtype=torch.float32).to(self.device)
        he2r_last_a = torch.tensor(np.array(last_a), dtype=torch.float32).to(self.device)
        obs_embedding, _ = self.HFiN.new_agent_embedding_forward(he2r_obs, he2r_last_a, detach=True)
        he2r_embedding = self.he2r_embedding_net(obs_embedding)
        return he2r_embedding

    def batch_he2r_embed_forward(self, batch_o, batch_a, max_episode_len, detach=False):
        self.HFiN.obs_encoder.rnn_hidden = None
        agent_embeddings = []
        for t in range(max_episode_len+1):    # t = 0,1,2...(max_episode_len-1), max_episode_len
            agent_embedding, _ = self.HFiN.new_agent_embedding_forward(batch_o[:, t].reshape(-1, self.obs_dim),
                                                                    batch_a[:, t].reshape(-1, self.action_dim),
                                                                       detach=detach)  # agent_embedding.shape=(batch_size*N, agent_embed_dim)
            agent_embedding = agent_embedding.reshape(batch_o.shape[0], self.N, -1)  # shape=(batch_size,N, agent_embed_dim)
            agent_embeddings.append(agent_embedding.reshape(batch_o.shape[0],self.N, -1))
        # Stack them according to the time (dim=1)
        agent_embeddings = torch.stack(agent_embeddings, dim=1).reshape(-1,self.agent_embedding_dim) # agent_embeddings.shape=(batch_size*(max_episode_len+1)*N, agent_embed_dim)
        he2r_embeddings = self.he2r_embedding_forward(agent_embeddings, detach=False, ema=False).reshape(-1, max_episode_len + 1, self.N, self.he2r_embedding_dim)
        agent_embeddings = agent_embeddings.reshape(-1, max_episode_len+1, self.N, self.agent_embedding_dim)
        return agent_embeddings, he2r_embeddings

    def he2r_embedding_forward(self, agent_embedding, detach=False, ema=False):
        if ema:
            output = self.he2r_embedding_target_net(agent_embedding, detach)
        else:
            output = self.he2r_embedding_net(agent_embedding)
        return output
    
    def choose_action(self, obs_n, last_onehot_a_n, kmeans_embedding, avail_a_n, epsilon):
        with torch.no_grad():
            if np.random.uniform() < epsilon:  # epsilon-greedy
                # Only available actions can be chosen
                a_n = [np.random.choice(np.nonzero(avail_a)[0]) for avail_a in avail_a_n]
            else:
                inputs = copy.deepcopy(obs_n)
                if self.add_last_action:
                    inputs = np.hstack((inputs, last_onehot_a_n))
                inputs = np.hstack((inputs, kmeans_embedding.to('cpu')))
                inputs = torch.tensor(inputs, dtype=torch.float32)
                inputs = inputs.to(self.device)

                q_value = self.eval_Q_net(inputs)
                avail_a_n = torch.tensor(avail_a_n, dtype=torch.float32)  # avail_a_n.shape=(N, action_dim)
                q_value = q_value.to('cpu')
                q_value[avail_a_n == 0] = -float('inf')  # Mask the unavailable actions

                a_n = q_value.argmax(dim=-1).numpy()
        return a_n

    def get_inputs(self, batch):
        batch_o = batch['obs_n'].to(self.device, non_blocking=True)
        batch_s = batch['s'].to(self.device, non_blocking=True)
        batch_r = batch['r'].to(self.device, non_blocking=True)
        batch_a = batch['a_n'].to(self.device, non_blocking=True)
        batch_last_a = batch['last_onehot_a_n'].to(self.device, non_blocking=True)
        batch_active = batch['active'].to(self.device, non_blocking=True)
        batch_dw = batch['dw'].to(self.device, non_blocking=True)
        batch_avail_a_n = batch['avail_a_n'].to(self.device, non_blocking=True)
        inputs = batch_o
        if self.add_last_action:
            inputs = torch.cat([inputs, batch_last_a], dim=-1)

        return inputs, batch_o, batch_s, batch_r, batch_a, batch_last_a, batch_avail_a_n, batch_active, batch_dw

    def train(self, replay_buffer, total_steps):
        self.train_step += 1
        self.total_steps = total_steps
        # Get training data
        batch, max_episode_len = replay_buffer.sample(self.batch_size)
        inputs, batch_o, batch_s, batch_r, batch_a, batch_last_a, batch_avail_a_n, batch_active, batch_dw = self.get_inputs(batch)

        if self.train_step % self.args.train_aux_he2r_freq == 0:
            _, batch_obs_emb = self._aux_o_train_step(batch_o, batch_s, batch_a, batch_last_a, max_episode_len)
            self._aux_s_train_step(batch_s, batch_a, max_episode_len, batch_obs_emb.detach())
            self.update_qmix(inputs, batch_o, batch_s, batch_r, batch_a, batch_last_a, batch_avail_a_n, batch_active,
                             batch_dw, max_episode_len, train_onlyq=False)
            return

        if self.train_step % self.args.train_he2r_freq == 0:
            self.update_qmix(inputs, batch_o, batch_s, batch_r, batch_a, batch_last_a, batch_avail_a_n, batch_active,
                             batch_dw, max_episode_len, train_onlyq=False)
            return

        self.update_qmix(inputs, batch_o, batch_s, batch_r, batch_a, batch_last_a, batch_avail_a_n, batch_active,
                         batch_dw, max_episode_len, train_onlyq=True)


    def _update_emb(self, batch_o, batch_s, batch_a, batch_a_onehot, batch_last_a, max_episode_len):
        total_contrastive_loss = 0
        total_inverse_loss = 0
        total_forward_loss = 0
        batch_size = batch_o.shape[0]
        # total_key_state_loss = 0
        obs_emb_list = []
        for t in range(max_episode_len):
            obs_t = batch_o[:, t].reshape(-1, self.obs_dim)  # [batch, n_agents, obs_shape] -> [batch*n_agents, obs_shape]
            obs_t1 = batch_o[:, t + 1].reshape(-1, self.obs_dim)
            state_t = batch_s[:, t]  # [batch, state_shape]
            action_t = batch_a[:, t]  # [batch, n_agents]
            last_action_t = batch_last_a[:, t].reshape(-1, self.action_dim)  # [batch, n_agents, n_actions] -> [batch*n_agents, n_actions]
            action_t_onehot = batch_a_onehot[:, t]  # [batch, n_agents, n_actions]
            # 获取embedding
            obs_emb_t, state_emb_t = self.HFiN.new_agent_embedding_forward(obs_t, last_action_t, state_t)
            obs_emb_t1, _ = self.HFiN.new_agent_embedding_forward(obs_t1, last_action_t, None)  # [batch*n_agents, emb_dim]
            obs_emb_list.append(obs_emb_t.reshape(batch_size, self.N, -1))
            # 计算各项损失
            contrastive_loss = self.HFiN.get_contrastive_loss(obs_emb_t, state_emb_t)
            inverse_loss = self.HFiN.get_inverse_dynamics_loss(obs_emb_t, obs_emb_t1, action_t)
            forward_loss = self.HFiN.get_forward_dynamics_loss(obs_emb_t, action_t_onehot, obs_emb_t1)
            # key_state_loss = self.HFiN.get_key_state_loss(obs_emb_t, state_t)

            total_contrastive_loss += contrastive_loss
            total_inverse_loss += inverse_loss
            total_forward_loss += forward_loss
            # total_key_state_loss += key_state_loss
        n_steps = max_episode_len
        avg_contrastive = total_contrastive_loss / n_steps
        avg_inverse = total_inverse_loss / n_steps
        avg_forward = total_forward_loss / n_steps
        # avg_key_state = total_key_state_loss / n_steps
        aux_o_loss = (self.loss_weights['contrastive'] * avg_contrastive
                    + self.loss_weights['inverse'] * avg_inverse
                    + self.loss_weights['forward'] * avg_forward
                    # + self.loss_weights['key_state'] * avg_key_state
                    )
        batch_obs_emb = torch.stack(obs_emb_list, dim=1)
        return aux_o_loss, batch_obs_emb, {
            'contrastive_loss': avg_contrastive.item(),
            'inverse_loss': avg_inverse.item(),
            'forward_loss': avg_forward.item(),
            'aux_o_loss': aux_o_loss.item()
        }

    def _update_state_emb(self, batch_s, batch_a, batch_a_onehot, max_episode_len, batch_obs_emb=None):
        total_global_forward_loss = 0
        total_global_inverse_loss = 0
        total_coordination_loss = torch.tensor(0.0)
        # state_emb_list = []

        for t in range(max_episode_len):
            state_t = batch_s[:, t]  # [batch, state_dim]
            state_t1 = batch_s[:, t + 1]
            action_t = batch_a[:, t]  # [batch, n_agents]
            action_t_onehot = batch_a_onehot[:, t]  # [batch, n_agents, action_dim]

            action_agg_onehot_flat = action_t_onehot.reshape(action_t_onehot.size(0), -1)  # [batch, n_agents * action_dim]
            action_agg_flat = action_t.reshape(-1).long()  # [batch * n_agents]

            state_emb_t = self.HFiN.state_encoder(state_t)  # [batch, emb_dim]
            state_emb_t1 = self.HFiN.state_encoder(state_t1)
            # state_emb_list.append(state_emb_t)

            global_forward_loss = self.HFiN.get_global_forward_loss(state_emb_t, action_agg_onehot_flat, state_emb_t1)
            global_inverse_loss = self.HFiN.get_global_inverse_loss(state_emb_t, state_emb_t1, action_agg_flat)

            if batch_obs_emb is not None:
                obs_emb_t = batch_obs_emb[:, t]  # [batch, n_agents, emb_dim]
                norms = obs_emb_t.norm(dim=-1, keepdim=True)
                sim_matrix = torch.bmm(obs_emb_t, obs_emb_t.transpose(1, 2)) / (norms * norms.transpose(1, 2) + 1e-8)
                true_coord = ((sim_matrix.sum(dim=(1, 2)) - obs_emb_t.size(1)) /
                              (obs_emb_t.size(1) * (obs_emb_t.size(1) - 1))).unsqueeze(-1)  # [batch, 1]
                coordination_loss = self.HFiN.get_coordination_loss(state_emb_t, true_coord)
                total_coordination_loss = total_coordination_loss + coordination_loss

            total_global_forward_loss += global_forward_loss
            total_global_inverse_loss += global_inverse_loss

        # 平均 & 总损失
        n_steps = max_episode_len
        avg_global_forward = total_global_forward_loss / n_steps
        avg_global_inverse = total_global_inverse_loss / n_steps
        avg_coordination = total_coordination_loss / n_steps

        aux_s_loss = (self.loss_weights['global_forward'] * avg_global_forward +
                    self.loss_weights['global_inverse'] * avg_global_inverse +
                    self.loss_weights['coordination'] * avg_coordination)

        # batch_state_emb = torch.stack(state_emb_list, dim=1)  # [batch, max_ep, emb_dim]
        return aux_s_loss, {
            'global_forward': avg_global_forward.item(),
            'global_inverse': avg_global_inverse.item(),
            'coordination': avg_coordination.item(),
            'aux_s_loss': aux_s_loss.item()
        }

    def pretrain_agent_o(self, replay_buffer, logger, step):
        batch, max_episode_len = replay_buffer.sample(self.batch_size)
        batch_a = batch['a_n'].to(self.device)
        batch_o = batch['obs_n'].to(self.device)
        batch_last_a = batch['last_onehot_a_n'].to(self.device)
        batch_s = batch['s'].to(self.device)
        # batch_active = batch['active'].to(self.device)
        batch_a_onehot = F.one_hot(batch_a.long(), num_classes=self.args.action_dim).float()
        self.HFiN.obs_encoder.rnn_hidden = None
        self.HFiN.state_encoder.rnn_hidden = None
        aux_o_loss, _, losses = self._update_emb(batch_o, batch_s, batch_a, batch_a_onehot, batch_last_a, max_episode_len)
        self.aux_o_optimizer.zero_grad()
        aux_o_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.HFiN.get_o_parameters(), 10)
        self.aux_o_optimizer.step()
        # logger.log_stat('pretrain/contrastive_loss', losses['contrastive_loss'], step)
        # logger.log_stat('pretrain/inverse_loss', losses['inverse_loss'], step)
        # logger.log_stat('pretrain/forward_loss', losses['forward_loss'], step)
        # logger.log_stat('pretrain/aux_o_loss', losses['aux_o_loss'], step)
        return aux_o_loss

    def pretrain_agent_s(self, replay_buffer, logger, step):
        batch, max_episode_len = replay_buffer.sample(self.batch_size)
        batch_a = batch['a_n'].to(self.device)
        batch_s = batch['s'].to(self.device)
        batch_a_onehot = F.one_hot(batch_a.long(), num_classes=self.args.action_dim).float()
        self.HFiN.obs_encoder.rnn_hidden = None
        self.HFiN.state_encoder.rnn_hidden = None
        aux_s_loss, losses = self._update_state_emb(batch_s, batch_a, batch_a_onehot, max_episode_len)
        self.aux_s_optimizer.zero_grad()
        aux_s_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.HFiN.get_s_parameters(), 10)
        self.aux_s_optimizer.step()
        # logger.log_stat('pretrain/global_forward', losses['global_forward'], step)
        # logger.log_stat('pretrain/global_inverse', losses['global_inverse'], step)
        # logger.log_stat('pretrain/aux_s_loss', losses['aux_s_loss'], step)
        return aux_s_loss

    def _aux_o_train_step(self, batch_o, batch_s, batch_a, batch_last_a, max_episode_len):
        self.HFiN.obs_encoder.rnn_hidden = None
        self.HFiN.state_encoder.rnn_hidden = None
        batch_a_onehot = F.one_hot(batch_a.long(), num_classes=self.args.action_dim).float()
        aux_loss, batch_obs_emb, _ = self._update_emb(batch_o, batch_s, batch_a, batch_a_onehot, batch_last_a, max_episode_len)
        # 更新辅助网络
        self.aux_o_optimizer.zero_grad()
        aux_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.HFiN.get_o_parameters(), 10)
        self.aux_o_optimizer.step()
        return aux_loss.item(), batch_obs_emb
    def _aux_s_train_step(self, batch_s, batch_a, max_episode_len, batch_obs_emb):
        self.HFiN.obs_encoder.rnn_hidden = None
        self.HFiN.state_encoder.rnn_hidden = None
        batch_a_onehot = F.one_hot(batch_a.long(), num_classes=self.args.action_dim).float()
        aux_s_loss, _ = self._update_state_emb(batch_s, batch_a, batch_a_onehot, max_episode_len, batch_obs_emb)
        # 更新辅助网络
        self.aux_s_optimizer.zero_grad()
        aux_s_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.HFiN.get_s_parameters(), 10)
        self.aux_s_optimizer.step()
        return aux_s_loss.item()

    def _update_he2r_net(self, batch_o, batch_last_a, batch_active, max_episode_len):
        self.HFiN.obs_encoder.rnn_hidden = None
        self.HFiN.state_encoder.rnn_hidden = None

        B = batch_o.shape[0]
        N = self.N
        role_dim = self.he2r_embedding_dim
        agent_dim = self.agent_embedding_dim

        # ==================== 分阶段调度 ====================
        progress = min(self.total_steps / self.args.max_train_steps, 1.0)
        cut = 0.5  # easy:0.5;hard:1.0

        if progress < cut:
            tau = 0.07 + (0.2 - 0.07) * (progress / cut)
            lambda_kl = 0.3 * (1 - 0.7 * (progress / cut))
            lambda_recon = 0.2 * (1 - 0.7 * (progress / cut))
            current_momentum = 0.99 - (0.99 - 0.95) * (progress / cut)
            hard_reinit_proto = False
        else:
            tau = 1.0
            lambda_kl = 0.0
            lambda_recon = 0.0
            current_momentum = 0.0
            hard_reinit_proto = (
                    (self.total_steps % 50000 < 10000) and  # 只在区间内执行，避免太频繁
                    (self.total_steps // 50000) > (self.total_steps - 50000 // 50000)  # 简单防抖
            )

        prev_momentum = getattr(self.HFiN, 'proto_momentum', 0.99)
        self.HFiN.proto_momentum = current_momentum
        # ====================================================

        labels_cache = torch.zeros((B, N), dtype=torch.long, device=self.device)
        loss_sum = None
        kl_loss_sum = torch.tensor(0.0, device=self.device)
        recon_loss_sum = torch.tensor(0.0, device=self.device)
        kmeans_emb_list = []

        for t in range(max_episode_len + 1):
            last_a_t = batch_last_a[:, t] if t < max_episode_len else batch_last_a[:, -1]

            with torch.no_grad():
                agent_embedding, _ = self.HFiN.new_agent_embedding_forward(
                    batch_o[:, t].reshape(-1, self.obs_dim),
                    last_a_t.reshape(-1, self.action_dim),
                    detach=True
                )

            # teacher_emb = self.HFiN.distill_head(agent_embedding)
            teacher_emb = agent_embedding

            role_embedding_query = self.he2r_embedding_forward(
                agent_embedding, detach=False, ema=False
            ).reshape(B, N, role_dim)
            kmeans_emb_list.append(role_embedding_query)

            if t >= max_episode_len:
                continue

            role_embedding_key = self.he2r_embedding_forward(
                agent_embedding.detach(), detach=True, ema=True
            ).reshape(B, N, role_dim)

            qW = torch.matmul(role_embedding_query, self.he2r_embedding_net.W)
            logits = torch.bmm(qW, role_embedding_key.transpose(1, 2))
            logits = logits / tau
            logits = logits - torch.max(logits, dim=-1, keepdim=True)[0]
            exp_logits = torch.exp(logits)

            active_mask = (batch_active[:, t, 0] > 0.5)
            if not active_mask.any():
                continue

            X = agent_embedding.view(B, N, -1)[active_mask]

            if t % self.multi_steps == 0:
                seed = int(self.total_steps * 1000003 + t * 9176) % (2 ** 31 - 1)  # 改用 total_steps 更稳定
                labels_new = self._batched_kmeans_gpu(
                    X, K=self.cluster_num, n_init=10, max_iter=300, tol=1e-4, seed=seed
                )

                if hard_reinit_proto and t == 0:
                    with torch.no_grad():
                        num_samples = X.size(0) * X.size(1)
                        X_flat = X.reshape(num_samples, agent_dim)
                        labels_flat = labels_new.reshape(num_samples)
                        new_centers = torch.zeros(self.cluster_num, agent_dim, device=X.device)
                        for k in range(self.cluster_num):
                            mask = (labels_flat == k)
                            if mask.any():
                                new_centers[k] = X_flat[mask].mean(dim=0)
                            else:
                                pass
                        self.HFiN.proto_centers.data = new_centers.data
                with torch.no_grad():
                    num_samples = X.size(0) * X.size(1)
                    X_flat = X.reshape(num_samples, agent_dim)
                    labels_flat = labels_new.reshape(num_samples)

                    current_centers = torch.zeros(self.cluster_num, agent_dim, device=X.device)
                    counts = torch.zeros(self.cluster_num, device=X.device)
                    for k in range(self.cluster_num):
                        mask = (labels_flat == k)
                        if mask.any():
                            current_centers[k] = X_flat[mask].mean(dim=0)
                            counts[k] = mask.sum().float()

                    update_mask = counts > 0
                    if update_mask.any():
                        self.HFiN.proto_centers[update_mask] = (
                                current_momentum * self.HFiN.proto_centers[update_mask] +
                                (1 - current_momentum) * current_centers[update_mask]
                        )

                labels_cache[active_mask] = labels_new

            labels_t = labels_cache[active_mask]
            pos_mask = (labels_t.unsqueeze(2) == labels_t.unsqueeze(1)).to(exp_logits.dtype)
            exp_sub = exp_logits[active_mask]
            num = (exp_sub * pos_mask).sum(dim=-1) + 1e-12
            den = exp_sub.sum(dim=-1) + 1e-12
            valid_anchor = (pos_mask.sum(dim=-1) >= 3)
            if valid_anchor.any():
                loss_vec = -torch.log(num[valid_anchor] / den[valid_anchor])
                loss_t = loss_vec.sum()
            else:
                loss_t = torch.tensor(0.0, device=self.device)

            loss_sum = loss_t if loss_sum is None else (loss_sum + loss_t)

            if lambda_kl > 0:
                with torch.no_grad():
                    teacher_logits = teacher_emb.view(B, N, -1)[active_mask].reshape(-1, agent_dim) / tau
                    soft_teacher = F.softmax(teacher_logits, dim=-1)
                student_logits = role_embedding_query[active_mask].reshape(-1, role_dim) / tau
                soft_student = F.log_softmax(student_logits, dim=-1)
                kl_loss = F.kl_div(soft_student, soft_teacher, reduction='batchmean')
                kl_loss_sum += kl_loss

            if lambda_recon > 0:
                recon_emb = self.HFiN.recon_proj(role_embedding_query[active_mask])
                target_emb = agent_embedding.view(B, N, -1)[active_mask].detach()
                recon_loss = F.mse_loss(recon_emb, target_emb)
                recon_loss_sum += recon_loss

        self.HFiN.proto_momentum = prev_momentum

        if loss_sum is None:
            loss_sum = torch.tensor(0.0, device=self.device)
        contrast_loss = loss_sum / (self.batch_size * max_episode_len * self.N)

        total_loss = contrast_loss + lambda_kl * kl_loss_sum / max_episode_len + lambda_recon * recon_loss_sum / max_episode_len

        batch_kmeans_emb = torch.stack(kmeans_emb_list, dim=1)
        return total_loss, batch_kmeans_emb


    def pretrain_he2r_net(self, replay_buffer, logger, step):
        batch, max_episode_len = replay_buffer.sample(self.batch_size)
        batch_o = batch['obs_n'].to(self.device)
        batch_last_a = batch['last_onehot_a_n'].to(self.device)
        batch_active = batch['active'].to(self.device)
        recl_loss, _ = self._update_he2r_net(batch_o, batch_last_a, batch_active, max_episode_len)
        if recl_loss > 0:
            self.he2r_optimizer.zero_grad()
            recl_loss.backward()
            self.he2r_optimizer.step()
            self.soft_update_params(self.he2r_embedding_net, self.he2r_embedding_target_net, self.hfi_tau)

        # logger.log_stat('pretrain/recl_loss', recl_loss.item(), step)
        return recl_loss

    def _he2r_train_step(self, batch_o, batch_last_a, batch_active, max_episode_len):
        recl_loss, _ = self._update_he2r_net(batch_o, batch_last_a, batch_active, max_episode_len)
        if recl_loss > 0:
            self.he2r_optimizer.zero_grad()
            recl_loss.backward()
            self.he2r_optimizer.step()
            self.soft_update_params(self.he2r_embedding_net, self.he2r_embedding_target_net, self.hfi_tau)
        return recl_loss


    def update_qmix(self, inputs, batch_o, batch_s, batch_r, batch_a, batch_last_a, batch_avail_a_n, batch_active, batch_dw, max_episode_len, train_onlyq=True):  # train_onlyq:update q/q+kmeans
        self.eval_Q_net.rnn_hidden = None
        self.target_Q_net.rnn_hidden = None
        kmeans_loss = torch.tensor(0.0, device=self.device, requires_grad=True)
        if train_onlyq:
            with torch.no_grad():
                _, role_embeddings = self.batch_he2r_embed_forward(batch_o, batch_last_a, max_episode_len,
                                                                   detach=True) # shape=(batch_size, (max_episode_len+1),N, role_embed_dim)
        else:
            kmeans_loss, role_embeddings = self._update_he2r_net(batch_o, batch_last_a, batch_active, max_episode_len)

        inputs = torch.cat([inputs, role_embeddings], dim=-1)
        q_evals, q_targets = [], []

        self.eval_mix_net.state_gru_hidden = None
        # self.target_mix_net.state_gru_hidden = None
        fc_batch_s = F.relu(self.eval_mix_net.state_fc(batch_s.reshape(-1, self.state_dim))).reshape(-1, max_episode_len+1, self.state_dim)    # shape(batch*max_len+1, state_dim)
        state_gru_outs = []
        for t in range(max_episode_len):  # t=0,1,2,...(episode_len-1)
            q_eval = self.eval_Q_net(inputs[:, t].reshape(-1, self.QMIX_input_dim))  # q_eval.shape=(batch_size*N,action_dim)
            q_target = self.target_Q_net(inputs[:, t + 1].reshape(-1, self.QMIX_input_dim))
            q_evals.append(q_eval.reshape(self.batch_size, self.N, -1))  # q_eval.shape=(batch_size,N,action_dim)
            q_targets.append(q_target.reshape(self.batch_size, self.N, -1))

            self.eval_mix_net.state_gru_hidden = self.eval_mix_net.state_gru(fc_batch_s[:, t].reshape(-1,self.state_dim), self.eval_mix_net.state_gru_hidden)   # shape=(batch, N*state_embed_dim)
            state_gru_outs.append(self.eval_mix_net.state_gru_hidden)

        self.eval_mix_net.state_gru_hidden = self.eval_mix_net.state_gru(fc_batch_s[:, max_episode_len].reshape(-1,self.state_dim), self.eval_mix_net.state_gru_hidden)
        state_gru_outs.append(self.eval_mix_net.state_gru_hidden)

        state_gru_outs = torch.stack(state_gru_outs, dim=1).reshape(-1, self.N, self.args.state_embed_dim) # shape=(batch*max_len+1, N,state_embed_dim)
        q_evals = torch.stack(q_evals, dim=1)  # q_evals.shape=(batch_size,max_episode_len,N,action_dim)
        q_targets = torch.stack(q_targets, dim=1)

        with torch.no_grad():
            q_eval_last = self.eval_Q_net(inputs[:, -1].reshape(-1, self.QMIX_input_dim)).reshape(self.batch_size, 1, self.N, -1)
            q_evals_next = torch.cat([q_evals[:, 1:], q_eval_last], dim=1) # q_evals_next.shape=(batch_size,max_episode_len,N,action_dim)
            q_evals_next[batch_avail_a_n[:, 1:] == 0] = -999999
            a_argmax = torch.argmax(q_evals_next, dim=-1, keepdim=True)  # a_max.shape=(batch_size,max_episode_len, N, 1)
            q_targets = torch.gather(q_targets, dim=-1, index=a_argmax).squeeze(-1)  # q_targets.shape=(batch_size, max_episode_len, N)
        q_evals = torch.gather(q_evals, dim=-1, index=batch_a.unsqueeze(-1)).squeeze(-1)  # q_evals.shape(batch_size, max_episode_len, N)
        
        role_embeddings = role_embeddings.reshape(-1, self.N, self.he2r_embedding_dim) # shape=((batch_size * max_episode_len+1), N, role_embed_dim)

        att_eval = self.eval_mix_net.attention_net(state_gru_outs, role_embeddings, role_embeddings).reshape(-1, max_episode_len+1, self.N*self.att_out_dim) # ((batch*max_episode_len+1), N, att_dim)->(batch, len, N*att_dim)
        with torch.no_grad():
            att_target = self.target_mix_net.attention_net(state_gru_outs, role_embeddings, role_embeddings).reshape(-1, max_episode_len+1, self.N*self.att_out_dim) # ((batch*max_episode_len+1), N, att_dim)->(batch, len, N*att_dim)

        q_total_eval = self.eval_mix_net(q_evals, fc_batch_s[:, :-1], att_eval[:, :-1])
        q_total_target = self.target_mix_net(q_targets, fc_batch_s[:, 1:], att_target[:, 1:])
        targets = batch_r + self.gamma * (1 - batch_dw) * q_total_target
        td_error = (q_total_eval - targets.detach())    # targets.detach() to cut the backward
        mask_td_error = td_error * batch_active
        if train_onlyq:
            loss = (mask_td_error ** 2).sum() / batch_active.sum()
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.eval_parameters, 10)
            self.optimizer.step()
            if self.use_lr_decay:
                self.qmix_lr_decay.step()
            # Softly update the target networks
            self.soft_update_params(self.eval_Q_net, self.target_Q_net, self.tau)
            self.soft_update_params(self.eval_mix_net, self.target_mix_net, self.tau)
        else:
            loss = (mask_td_error ** 2).sum() / batch_active.sum() + 0.1 * kmeans_loss
            self.optimizer.zero_grad()
            self.he2r_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.eval_parameters, 10)
            torch.nn.utils.clip_grad_norm_(self.he2r_net_parameters, 10)
            self.optimizer.step()
            self.he2r_optimizer.step()
            if self.use_lr_decay:
                self.qmix_lr_decay.step()
                self.he2r_lr_decay.step()
            # Softly update the target networks
            self.soft_update_params(self.eval_Q_net, self.target_Q_net, self.tau)
            self.soft_update_params(self.eval_mix_net, self.target_mix_net, self.tau)
            self.soft_update_params(self.he2r_embedding_net, self.he2r_embedding_target_net, self.tau)

    def soft_update_params(self, net, target_net, tau):
        for param, target_param in zip(net.parameters(), target_net.parameters()):
            target_param.data.copy_(tau * param.data + (1 - tau) * target_param.data)


    def _batched_kmeans_gpu(
            self,
            X: torch.Tensor,  # [B, N, D] on CUDA
            K: int,
            n_init: int = 10,
            max_iter: int = 300,
            tol: float = 1e-4,
            seed=None,
    ):
        assert X.dim() == 3, f"X must be [B,N,D], got {X.shape}"
        device = X.device
        dtype = X.dtype
        B, N, D = X.shape

        gen = torch.Generator(device=device)
        if seed is None:
            seed = torch.seed() % (2 ** 31 - 1)
        gen.manual_seed(int(seed))

        best_inertia = None  # [B]
        best_labels = None  # [B,N]

        tol2 = tol * tol

        arangeB = torch.arange(B, device=device)

        for _ in range(n_init):
            # ---- kmeans++ init (batched) ----
            # pick first center uniformly
            first_idx = torch.randint(0, N, (B,), generator=gen, device=device)
            centers = torch.empty((B, K, D), device=device, dtype=dtype)
            centers[:, 0, :] = X[arangeB, first_idx, :]

            # closest squared distance to chosen centers so far: [B,N]
            closest_dist2 = ((X - centers[:, 0:1, :]) ** 2).sum(dim=-1)

            for c in range(1, K):
                probs = closest_dist2 / (closest_dist2.sum(dim=-1, keepdim=True) + 1e-12)
                next_idx = torch.multinomial(probs, num_samples=1, generator=gen).squeeze(1)
                centers[:, c, :] = X[arangeB, next_idx, :]
                dist2_new = ((X - centers[:, c:c + 1, :]) ** 2).sum(dim=-1)
                closest_dist2 = torch.minimum(closest_dist2, dist2_new)

            # ---- Lloyd iterations ----
            prev_centers = None
            for _it in range(max_iter):
                # dist2: [B,N,K]
                dist2 = ((X.unsqueeze(2) - centers.unsqueeze(1)) ** 2).sum(dim=-1)
                labels = dist2.argmin(dim=-1)  # [B,N]

                # inertia per batch item: [B]
                inertia = dist2.gather(2, labels.unsqueeze(-1)).squeeze(-1).sum(dim=-1)

                # recompute centers
                oh = F.one_hot(labels, num_classes=K).to(dtype)  # [B,N,K]
                counts = oh.sum(dim=1)  # [B,K]
                sums = torch.einsum("bnk,bnd->bkd", oh, X)  # [B,K,D]
                new_centers = sums / counts.unsqueeze(-1).clamp_min(1.0)

                # handle empty clusters: re-sample a point
                empty = (counts == 0)
                if empty.any():
                    rand_idx = torch.randint(0, N, (B, K), generator=gen, device=device)
                    repl = X[arangeB.unsqueeze(1), rand_idx, :]  # [B,K,D]
                    new_centers = torch.where(empty.unsqueeze(-1), repl, new_centers)

                # convergence check (max squared shift per batch item)
                if prev_centers is not None:
                    shift2 = ((new_centers - centers) ** 2).sum(dim=-1).max(dim=-1).values  # [B]
                    if (shift2 <= tol2).all():
                        centers = new_centers
                        break

                prev_centers = centers
                centers = new_centers

            # keep best restart (min inertia) per batch item
            if best_inertia is None:
                best_inertia = inertia
                best_labels = labels
            else:
                better = inertia < best_inertia
                best_inertia = torch.where(better, inertia, best_inertia)
                best_labels = torch.where(better.unsqueeze(-1), labels, best_labels)

        return best_labels

