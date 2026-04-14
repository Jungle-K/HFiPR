import torch.nn as nn
import torch
import torch.nn.functional as F


class Q_network_RNN(nn.Module):
    def __init__(self, args, input_dim):
        super(Q_network_RNN, self).__init__()
        self.rnn_hidden = None

        self.fc1 = nn.Linear(input_dim, args.rnn_hidden_dim)
        self.rnn = nn.GRUCell(args.rnn_hidden_dim, args.rnn_hidden_dim)
        self.fc2 = nn.Linear(args.rnn_hidden_dim, args.action_dim)

    def forward(self, inputs):
        # When 'choose_action', inputs.shape(N,input_dim)
        # When 'train', inputs.shape(bach_size*N,input_dim)
        x = F.relu(self.fc1(inputs))
        self.rnn_hidden = self.rnn(x, self.rnn_hidden)
        Q = self.fc2(self.rnn_hidden)
        return Q


class Q_network_MLP(nn.Module):
    def __init__(self, args, input_dim):
        super(Q_network_MLP, self).__init__()
        self.rnn_hidden = None

        self.fc1 = nn.Linear(input_dim, args.mlp_hidden_dim)
        self.fc2 = nn.Linear(args.mlp_hidden_dim, args.mlp_hidden_dim)
        self.fc3 = nn.Linear(args.mlp_hidden_dim, args.action_dim)

    def forward(self, inputs):
        # When 'choose_action', inputs.shape(N,input_dim)
        # When 'train', inputs.shape(bach_size,max_episode_len,N,input_dim)
        x = F.relu(self.fc1(inputs))
        x = F.relu(self.fc2(x))
        Q = self.fc3(x)
        return Q


class Agent_Embedding(nn.Module):
    def __init__(self, args):
        super(Agent_Embedding, self).__init__()
        self.input_dim = args.obs_dim + args.action_dim
        self.agent_embedding_dim = args.agent_embedding_dim

        self.fc1 = nn.Linear(self.input_dim, self.agent_embedding_dim)
        self.rnn_hidden = None
        self.agent_embedding_fc = nn.GRUCell(self.agent_embedding_dim, self.agent_embedding_dim)
        self.fc2 = nn.Linear(self.agent_embedding_dim, self.agent_embedding_dim)

    def forward(self, obs, last_a, detach=False):
        inputs = torch.cat([obs, last_a], dim=-1)
        fc1_out = torch.relu(self.fc1(inputs))
        self.rnn_hidden = self.agent_embedding_fc(fc1_out, self.rnn_hidden)
        fc2_out = self.fc2(self.rnn_hidden)
        if detach:
            fc2_out = fc2_out.detach()
        return fc2_out


class Agent_Embedding_Decoder(nn.Module):
    def __init__(self, args):
        super(Agent_Embedding_Decoder, self).__init__()
        self.agent_embedding_dim = args.agent_embedding_dim
        self.decoder_out_dim = args.obs_dim + args.N  # out_put: o(t+1)+agent_idx

        self.fc1 = nn.Linear(self.agent_embedding_dim, self.agent_embedding_dim)
        self.fc2 = nn.Linear(self.agent_embedding_dim, self.decoder_out_dim)

    def forward(self, agent_embedding):
        fc1_out = torch.relu(self.fc1(agent_embedding))
        decoder_out = self.fc2(fc1_out)
        return decoder_out


class Agent_state_action_Emb(nn.Module):
    '''
    -------saction-------
    input: state
    train by: action
    '''
    def __init__(self, args):
        super(Agent_state_action_Emb, self).__init__()
        self.state_dim = args.state_dim
        self.agent_embedding_hidden_dim = args.agent_embedding_hidden_dim
        self.agent_embedding_dim = args.agent_embedding_dim
        self.agent_num = args.N
        self.rnn_hidden = None
        self.state_embed_net = nn.Sequential(nn.Linear(self.state_dim, self.agent_embedding_hidden_dim),
                                       nn.ReLU(),
                                       nn.Linear(self.agent_embedding_hidden_dim, self.agent_num * self.agent_embedding_dim))
    def forward(self, state, detach=False):
        embed = self.state_embed_net(state)
        embed = embed.reshape(-1, self.agent_embedding_dim)
        if detach:
            embed = embed.detach()
        return embed
class Agent_state_action_Emb_Dncoder(nn.Module):
    def __init__(self, args):
        super(Agent_state_action_Emb_Dncoder, self).__init__()
        self.agent_embedding_dim = args.agent_embedding_dim
        self.agent_embedding_hidden_dim = args.agent_embedding_hidden_dim
        self.action_decoder_net = nn.Sequential(nn.Linear(self.agent_embedding_dim * 2, self.agent_embedding_hidden_dim),
                                                nn.ReLU(),
                                                nn.Linear(self.agent_embedding_hidden_dim, 1))
    def forward(self, agent_emb_old, agent_emb_new):
        emb_cat = torch.cat((agent_emb_old, agent_emb_new), dim=-1)
        action_decode = self.action_decoder_net(emb_cat)
        return action_decode


class Agent_obs_action_Emb(nn.Module):
    '''
    -------soaction-------
    input:
    train by: action
    '''
    def __init__(self, args):
        super(Agent_obs_action_Emb, self).__init__()
        self.state_dim = args.state_dim
        self.agent_num = args.N
        self.agent_embedding_hidden_dim = args.agent_embedding_hidden_dim
        self.agent_embedding_dim = args.agent_embedding_dim
        self.obs_emb_dim = args.obs_dim + self.agent_embedding_dim
        self.rnn_hidden = None
        self.state_embed_net = nn.Sequential(nn.Linear(self.state_dim, self.agent_embedding_hidden_dim),
                                             nn.ReLU(),
                                             nn.Linear(self.agent_embedding_hidden_dim,
                                                       self.agent_num * self.agent_embedding_dim))

        # self.obs_embed_net = nn.Sequential(nn.Linear(self.obs_emb_dim, self.agent_embedding_hidden_dim),
        #                                    nn.ReLU(),
        #                                    nn.Linear(self.agent_embedding_hidden_dim, self.agent_embedding_dim))

        self.fc1 = nn.Linear(self.obs_emb_dim, self.agent_embedding_hidden_dim)
        self.gru = nn.GRUCell(self.agent_embedding_hidden_dim, self.agent_embedding_hidden_dim)
        self.fc2 = nn.Linear(self.agent_embedding_hidden_dim, self.agent_embedding_dim)
    def state_forward(self, state, detach=False):
        embed = self.state_embed_net(state)
        if detach:
            embed = embed.detach()
        return embed
    def obs_forward(self, obs, state_emb, detach=False):  # 可能需要gru
        emb_cat = torch.cat((obs, state_emb), dim=-1)

        # agent_embed = self.obs_embed_net(emb_cat)

        # gru
        fc1_out = torch.relu(self.fc1(emb_cat))
        self.rnn_hidden = self.gru(fc1_out, self.rnn_hidden)
        agent_embed = self.fc2(self.rnn_hidden)

        if detach:
            agent_embed = agent_embed.detach()
        return agent_embed
    def forward(self, obs, state, detach=False):
        state_embed = self.state_embed_net(state).reshape(-1, self.agent_embedding_dim)
        emb_cat = torch.cat((obs, state_embed), dim=-1)

        # agent_embed = self.obs_embed_net(emb_cat)

        # gru
        fc1_out = torch.relu(self.fc1(emb_cat))
        self.rnn_hidden = self.gru(fc1_out, self.rnn_hidden)
        agent_embed = self.fc2(self.rnn_hidden)

        if detach:
            agent_embed = agent_embed.detach()
        return agent_embed
class Agent_obs_action_Emb_Dncoder(nn.Module):
    def __init__(self, args):
        super(Agent_obs_action_Emb_Dncoder, self).__init__()
        self.obs_dim = args.obs_dim
        self.agent_embedding_dim = args.agent_embedding_dim
        self.agent_embedding_hidden_dim = args.agent_embedding_hidden_dim
        self.state_action_decoder_net = nn.Sequential(nn.Linear(self.agent_embedding_dim * 2, self.agent_embedding_hidden_dim),
                                                nn.ReLU(),
                                                nn.Linear(self.agent_embedding_hidden_dim, 1))
        self.obs_action_decoder_net = nn.Sequential(nn.Linear(self.agent_embedding_dim, self.agent_embedding_hidden_dim),
                                                    nn.ReLU(),
                                                    nn.Linear(self.agent_embedding_hidden_dim, self.obs_dim))  # action:1

    def state_forward(self, agent_emb_old, agent_emb_new):
        emb_cat = torch.cat((agent_emb_old, agent_emb_new), dim=-1)
        action_decode = self.state_action_decoder_net(emb_cat)
        return action_decode
    def obs_forward(self, obs_embed):
        action_decode = self.obs_action_decoder_net(obs_embed)
        return action_decode


class HE2R_Embedding(nn.Module):
    def __init__(self, args):
        super(HE2R_Embedding, self).__init__()
        self.agent_embedding_dim = args.agent_embedding_dim
        self.role_embedding_dim = args.he2r_embedding_dim
        self.use_ln = args.use_ln

        self.W = nn.Parameter(torch.rand(self.role_embedding_dim, self.role_embedding_dim))

        if self.use_ln:  # 使用layer_norm False
            self.role_embeding = nn.ModuleList([nn.Linear(self.agent_embedding_dim, self.role_embedding_dim),
                                                nn.LayerNorm(self.role_embedding_dim)])
        else:
            self.role_embeding = nn.Linear(self.agent_embedding_dim, self.role_embedding_dim)

    def forward(self, agent_embedding, detach=False):
        if self.use_ln:
            output = self.role_embeding[1](self.role_embeding[0](agent_embedding))
        else:
            output = self.role_embeding(agent_embedding)

        if detach:
            output = output.detach()
        output = torch.sigmoid(output)
        return output


class DeepClusterModel(nn.Module):
    def __init__(self, args):
        super(DeepClusterModel, self).__init__()
        self.agent_embedding_dim = args.agent_embedding_dim
        self.fc1 = nn.Linear(self.agent_embedding_dim, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, self.agent_embedding_dim)
    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


# ============================================================================
#                           Code : Embedding Networks
# ============================================================================
class ObsEncoder(nn.Module):
    '''
    input  : obs, last_a
    output : embedding
    '''
    def __init__(self, args):
        super(ObsEncoder, self).__init__()
        self.args = args
        input_dim = self.args.obs_dim + self.args.action_dim
        self.fc1 = nn.Linear(input_dim, self.args.emb_hidden_dim)
        self.rnn_hidden = None
        self.gru = nn.GRUCell(self.args.emb_hidden_dim, self.args.emb_hidden_dim)
        self.fc2 = nn.Linear(self.args.emb_hidden_dim, self.args.emb_dim)

    def forward(self, obs, last_a, detach=False):
        inputs = torch.cat([obs, last_a], dim=-1)
        fc1_out = torch.relu(self.fc1(inputs))
        self.rnn_hidden = self.gru(fc1_out, self.rnn_hidden)
        fc2_out = self.fc2(self.rnn_hidden)
        if detach:
            fc2_out = fc2_out.detach()
        return fc2_out

class StateEncoder(nn.Module):
    '''
    input  : state
    output : state_embedding
    '''
    def __init__(self, args):
        super(StateEncoder, self).__init__()
        self.args = args
        input_dim = self.args.state_dim
        self.fc1 = nn.Linear(input_dim, self.args.emb_hidden_dim)
        self.rnn_hidden = None
        self.gru = nn.GRUCell(self.args.emb_hidden_dim, self.args.emb_hidden_dim)
        self.fc2 = nn.Linear(self.args.emb_hidden_dim, self.args.emb_dim)

    def forward(self, state, detach=False):
        fc1_out = torch.relu(self.fc1(state))
        self.rnn_hidden = self.gru(fc1_out, self.rnn_hidden)
        fc2_out = self.fc2(self.rnn_hidden)
        if detach:
            fc2_out = fc2_out.detach()
        return fc2_out

class Projector(nn.Module):
    def __init__(self, args):
        super(Projector, self).__init__()
        self.args = args
        self.fc1 = nn.Linear(self.args.emb_dim, self.args.emb_hidden_dim)
        self.fc2 = nn.Linear(self.args.emb_hidden_dim, self.args.proj_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        x = F.normalize(x, dim=-1)
        return x

class InverseDynamicsNet(nn.Module):
    '''
    input  : z_t, z_{t+1}
    output : a_t
    '''
    def __init__(self, args):
        super(InverseDynamicsNet, self).__init__()
        self.args = args
        input_dim = self.args.emb_dim * 2

        self.fc1 = nn.Linear(input_dim, self.args.emb_hidden_dim)
        self.fc2 = nn.Linear(self.args.emb_hidden_dim, self.args.emb_hidden_dim)
        self.fc3 = nn.Linear(self.args.emb_hidden_dim, self.args.action_dim)

    def forward(self, z_t, z_t1):
        x = torch.cat([z_t, z_t1], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        action_logits = self.fc3(x)
        return action_logits

class ForwardDynamicsNet(nn.Module):
    '''
    input  : z_t, a_t
    output : z_{t+1}
    '''
    def __init__(self, args):
        super(ForwardDynamicsNet, self).__init__()
        self.args = args
        input_dim = self.args.emb_dim + self.args.action_dim

        self.fc1 = nn.Linear(input_dim, self.args.emb_hidden_dim)
        self.fc2 = nn.Linear(self.args.emb_hidden_dim, self.args.emb_hidden_dim)
        self.fc3 = nn.Linear(self.args.emb_hidden_dim, self.args.emb_dim)

    def forward(self, z_t, action_onehot):
        x = torch.cat([z_t, action_onehot], dim=-1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        z_t1_pred = self.fc3(x)
        return z_t1_pred


class GlobalForwardDynamicsNet(nn.Module):
    '''
    全局正动力学: emb_s_t + a_agg_onehot_flat -> emb_s_{t+1}
    input  : emb_s_t [batch, emb_dim], a_agg_onehot_flat [batch, n_agents * action_dim]
    output : emb_s_{t+1}_pred [batch, emb_dim]
    '''

    def __init__(self, args):
        super(GlobalForwardDynamicsNet, self).__init__()
        self.args = args
        input_dim = self.args.emb_dim + (self.args.action_dim * self.args.N)
        self.fc1 = nn.Linear(input_dim, self.args.emb_hidden_dim)
        self.fc2 = nn.Linear(self.args.emb_hidden_dim, self.args.emb_hidden_dim)
        self.fc3 = nn.Linear(self.args.emb_hidden_dim, self.args.emb_dim)

        self.ln1 = nn.LayerNorm(self.args.emb_hidden_dim)
        self.ln2 = nn.LayerNorm(self.args.emb_hidden_dim)

    def forward(self, state_emb_t, action_agg_onehot_flat):
        x = torch.cat([state_emb_t, action_agg_onehot_flat], dim=-1)
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        pred_emb = self.fc3(x)
        return pred_emb


class GlobalInverseDynamicsNet(nn.Module):
    '''
    全局逆动力学: emb_s_t + emb_s_{t+1} -> a_agg_logits [batch, n_agents * action_dim]
    input  : emb_s_t [batch, emb_dim], emb_s_{t+1} [batch, emb_dim]
    output : a_agg_logits [batch, n_agents * action_dim]
    '''

    def __init__(self, args):
        super(GlobalInverseDynamicsNet, self).__init__()
        self.args = args
        input_dim = 2 * self.args.emb_dim
        self.fc1 = nn.Linear(input_dim, self.args.emb_hidden_dim)
        self.fc2 = nn.Linear(self.args.emb_hidden_dim, self.args.emb_hidden_dim)
        self.fc3 = nn.Linear(self.args.emb_hidden_dim, self.args.action_dim * self.args.N)

        self.ln1 = nn.LayerNorm(self.args.emb_hidden_dim)
        self.ln2 = nn.LayerNorm(self.args.emb_hidden_dim)

    def forward(self, state_emb_t, state_emb_t1):
        x = torch.cat([state_emb_t, state_emb_t1], dim=-1)
        x = F.relu(self.ln1(self.fc1(x)))
        x = F.relu(self.ln2(self.fc2(x)))
        logits = self.fc3(x)
        return logits


class CoordinationHeadNet(nn.Module):
    '''
    协作预测头: emb_s -> 协作分数 (scalar, 代理间相似度均值)
    input  : emb_s [batch, emb_dim]
    output : pred_coord [batch, 1]
    '''

    def __init__(self, args):
        super(CoordinationHeadNet, self).__init__()
        self.args = args
        self.fc1 = nn.Linear(self.args.emb_dim, self.args.emb_hidden_dim)
        self.fc2 = nn.Linear(self.args.emb_hidden_dim, self.args.emb_hidden_dim)
        self.fc3 = nn.Linear(self.args.emb_hidden_dim, 1)

        self.ln1 = nn.LayerNorm(self.args.emb_hidden_dim)
        self.ln2 = nn.LayerNorm(self.args.emb_hidden_dim)

    def forward(self, state_emb):
        x = F.relu(self.ln1(self.fc1(state_emb)))
        x = F.relu(self.ln2(self.fc2(x)))
        pred_coord = self.fc3(x)
        return pred_coord