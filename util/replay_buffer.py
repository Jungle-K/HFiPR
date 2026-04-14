import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, args, buffer_size):
        self.N = args.N
        self.obs_dim = args.obs_dim
        self.state_dim = args.state_dim
        self.action_dim = args.action_dim
        self.episode_limit = args.episode_limit
        self.buffer_size = buffer_size
        self.episode_num = 0
        self.current_size = 0
        ################### 此处为提升训练效率而改 ###################
        # self.buffer = {'obs_n': np.zeros([self.buffer_size, self.episode_limit + 1, self.N, self.obs_dim]),  # observations for each agent
        #                's': np.zeros([self.buffer_size, self.episode_limit + 1, self.state_dim]),  # states for env
        #                'avail_a_n': np.ones([self.buffer_size, self.episode_limit + 1, self.N, self.action_dim]),  # available actions for agents
        #                'last_onehot_a_n': np.zeros([self.buffer_size, self.episode_limit + 1, self.N, self.action_dim]),  # last action for all agents with one-hot
        #                'a_n': np.zeros([self.buffer_size, self.episode_limit, self.N]),  # actions for every agents
        #                'r': np.zeros([self.buffer_size, self.episode_limit, 1]),  # rewards
        #                'dw': np.ones([self.buffer_size, self.episode_limit, 1]),  #
        #                'active': np.zeros([self.buffer_size, self.episode_limit, 1])  #
        #                }
        ################### 此处为提升训练效率而改 ###################
        self.buffer = {
            'obs_n': np.zeros([self.buffer_size, self.episode_limit + 1, self.N, self.obs_dim], dtype=np.float32),
            's': np.zeros([self.buffer_size, self.episode_limit + 1, self.state_dim], dtype=np.float32),
            'avail_a_n': np.ones([self.buffer_size, self.episode_limit + 1, self.N, self.action_dim], dtype=np.float32),
            'last_onehot_a_n': np.zeros([self.buffer_size, self.episode_limit + 1, self.N, self.action_dim],
                                        dtype=np.float32),
            'a_n': np.zeros([self.buffer_size, self.episode_limit, self.N], dtype=np.int64),
            'r': np.zeros([self.buffer_size, self.episode_limit, 1], dtype=np.float32),
            'dw': np.ones([self.buffer_size, self.episode_limit, 1], dtype=np.float32),
            'active': np.zeros([self.buffer_size, self.episode_limit, 1], dtype=np.float32),
        }
        ################### 此处为提升训练效率而改 ###################
        self.episode_len = np.zeros(self.buffer_size)

    def store_transition(self, episode_step, obs_n, s, avail_a_n, last_onehot_a_n, a_n, r, dw):
        self.buffer['obs_n'][self.episode_num][episode_step] = obs_n
        self.buffer['s'][self.episode_num][episode_step] = s
        self.buffer['avail_a_n'][self.episode_num][episode_step] = avail_a_n
        self.buffer['last_onehot_a_n'][self.episode_num][episode_step + 1] = last_onehot_a_n
        self.buffer['a_n'][self.episode_num][episode_step] = a_n
        self.buffer['r'][self.episode_num][episode_step] = r
        self.buffer['dw'][self.episode_num][episode_step] = dw
        self.buffer['active'][self.episode_num][episode_step] = 1.0

    def store_last_step(self, episode_step, obs_n, s, avail_a_n, last_onehot_a_n):
        self.buffer['obs_n'][self.episode_num][episode_step] = obs_n
        self.buffer['s'][self.episode_num][episode_step] = s
        self.buffer['avail_a_n'][self.episode_num][episode_step] = avail_a_n
        self.buffer['last_onehot_a_n'][self.episode_num][episode_step] = last_onehot_a_n
        self.buffer['active'][self.episode_num][episode_step:] = 0
        self.episode_len[self.episode_num] = episode_step  # Record the length of this episode
        self.episode_num = (self.episode_num + 1) % self.buffer_size
        self.current_size = min(self.current_size + 1, self.buffer_size)

    ################### 此处为提升训练效率而改 ###################
    # def sample(self, batch_size):
    #     # Randomly sampling
    #     index = np.random.choice(self.current_size, size=batch_size, replace=False)
    #     max_episode_len = int(np.max(self.episode_len[index]))
    #     batch = {}
    #     for key in self.buffer.keys():
    #         if key == 'obs_n' or key == 's' or key == 'avail_a_n' or key == 'last_onehot_a_n':
    #             batch[key] = torch.tensor(self.buffer[key][index, :max_episode_len + 1], dtype=torch.float32)
    #         elif key == 'a_n':
    #             batch[key] = torch.tensor(self.buffer[key][index, :max_episode_len], dtype=torch.long)
    #         else:
    #             batch[key] = torch.tensor(self.buffer[key][index, :max_episode_len], dtype=torch.float32)
    #
    #     return batch, max_episode_len
    ################### 此处为提升训练效率而改 ###################
    def sample(self, batch_size):
        index = np.random.choice(self.current_size, size=batch_size, replace=False)
        max_episode_len = int(np.max(self.episode_len[index]))
        batch = {}

        for key in self.buffer.keys():
            if key in ['obs_n', 's', 'avail_a_n', 'last_onehot_a_n']:
                arr = self.buffer[key][index, :max_episode_len + 1].copy()
                batch[key] = torch.from_numpy(arr)  # 已经是 float32
            elif key == 'a_n':
                arr = self.buffer[key][index, :max_episode_len].copy()
                batch[key] = torch.from_numpy(arr)  # 已经是 int64
            else:
                arr = self.buffer[key][index, :max_episode_len].copy()
                batch[key] = torch.from_numpy(arr)  # 已经是 float32

        return batch, max_episode_len
    ################### 此处为提升训练效率而改 ###################

