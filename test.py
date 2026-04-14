import os
import argparse
import torch
import numpy as np
from algorithm import REGISTRY
from smac.env import StarCraft2Env
import datetime


class DefaultArgs:
    def __init__(self):
        self.fea_type = 'soaction'
        self.role_embedding_dim = 64
        self.agent_embedding_dim = 128
        self.att_out_dim = 64
        self.cluster_num = 3
        self.add_last_action = True
        self.max_train_steps = 3000000
        self.lr = 6e-4
        self.recl_lr = 8e-4
        self.agent_embedding_lr = 1e-3
        self.gamma = 0.99

        self.batch_size = 32
        self.multi_steps = 1
        self.target_update_freq = 100
        self.train_recl_freq = 100

        self.train_qkmeans_freq = 101
        self.train_aux_qkmeans_freq = 200

        self.att_fig_freq = 10000
        self.save_att_fig = False
        self.tau = 0.005
        self.role_tau = 0.005
        self.use_hard_update = False
        self.use_lr_decay = True
        self.lr_decay_steps = 500
        self.lr_decay_rate = 0.98
        self.use_ln = False
        self.device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        self.emb_hidden_dim=128
        self.emb_dim=128
        self.proj_dim=128
        self.rnn_hidden_dim = 64
        self.qmix_hidden_dim = 32
        self.hyper_hidden_dim = 64
        self.hyper_layers_num = 2
        self.state_embed_dim = 64
        self.dim_q = 64
        self.att_type = 'all'
        self.n_heads = 4
        self.att_dim = 128
        self.att_out_dim = 64
        self.soft_temperature = 1.0
        self.save_att_fig = False

        self.w_contrastive=0.5
        self.w_inverse=0.3
        self.w_forward=0.2
        self.w_key_state=0.5



class Tester:
    def __init__(self, args):
        self.args = args
        self.env_name = self.args.env_name
        self.seed = self.args.seed

        # Set random seed
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        # Create output directory for test results
        output = self.args.model_path.split('result/')[1]
        self.test_output_path = os.path.abspath(f'{self.args.test_output_path}/{output}/')
        self.replay_path = os.path.join(self.test_output_path, 'replays') if self.args.save_replay else None

        if self.args.save_replay:
            os.makedirs(self.replay_path, exist_ok=True)

        # Create environment
        self.env = StarCraft2Env(
            map_name=self.env_name,
            seed=self.seed,
            replay_dir=self.replay_path if self.args.save_replay else None
        )

        self.env_info = self.env.get_env_info()
        self.args.N = self.env_info["n_agents"]
        self.args.obs_dim = self.env_info["obs_shape"]
        self.args.state_dim = self.env_info["state_shape"]
        self.args.action_dim = self.env_info["n_actions"]
        self.args.episode_limit = self.env_info["episode_limit"]

        print("=" * 50)
        print("Environment Information:")
        print(f"Map: {self.env_name}")
        print(f"Number of agents: {self.args.N}")
        print(f"Observation dimension: {self.args.obs_dim}")
        print(f"State dimension: {self.args.state_dim}")
        print(f"Action dimension: {self.args.action_dim}")
        print(f"Episode limit: {self.args.episode_limit}")
        print("=" * 50)

        # Initialize agent
        self.agent_n = REGISTRY[args.algorithm](args)

        # Load trained models
        self.load_models()

    def load_models(self):

        model_path = self.args.model_path
        device = self.args.device
        print(f"\n正在加载模型: {self.args.algorithm} | {model_path}")
        pthname = 'models/' + self.args.env_name + '_seed' + model_path.split('seed')[1].split('_')[0]
        if self.args.algorithm in ('NasT', 'NasTold'):
            self.agent_n.eval_Q_net = torch.load(model_path + pthname + '_q_net.pth', map_location=device)
            self.agent_n.eval_Q_net.to(device)
            self.agent_n.eval_Q_net.eval()

            self.agent_n.he2r_embedding_net = torch.load(model_path + pthname + '_HE2R_net.pth', map_location=device)
            self.agent_n.he2r_embedding_net.to(device)
            self.agent_n.he2r_embedding_net.eval()

            self.agent_n.HFiN = torch.load(model_path + pthname + '_FiR.pth', map_location=device)
            self.agent_n.HFiN.to(device)
            if hasattr(self.agent_n.HFiN, 'obs_encoder'):
                self.agent_n.HFiN.obs_encoder.to(device)
            if hasattr(self.agent_n.HFiN, 'state_encoder'):
                self.agent_n.HFiN.state_encoder.to(device)
            if hasattr(self.agent_n.HFiN, 'agent_embedding_net'):
                self.agent_n.HFiN.agent_embedding_net.to(device)
            self.agent_n.HFiN.eval()

            self.agent_n.eval_mix_net.attention_net = torch.load(model_path + pthname + '_attention_net.pth',
                                                                 map_location=device)
            self.agent_n.eval_mix_net.attention_net.to(device)
            self.agent_n.eval_mix_net = torch.load(model_path + pthname + '_mix_net.pth', map_location=device)
            self.agent_n.eval_mix_net.to(device)
            self.agent_n.eval_mix_net.eval()
        else:
            self.agent_n.eval_Q_net = torch.load(model_path + pthname + '_q_net.pth', map_location=device)
            self.agent_n.eval_Q_net.to(device)
            self.agent_n.eval_Q_net.eval()

            self.agent_n.HFiN.role_embedding_net = torch.load(model_path + pthname + '_role_net.pth',
                                                              map_location=device)
            self.agent_n.HFiN.role_embedding_net.to(device)
            self.agent_n.HFiN.role_embedding_net.eval()

            self.agent_n.HFiN.agent_embedding_net = torch.load(model_path + pthname + '_agent_embed_net.pth',
                                                               map_location=device)
            self.agent_n.HFiN.agent_embedding_net.to(device)
            self.agent_n.HFiN.agent_embedding_net.eval()

            self.agent_n.eval_mix_net.attention_net = torch.load(model_path + pthname + '_attention_net.pth',
                                                                 map_location=device)
            self.agent_n.eval_mix_net.attention_net.to(device)
            self.agent_n.eval_mix_net = torch.load(model_path + pthname + '_mix_net.pth', map_location=device)
            self.agent_n.eval_mix_net.to(device)
            self.agent_n.eval_mix_net.eval()

        print("✅ 模型加载完成\n")

    def run_episode(self, evaluate = True):
        """Run a single test episode"""
        win_tag = False
        episode_reward = 0
        self.env.reset()

        self.agent_n.eval_Q_net.rnn_hidden = None
        if self.args.algorithm not in ('QMIX', 'VDN'):
            if self.args.algorithm == 'NasT':
                self.agent_n.HFiN.obs_encoder.rnn_hidden = None
                self.agent_n.HFiN.state_encoder.rnn_hidden = None
            elif self.args.algorithm == 'NasTold':
                self.agent_n.HFiN.obs_encoder.rnn_hidden = None
                self.agent_n.HFiN.state_encoder.rnn_hidden = None
            else:
                self.agent_n.HFiN.agent_embedding_net.rnn_hidden = None

        last_onehot_a_n = np.zeros((self.args.N, self.args.action_dim))  # Last actions of N agents(one-hot)
        for episode_step in range(self.args.episode_limit):
            obs_n = self.env.get_obs()  # obs_n.shape=(N,obs_dim)
            s = self.env.get_state()  # s.shape=(state_dim,)
            avail_a_n = self.env.get_avail_actions()  # Get available actions of N agents, avail_a_n.shape=(N,action_dim)
            epsilon = 0 if evaluate else self.epsilon

            if self.args.algorithm in ('QMIX', 'VDN'):
                a_n = self.agent_n.choose_action(obs_n, last_onehot_a_n, avail_a_n, epsilon)
            # elif self.args.algorithm == 'ACORM':
            #     role_embedding = self.agent_n.get_role_embedding(obs_n, last_onehot_a_n)
            #     a_n = self.agent_n.choose_action(obs_n, last_onehot_a_n, role_embedding, avail_a_n, epsilon)
            elif self.args.algorithm == 'NasT':
                role_embedding = self.agent_n.get_he2r_embedding(obs_n, last_onehot_a_n)
                a_n = self.agent_n.choose_action(obs_n, last_onehot_a_n, role_embedding, avail_a_n, epsilon)
            elif self.args.algorithm == 'NasTold':
                role_embedding = self.agent_n.get_he2r_embedding(obs_n, last_onehot_a_n)
                a_n = self.agent_n.choose_action(obs_n, last_onehot_a_n, role_embedding, avail_a_n, epsilon)
            else:
                role_embedding = self.agent_n.get_role_embedding(obs_n, last_onehot_a_n)
                a_n = self.agent_n.choose_action(obs_n, last_onehot_a_n, role_embedding, avail_a_n, epsilon)

            r, done, info = self.env.step(a_n)  # Take a step
            win_tag = True if done and 'battle_won' in info and info['battle_won'] else False
            episode_reward += r

            if not evaluate:
                """"
                    When dead or win or reaching the episode_limit, done will be Ture, we need to distinguish them;
                    dw means dead or win,there is no next state s';
                    but when reaching the max_episode_steps,there is a next state s' actually.
                """
                if done and episode_step + 1 != self.args.episode_limit:
                    dw = True
                else:
                    dw = False

                # Store the transition
                self.replay_buffer.store_transition(episode_step, obs_n, s, avail_a_n, last_onehot_a_n, a_n, r, dw)
                last_onehot_a_n = np.eye(self.args.action_dim)[a_n]  # Convert actions to one-hot vectors
                # obs_a_n_buffer[episode_step] = obs_n
                # Decay the epsilon
                self.epsilon = self.epsilon - self.args.epsilon_decay if self.epsilon - self.args.epsilon_decay > self.args.epsilon_min else self.args.epsilon_min

            if done:
                break

        if not evaluate:
            # An episode is over, store obs_n, s and avail_a_n in the last step
            obs_n = self.env.get_obs()
            s = self.env.get_state()
            avail_a_n = self.env.get_avail_actions()
            self.replay_buffer.store_last_step(episode_step + 1, obs_n, s, avail_a_n, last_onehot_a_n)
        return win_tag, episode_reward, episode_step + 1

    def test(self):
        """Run multiple test episodes"""
        print(f"Starting test for {self.args.test_episodes} episodes...")
        print(f"Save replay: {self.args.save_replay}")
        if self.args.save_replay:
            print(f"Replay directory: {self.replay_path}")
        print("=" * 50)

        win_times = 0
        total_reward = 0
        total_steps = 0
        episode_rewards = []
        episode_steps_list = []

        for episode in range(self.args.test_episodes):
            win_tag, episode_reward, episode_steps = self.run_episode()

            if win_tag:
                win_times += 1

            total_reward += episode_reward
            total_steps += episode_steps
            episode_rewards.append(episode_reward)
            episode_steps_list.append(episode_steps)

            status = "WIN" if win_tag else "LOSS"
            print(f"Episode {episode + 1:3d}/{self.args.test_episodes}: {status:4s} | "
                  f"Reward: {episode_reward:7.2f} | Steps: {episode_steps:3d}")

        # Calculate statistics
        win_rate = win_times / self.args.test_episodes
        avg_reward = total_reward / self.args.test_episodes
        avg_steps = total_steps / self.args.test_episodes
        std_reward = np.std(episode_rewards)

        print("=" * 50)
        print("Test Results Summary:")
        print(f"Total episodes: {self.args.test_episodes}")
        print(f"Wins: {win_times}")
        print(f"Win rate: {win_rate:.2%}")
        print(f"Average reward: {avg_reward:.2f} ± {std_reward:.2f}")
        print(f"Average steps: {avg_steps:.2f}")
        print(f"Max reward: {max(episode_rewards):.2f}")
        print(f"Min reward: {min(episode_rewards):.2f}")
        print("=" * 50)

        # Save replay if enabled
        if self.args.save_replay:
            self.env.save_replay()
            print(f"\nReplays saved to: {self.replay_path}")

        self.env.close()

        return {
            'win_rate': win_rate,
            'avg_reward': avg_reward,
            'std_reward': std_reward,
            'avg_steps': avg_steps,
            'episode_rewards': episode_rewards,
            'episode_steps': episode_steps_list
        }


def get_args():
    parser = argparse.ArgumentParser()

    # Environment settings
    parser.add_argument('--env_name', type=str, default='3s5z',
                        help='SMAC map name')
    parser.add_argument('--algorithm', type=str, default='NasT',
                        help='Algorithm name (NasT, NasTold, QMIX, VDN, etc.)')
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed')

    # Model settings
    parser.add_argument('--model_path', type=str, default='./result/3s5z_NasT_v4/seed3_2025-12-23_10-31-42/',
                        help='Path to trained model files (should end with /)')

    # Test settings
    parser.add_argument('--test_episodes', type=int, default=32,
                        help='Number of test episodes')
    parser.add_argument('--save_replay', default=True, action='store_true',
                        help='Whether to save replay files')
    parser.add_argument('--test_output_path', type=str, default='./test_result',
                        help='Output path for test results')

    args = parser.parse_args()
    default_args = DefaultArgs()
    for key, value in vars(default_args).items():
        if not hasattr(args, key):
            setattr(args, key, value)

    return args


if __name__ == '__main__':
    args = get_args()

    # Validate model path
    if not os.path.exists(args.model_path):
        print(f"Error: Model path {args.model_path} does not exist!")
        exit(1)

    if not args.model_path.endswith('/'):
        args.model_path += '/'

    # Run test
    tester = Tester(args)
    results = tester.test()