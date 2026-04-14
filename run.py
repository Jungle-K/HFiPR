import os
import time
import torch
import numpy as np
from algorithm import REGISTRY
from util.replay_buffer import ReplayBuffer
from util.logging import Logger
from util.timehelper import time_str, time_left
from smac.env import StarCraft2Env
import seaborn as sns
import matplotlib.pyplot as plt
import datetime


class Runner:
    def __init__(self, args, logger):
        self.args = args
        self.env_name = self.args.env_name
        self.seed = self.args.seed
        # Set random seed
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)

        time_path = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.args.output_path = f'{self.args.output_path}/{self.args.info}/seed{self.seed}_{time_path}/'
        self.save_path = self.args.output_path + 'save/'
        self.model_path = self.args.output_path + 'models/'
        self.replay_path = self.args.output_path + 'replays/'
        for path in [self.args.output_path, self.save_path, self.model_path, self.replay_path]:
            os.makedirs(path, exist_ok=True)

        # Create env
        self.env = StarCraft2Env(map_name=self.env_name, seed=self.seed)
        self.env_info = self.env.get_env_info()
        self.args.N = self.env_info["n_agents"]  # The number of agents
        self.args.obs_dim = self.env_info["obs_shape"]  # The dimensions of an agent's observation space
        self.args.state_dim = self.env_info["state_shape"]  # The dimensions of global state space
        self.args.action_dim = self.env_info["n_actions"]  # The dimensions of an agent's action space
        self.args.episode_limit = self.env_info["episode_limit"]  # Maximum number of steps per episode
        print("number of agents={}".format(self.args.N))
        print("obs_dim={}".format(self.args.obs_dim))
        print("state_dim={}".format(self.args.state_dim))
        print("action_dim={}".format(self.args.action_dim))
        print("episode_limit={}".format(self.args.episode_limit))

        self.logger = Logger(logger)

        if self.args.use_wandb:
            os.environ["WANDB_MODE"] = "offline"
            # os.environ["WANDB_DISABLE_SERVICE"] = "true"
            os.environ["WANDB_DIR"] = self.args.output_path
            name = self.args.info + '_' + time_path
            self.logger.setup_wandb(config=self.args, name=name, group=self.env_name, project_name='NasT')
        # from tensorboardX import SummaryWriter
        # self.writer = SummaryWriter(log_dir='./result/tb_logs/{}/{}/{}_seed_{}_{}'.format(self.args.algorithm, self.env_name, self.env_name, self.seed,time_path))

        # Create N agents
        self.agent_n = REGISTRY[args.algorithm](self.args)
        self.replay_buffer = ReplayBuffer(self.args, self.args.buffer_size)

        self.epsilon = self.args.epsilon  # Initialize the epsilon
        self.win_rates = []  # Record the win rates
        self.evaluate_reward = []
        self.total_steps = 0
        self.agent_embed_pretrain_epoch, self.he2r_pretrain_epoch = 0, 0
        self.agent_embed_s_pretrain_epoch = 0
        self.pretrain_agent_embed_loss, self.pretrain_recl_loss = [], []
        if "HFiPR" in self.args.algorithm:
            self.args.agent_embed_s_pretrain_epochs = 120
            self.args.agent_embed_o_pretrain_epochs = 120 # 220
            self.args.he2r_pretrain_epochs = 100 #100
        else:
            self.args.agent_embed_pretrain_epochs = -1 # 220
            self.args.he2r_pretrain_epochs = -1  # 100

    def run(self, ):
        evaluate_num = log_print_num = save_model_num = -1  # Record the number of evaluations
        start_time = time.time()
        last_time = start_time
        last_test_T = -self.args.evaluate_freq - 1

        self.logger.console_logger.info("Beginning training for {} timesteps".format(self.args.max_train_steps))
        while self.total_steps < self.args.max_train_steps:  # steps
            # print log every 'log_print_freq' steps
            if self.total_steps // self.args.log_print_freq > log_print_num:  # 2000
                self.logger.console_logger.info(
                    "total_steps: {} / {}".format(self.total_steps, self.args.max_train_steps))
                self.logger.console_logger.info("Estimated time left: {}. Time passed: {}".format(
                    time_left(last_time, last_test_T, self.total_steps, self.args.max_train_steps),
                    time_str(time.time() - start_time)))
                last_time = time.time()
                last_test_T = self.total_steps
                log_print_num += 1

            if self.total_steps // self.args.evaluate_freq > evaluate_num:  # 10000
                self.evaluate_policy()  # Evaluate the policy every 'evaluate_freq' steps
                evaluate_num += 1

            if self.total_steps // 500000 > save_model_num:
                self.save_model(save_step=True)
                save_model_num += 1

            _, _, episode_steps = self.run_episode_smac(evaluate=False)  # Run an episode

            if self.args.algorithm == 'HFiPR':
                if self.agent_embed_pretrain_epoch < self.args.agent_embed_o_pretrain_epochs:
                    if self.agent_embed_s_pretrain_epoch < self.args.agent_embed_s_pretrain_epochs:
                        if self.replay_buffer.current_size >= self.args.batch_size:
                            self.agent_embed_s_pretrain_epoch += 1
                            # t1 = time.time()
                            agent_s_embedding_loss = self.agent_n.pretrain_agent_s(self.replay_buffer, self.logger, self.agent_embed_s_pretrain_epoch)
                            # t2 = time.time()
                            self.logger.console_logger.info(
                                f"aux s embedding loss {self.agent_embed_s_pretrain_epoch:>3}/{self.args.agent_embed_s_pretrain_epochs:>3} = {agent_s_embedding_loss.item():.6f}")
                            # self.logger.console_logger.info(f"pretrain_agent_s cost {t2 - t1:.4f}s")
                    else:
                        if self.replay_buffer.current_size >= self.args.batch_size:
                            self.agent_embed_pretrain_epoch += 1
                            # t3 = time.time()
                            agent_o_embedding_loss = self.agent_n.pretrain_agent_o(self.replay_buffer, self.logger, self.agent_embed_pretrain_epoch)
                            # t4 = time.time()
                            self.logger.console_logger.info(
                                f"aux o embedding loss {self.agent_embed_pretrain_epoch:>3}/{self.args.agent_embed_o_pretrain_epochs:>3} = {agent_o_embedding_loss.item():.6f}")
                            # self.logger.console_logger.info(f"pretrain_agent_o cost {t4 - t3:.4f}s")
                else:
                    if self.he2r_pretrain_epoch < self.args.he2r_pretrain_epochs:
                        self.he2r_pretrain_epoch += 1
                        # t5 = time.time()
                        recl_loss = self.agent_n.pretrain_he2r_net(self.replay_buffer, self.logger, self.he2r_pretrain_epoch)
                        # t6 = time.time()
                        self.logger.console_logger.info(
                            f"recl loss {self.he2r_pretrain_epoch:>3}/{self.args.he2r_pretrain_epochs:>3} = {recl_loss.item():.6f}")
                        # self.logger.console_logger.info(f"pretrain_he2r_net cost {t6 - t5:.4f}s")

                    else:
                        self.total_steps += episode_steps
                        if self.replay_buffer.current_size >= self.args.batch_size:
                            # t7 = time.time()
                            self.agent_n.train(self.replay_buffer, self.total_steps)
                            # t8 = time.time()
                            # self.logger.console_logger.info(f"train cost {t8 - t7:.4f}s")

            else:
                if self.agent_embed_pretrain_epoch < self.args.agent_embed_pretrain_epochs:  # 120
                    if self.replay_buffer.current_size >= self.args.batch_size:
                        self.agent_embed_pretrain_epoch += 1
                        agent_embedding_loss = self.agent_n.pretrain_agent_embedding(self.replay_buffer)
                        self.pretrain_agent_embed_loss.append(agent_embedding_loss.item())
                        self.logger.log_stat('agent_embedding_loss', agent_embedding_loss.item(), self.agent_embed_pretrain_epoch)
                        self.logger.console_logger.info(f"agent embedding loss {self.agent_embed_pretrain_epoch:>3}/{self.args.agent_embed_pretrain_epochs:>3} = {agent_embedding_loss.item():.6f}")
                else:
                    if self.he2r_pretrain_epoch < self.args.he2r_pretrain_epochs:  # 100
                        self.he2r_pretrain_epoch += 1
                        recl_loss = self.agent_n.pretrain_recl(self.replay_buffer)
                        self.pretrain_recl_loss.append(recl_loss.item())
                        # self.logger.log_stat('recl_loss', recl_loss.item(), self.he2r_pretrain_epoch)
                        self.logger.console_logger.info(f"recl loss {self.he2r_pretrain_epoch:>3}/{self.args.he2r_pretrain_epochs:>3} = {recl_loss.item():.6f}")

                    else:
                        self.total_steps += episode_steps
                        if self.replay_buffer.current_size >= self.args.batch_size:
                            self.agent_n.train(self.replay_buffer)
                    
        self.evaluate_policy()
        if self.args.save_replay:
            self.logger.console_logger.info("Closing training environment...")
            self.env.close()

            # 创建新环境专门用于保存回放
            self.env = StarCraft2Env(
                map_name=self.env_name,
                seed=self.seed + 9999,  # 使用不同的seed
                replay_dir=os.path.abspath(self.replay_path)
            )

            self.logger.console_logger.info("Generating final replays...")
            for i in range(5):
                win_tag, episode_reward, _ = self.run_episode_smac(evaluate=True)
                self.logger.console_logger.info(f"Final replay {i + 1}/5: win={win_tag}, reward={episode_reward}")

            self.env.save_replay()
            print(f"Final 5 replays saved!")

        if self.args.use_wandb:
            self.logger.finish_log()
         # save model
        self.save_model(save_step=True)
        self.env.close()

    def save_model(self, save_step= False):
        if save_step:
            model_path = f'{self.model_path}/{self.env_name}_step{self.total_steps}_'
            print(f'step_{self.total_steps} model is saving!!!!')
        else:
            model_path = f'{self.model_path}/{self.env_name}_seed{self.seed}_'
        if self.args.algorithm == 'HFiPR':
            torch.save(self.agent_n.eval_Q_net, model_path + 'q_net.pth')
            torch.save(self.agent_n.he2r_embedding_net, model_path + 'HE2R_net.pth')
            torch.save(self.agent_n.HFiN, model_path + 'FiR.pth')
            torch.save(self.agent_n.eval_mix_net.attention_net, model_path + 'attention_net.pth')
            torch.save(self.agent_n.eval_mix_net, model_path + 'mix_net.pth')
        else:
            torch.save(self.agent_n.eval_Q_net, model_path + 'q_net.pth')
            torch.save(self.agent_n.HFiN.role_embedding_net, model_path + 'role_net.pth')
            torch.save(self.agent_n.HFiN.agent_embedding_net, model_path + 'agent_embed_net.pth')
            torch.save(self.agent_n.eval_mix_net.attention_net, model_path + 'attention_net.pth')
            torch.save(self.agent_n.eval_mix_net, model_path + 'mix_net.pth')
    def evaluate_policy(self, ):
        '''
        func: evaluate policy and save 'evaluate_reward'&'win_rate' plot
        output: console info and .jpg plot
        '''
        win_times = 0
        evaluate_reward = 0
        for _ in range(self.args.evaluate_times):
            win_tag, episode_reward, _ = self.run_episode_smac(evaluate=True)
            if win_tag:
                win_times += 1
            evaluate_reward += episode_reward

        win_rate = win_times / self.args.evaluate_times
        evaluate_reward = evaluate_reward / self.args.evaluate_times
        self.win_rates.append(win_rate)
        self.evaluate_reward.append(evaluate_reward)
        self.logger.console_logger.info("total_steps:{} \t win_rate:{} \t evaluate_reward:{}".format(self.total_steps, win_rate, evaluate_reward))
        
        if self.args.use_wandb:
            self.logger.log_stat('evaluate_reward', evaluate_reward, self.total_steps)
            self.logger.log_stat('win_rate', win_rate, self.total_steps)
        if self.args.sns_plot:
            # # plot curve
            sns.set_style('whitegrid')
            fig, ax = plt.subplots()
            x_step = np.arange(len(self.win_rates))
            sns.lineplot(x=x_step, y=np.array(self.win_rates).flatten(),
                         label=self.args.algorithm, ax=ax)
            ax.set_ylabel('win_rates', fontsize=14)
            ax.set_xlabel(f'step*{self.args.evaluate_freq}', fontsize=14)
            ax.set_title(f'{self.args.algorithm} on {self.env_name}')

            fig.savefig(f'{self.save_path}/{self.env_name}_seed{self.seed}.jpg', dpi=300, bbox_inches='tight')
            plt.close(fig)

            # Save the win rates
            np.save(f'{self.save_path}/{self.env_name}_seed{self.seed}.npy', np.array(self.win_rates))
            np.save(f'{self.save_path}/{self.env_name}_seed{self.seed}_return.npy', np.array(self.evaluate_reward))
            self.logger.console_logger.info("win_rate plot saved!")
        
    def run_episode_smac(self, evaluate=False):
        '''
        func: run one smac episode
        output: win_tag:win or not; episode_reward:reward; episode_step:steps
        '''
        win_tag = False
        episode_reward = 0
        self.env.reset()
        
        self.agent_n.eval_Q_net.rnn_hidden = None
        if self.args.algorithm not in ('QMIX', 'VDN'):
            if self.args.algorithm == 'HFiPR':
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
            elif self.args.algorithm == 'HFiPR':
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
        return win_tag, episode_reward, episode_step+1