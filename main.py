import argparse
from run import Runner
from util.logging import get_logger
import torch

if __name__ == '__main__':
    parser = argparse.ArgumentParser("Hyperparameter Setting for QMIX,VDN and ACORM in SMAC environment")
    parser.add_argument("--max_train_steps", type=int, default=3000000, help="Maximum number of training steps")
    parser.add_argument("--evaluate_freq", type=int, default=10000, help="Evaluate the policy every 'evaluate_freq' steps")
    parser.add_argument("--log_print_freq", type=int, default=2000, help="Print log every 'log_print_freq' steps")
    parser.add_argument("--evaluate_times", type=float, default=32, help="Evaluate times")
    # parser.add_argument("--save_freq", type=int, default=int(1e5), help="Save frequency")
    parser.add_argument("--algorithm", type=str, default="HFiPR", help="QMIX or VDN")
    parser.add_argument("--epsilon", type=float, default=1.0, help="Initial epsilon")
    parser.add_argument("--epsilon_decay_steps", type=float, default=80000, help="How many steps before the epsilon decays to the minimum")
    parser.add_argument("--epsilon_min", type=float, default=0.02, help="Minimum epsilon")
    parser.add_argument("--buffer_size", type=int, default=5000, help="The capacity of the replay buffer")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (the number of episodes)")
    parser.add_argument("--lr", type=float, default=6e-4, help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99, help="Discount factor")
    parser.add_argument("--qmix_hidden_dim", type=int, default=32, help="The dimension of the hidden layer of the QMIX network")
    parser.add_argument("--hyper_hidden_dim", type=int, default=64, help="The dimension of the hidden layer of the hyper-network")
    parser.add_argument("--hyper_layers_num", type=int, default=2, help="The number of layers of hyper-network")
    parser.add_argument("--rnn_hidden_dim", type=int, default=64, help="The dimension of the hidden layer of RNN")
    parser.add_argument("--mlp_hidden_dim", type=int, default=64, help="The dimension of the hidden layer of MLP")
    parser.add_argument("--add_last_action", type=bool, default=True, help="Whether to add last actions into the observation")
    parser.add_argument("--use_hard_update", type=bool, default=False, help="Whether to use hard update")
    parser.add_argument("--use_lr_decay", type=bool, default=True, help="Whether to use learning rate decay")
    parser.add_argument("--lr_decay_steps", type=int, default=500, help="every steps decay steps")
    parser.add_argument("--lr_decay_rate", type=float, default=0.98, help="learn decay rate")
    parser.add_argument("--target_update_freq", type=int, default=100, help="Update frequency of the target network")
    parser.add_argument("--tau", type=float, default=0.005, help="If use soft update")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument('--device', type=str, default='cuda:0')
    parser.add_argument('--env_name', type=str, default='MMM2')

    # plot
    parser.add_argument("--sns_plot", type=bool, default=True, help="Whether to use seaborn plot")
    parser.add_argument("--tb_plot", type=bool, default=False, help="Whether to use tensorboard plot")
    # log
    parser.add_argument("--use_wandb", type=bool, default=True, help="Use wandb to log or not")
    
    # HFiN
    parser.add_argument("--fea_type", type=str, default='soaction', help="Which type of fea embedded for agent")  # [base, saction, soaction]
    parser.add_argument("--agent_embedding_hidden_dim", type=int, default=128, help="The hidden dimension of the agent embedding")
    parser.add_argument("--agent_embedding_dim", type=int, default=128, help="The dimension of the agent embedding")
    parser.add_argument("--he2r_embedding_dim", type=int, default=64, help="The dimension of the he2r embedding")
    parser.add_argument("--use_ln", type=bool, default=False, help="Whether to use layer normalization")
    parser.add_argument("--cluster_num", type=int, default=int(3), help="the cluster number of knn")
    parser.add_argument("--recl_lr", type=float, default=8e-4, help="Learning rate")  # 8e-4
    parser.add_argument("--agent_embedding_lr", type=float, default=1e-3, help="agent_embedding Learning rate")
    parser.add_argument("--train_hfi_freq", type=int, default=100, help="Train frequency of the HFiN network")  # 200
    parser.add_argument("--hfi_tau", type=float, default=0.005, help="If use soft update")
    parser.add_argument("--multi_steps", type=int, default=1, help="Train frequency of the HFiN network")

    # attention
    parser.add_argument("--att_type", type=str, default='base_plus', help="The attention module")
    parser.add_argument("--att_dim", type=int, default=128, help="The dimension of the attention net")
    parser.add_argument("--att_out_dim", type=int, default=64, help="The dimension of the attention net")
    parser.add_argument("--n_heads", type=int, default=4, help="multi-head attention")
    parser.add_argument("--soft_temperature", type=float, default=1.0, help="multi-head attention")
    parser.add_argument("--state_embed_dim", type=int, default=64, help="The dimension of the gru state net")

    parser.add_argument("--save_att_fig", type=bool, default=False, help="save attention module heat map or not")
    parser.add_argument("--att_fig_freq", type=int, default=10000, help="frequency of ssm hidden visualization")

    # save path
    parser.add_argument("--output_path", type=str, default='./result')  # /data_student_2/jiaoxikun/MARL/ACORM/ACORM_QMIX
    parser.add_argument("--info", type=str, default='macc_base')

    # for embedding
    parser.add_argument("--pretrain_steps", type=int, default=128, help="emb hidden")
    parser.add_argument("--train_he2r_freq", type=int, default=101, help="key state Loss Weight")  # 101
    parser.add_argument("--train_aux_he2r_freq", type=int, default=200, help="key state Loss Weight")  # 200
    parser.add_argument("--emb_hidden_dim", type=int, default=128, help="emb hidden")
    parser.add_argument("--emb_dim", type=int, default=128, help="emb out")
    parser.add_argument("--proj_dim", type=int, default=128, help="projector")
    parser.add_argument("--key_state_dim", type=int, default=128, help="state key predictor")
    parser.add_argument("--temperature", type=float, default=0.1, help="Contrastive temperature")
    parser.add_argument("--w_contrastive", type=float, default=0.5, help="Contrastive Loss Weight")  # easy:0.5;hard:0.2
    parser.add_argument("--w_inverse", type=float, default=0.3, help="Inverse Loss Weight")  # 0.3
    parser.add_argument("--w_forward", type=float, default=0.2, help="Forward Loss Weight")
    parser.add_argument("--w_key_state", type=float, default=0.5, help="key state Loss Weight")
    parser.add_argument("--save_replay", type=bool, default=True, help="save replay or not")

    args = parser.parse_args()
    args.epsilon_decay = (args.epsilon - args.epsilon_min) / args.epsilon_decay_steps
    torch.multiprocessing.set_start_method('spawn')

    logger = get_logger()
    runner = Runner(args, logger)
    runner.run()

