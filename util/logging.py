import os
import io
import logging
import wandb
import torch as th
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from collections import defaultdict

class Logger:
    def __init__(self, console_logger):
        self.console_logger = console_logger

        self.use_tb = False
        self.use_sacred = False
        self.use_hdf = False
        self.use_wandb = False

        self.stats = defaultdict(lambda: [])

    def setup_sacred(self, sacred_run_dict):
        self.sacred_info = sacred_run_dict.info
        self.use_sacred = True

    def setup_wandb(self, config, name, group, project_name='pymarl'):
        # Initialize wandb
        wandb.login(key="45c0fb745162b90fde7ab527e46be7ed98aa079e")
        wandb.init(project=project_name, group=group, config=config, name=name)
        self.use_wandb = True

    def log_stat(self, key, value, t, to_sacred=True):
        self.stats[key].append((t, value))

        if self.use_sacred and to_sacred:
            if key in self.sacred_info:
                self.sacred_info["{}_T".format(key)].append(t)
                self.sacred_info[key].append(value)
            else:
                self.sacred_info["{}_T".format(key)] = [t]
                self.sacred_info[key] = [value]

        if self.use_wandb:
            wandb.log({key: value}, step=t)

    def _fig_to_wandb(self, fig):
        return wandb.Image(fig)

    def log_ssm_debug(self, cache: dict, topk: int = 8):
        """
        cache: net.get_debug_cache() 返回的字典
        """
        wandb_logs = {}
        for key in cache.keys():
            h = cache[key]  # (B,L,D)
            h0 = h[0].cpu()  # 只取 batch0   (L,D)
            if len(h0.shape) != 2:
                h0 = h0.reshape(h0.shape[0], -1)
            L, D = h0.shape

            # # 1) heat-map
            # fig, ax = plt.subplots(figsize=(8, 4))
            # sns.heatmap(h0.T, cmap="magma", cbar=False, ax=ax)
            # ax.set_xlabel("timestep")
            # ax.set_ylabel("channel")
            # ax.set_title(f"{key} heat-map (batch0)")
            # wandb_logs[f"{key}_heatmap"] = self._fig_to_wandb(fig)
            #
            # # 2) mean / std curves
            # fig, ax = plt.subplots(figsize=(8, 3))
            # ax.plot(h0.mean(-1).numpy(), label="mean")
            # ax.plot(h0.std(-1).numpy(), label="std")
            # ax.legend()
            # ax.set_title(f"{key} mean & std over time")
            # wandb_logs[f"{key}_mean_std"] = self._fig_to_wandb(fig)
            #
            # # 3) top-k energetic channels
            # var = h0.var(0)
            # top_ids = th.topk(var, k=min(topk, D)).indices
            # fig, ax = plt.subplots(figsize=(8, 3))
            # for cid in top_ids:
            #     ax.plot(h0[:, cid].numpy(), label=f"ch{cid.item()}")
            # ax.legend()
            # ax.set_title(f"{key} top-{topk} channels")
            # wandb_logs[f"{key}_topk_curve"] = self._fig_to_wandb(fig)

            # 4) PCA scatter
            h_flat = h.reshape(-1, D).cpu().numpy()  # (B*L, D)
            xy = PCA(n_components=2).fit_transform(h_flat)
            fig, ax = plt.subplots(figsize=(4, 4))
            ax.scatter(xy[:, 0], xy[:, 1], s=4, alpha=.3)
            ax.set_title(f"{key} PCA")
            wandb_logs[f"{key}_PCA"] = wandb.Image(fig)
            fig.clf()

        wandb.log(wandb_logs)

    def finish_log(self):
        wandb.finish()

    def print_recent_stats(self):
        log_str = "Recent Stats | t_env: {:>10} | Episode: {:>8}\n".format(*self.stats["episode"][-1])
        i = 0
        for (k, v) in sorted(self.stats.items()):
            if k == "episode":
                continue
            i += 1
            window = 5 if k != "epsilon" else 1
            #item = "{:.4f}".format(np.mean([x[1] for x in self.stats[k][-window:]]))
            item = "{:.4f}".format(th.mean(th.tensor([x[1] for x in self.stats[k][-window:]])))
            log_str += "{:<25}{:>8}".format(k + ":", item)
            log_str += "\n" if i % 4 == 0 else "\t"
        self.console_logger.info(log_str)


# set up a custom logger
def get_logger(txt_save=False, project_dir=None):
    logger = logging.getLogger()
    logger.handlers = []
    ch = logging.StreamHandler()
    console_formatter = logging.Formatter('[%(levelname)s %(asctime)s] %(name)s %(message)s', '%H:%M:%S')
    ch.setFormatter(console_formatter)
    logger.addHandler(ch)

    # if txt_save:
    #     log_file = os.path.join(project_dir, "console_info.txt")
    #     fh = logging.FileHandler(log_file, encoding='utf-8')
    #     file_formatter = logging.Formatter(
    #         '[%(levelname)s %(asctime)s] %(name)s - %(message)s',
    #         '%Y-%m-%d %H:%M:%S'
    #     )
    #     fh.setFormatter(file_formatter)
    #     logger.addHandler(fh)

    logger.setLevel('INFO')

    return logger