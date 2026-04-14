# Heterogeneous Formicary-inspired Policy Representation for Cooperative Multi-Agent Reinforcement Learning

Xikun Jiao, Yiyou Liang, Xu Han, Hui Zeng*

## Abstract

As multi-agent systems are increasingly applied in complex scenarios, the demand for efficient collaborative policies continues to grow. However, learning such policies remains challenging due to critical issues such as policy homogenization and difficulties in aligning individual and collective objectives. The formicary, with its hierarchical structure built by ants to meet their survival needs, enables efficient collaboration among individuals within this structured environment. This behavioral pattern aligns closely with the strategic requirements of collaborative multi-agent tasks. Inspired by the organizational principles of natural formicaries, we propose a heterogeneous formicary-inspired policy representation method (HFiPR). First, leveraging inherent differences between environmental features and agent interaction features, we construct a hierarchical bidirectional trajectory encoder. Its unique hierarchical architecture helps agents align individual and collective objectives while optimizing individual behavior. Second, to mitigate policy homogenization, we design a heterogeneity-enhanced representation refinement mechanism. By explicitly amplifying inter-agent differences at the high-dimensional feature level, this mechanism promotes behavioral diversity and strengthens heterogeneous agent behaviors. Experiments demonstrate that our method outperforms existing state-of-the-art approaches in both the challenging SMAC and SMACv2 tasks.

## Overview

![image-20260414152944927](C:\Users\Jungle_K\AppData\Roaming\Typora\typora-user-images\image-20260414152944927.png)

## **Instructions**

HFiPR tested on tasks SMAC ([v1](https://github.com/oxwhirl/smac) and [v2](https://github.com/oxwhirl/smacv2)).

## **Installation instructions**

Download the Linux version 4.10 of StarCraft II from the Blizzard's [repository](https://github.com/Blizzard/s2client-proto#downloads). By default, the game is expected to be in `~/StarCraftII/` directory. 
See `requirments.txt` file for more information about how to install the dependencies.

```
conda create -n HFiPR python=3.9.16 -y
conda activate HFiPR
pip install -r requirements.txt
```

## Run an experiment

You can execute the following command to run HFiPR:

```
bash run.sh
```

## Code Acknowledgment

This code is based on and modified from the implementation of [ACORM](https://github.com/NJU-RL/ACORM).