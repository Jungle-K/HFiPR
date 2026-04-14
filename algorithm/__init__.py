REGISTRY = {}


from .vdn_qmix import VDN_QMIX
from .acorm_base import ACORM_Agent
from .fearole_v1 import FeaRole_Agent_v1
from .fearole_v2 import FeaRole_Agent_v2
from .fearole_v3 import FeaRole_Agent_v3
from .HFiPR import HFi_Agent

REGISTRY['QMIX']      = VDN_QMIX
REGISTRY['VDN']       = VDN_QMIX
REGISTRY['ACORM']     = ACORM_Agent
REGISTRY['HFiPR']     = HFi_Agent