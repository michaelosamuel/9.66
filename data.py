"""data.py - load PD_data_choice.csv into arrays."""
from dataclasses import dataclass

import numpy as onp
import pandas as pd

from world import *

# =============================================================================================
# 5. DATA
# =============================================================================================
@dataclass
class Data:
    ids: onp.ndarray
    chris: onp.ndarray     # (N, T) 0 = cooperate, 1 = defect
    me: onp.ndarray        # (N, T)
    p2: onp.ndarray        # (N, T) Chris's P(cooperate)
    vol: onp.ndarray       # (N,) 0/1/2 = low/medium/high, inferred from p2_prob switches
    start: onp.ndarray     # (N,) 1 = Chris starts in the cooperative mode

    def take(self, idx):
        return Data(*(x[idx] for x in (self.ids, self.chris, self.me, self.p2, self.vol, self.start)))

def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    missing = [v for k, v in COLS.items() if v not in df.columns and k != "trial"]
    if missing:
        raise KeyError(f"Columns {missing} not in the CSV. Columns present: {list(df.columns)}. "
                       "Edit COLS at the top of the file.")
    if COLS["trial"] not in df.columns:
        df[COLS["trial"]] = df.groupby(COLS["subject"]).cumcount()
    df = df.sort_values([COLS["subject"], COLS["trial"]])
    level = {1: 0, 3: 1, 7: 2}
    ids, chris, me, p2, vol, start = [], [], [], [], [], []
    for sid, d in df.groupby(COLS["subject"]):
        if len(d) != N_ROUNDS:
            print(f"skipping {sid}: {len(d)} rounds"); continue
        pr = d[COLS["p2_prob"]].to_numpy(float)
        n_sw = int((onp.abs(onp.diff(pr)) > 0.1).sum())
        if n_sw not in level:
            print(f"skipping {sid}: {n_sw} switches in p2_prob"); continue
        ids.append(sid)
        chris.append((d[COLS["chris"]].to_numpy() != COOPERATE_CODE).astype(int))
        me.append((d[COLS["me"]].to_numpy() != COOPERATE_CODE).astype(int))
        p2.append(pr); vol.append(level[n_sw]); start.append(int(pr[0] > 0.5))
    data = Data(onp.array(ids), onp.array(chris), onp.array(me), onp.array(p2),
                onp.array(vol), onp.array(start))
    print(f"{len(ids)} participants; volatility counts {onp.bincount(data.vol)}; "
          f"overall cooperation {1 - data.me.mean():.3f}")
    return data
