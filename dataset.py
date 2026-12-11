"""Dataset dels àudios de MedDialog-Audio a partir d'un índex CSV, i partició per diàleg."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import librosa
import numpy as np
import pandas as pd
from torch.utils.data import Dataset

# El corpus és a 24 kHz i tots els models esperen 16 kHz
SAMPLE_RATE = 16000


class MedDialogDataset(Dataset):

    def __init__(self, index: str | pd.DataFrame, limit: Optional[int] = None):
        super().__init__()
        self.index_df = (index if isinstance(index, pd.DataFrame) else pd.read_csv(index)).reset_index(drop=True)
        if limit:
            self.index_df = self.index_df.head(limit)

    def __len__(self):
        return len(self.index_df)

    def __getitem__(self, idx) -> Tuple[np.ndarray, int]:
        audio, _ = librosa.load(self.index_df.loc[idx, 'fitxer'], sr=SAMPLE_RATE, mono=True)
        return audio, idx


def collate_batch(batch) -> Tuple[List[np.ndarray], List[int]]:
    # Els àudios tenen durades diferents: es passen com a llista i el
    # processador de cada model ja els iguala
    audios, idxs = zip(*batch)
    return list(audios), list(idxs)


def partir_per_dialeg(df: pd.DataFrame, prop_test: float, prop_val: float, llavor: int) -> Dict[str, List[str]]:
    """
    Diàlegs d'entrenament, validació i prova: cap diàleg és en dos conjunts.

    Les set condicions d'una frase comparteixen la transcripció. Partint per
    fitxer, la versió neta podria quedar a entrenament i la sorollosa a prova, i
    la millora seria memòria i no aprenentatge. Només entren els diàlegs amb
    totes les frases en totes les condicions: cada conjunt té els mateixos
    àudios en cada soroll.
    """
    d = df.assign(dialeg=df['dialeg'].astype(str))
    per_frase = d.groupby(['dialeg', 'parlant'])['condicio'].nunique()
    incomplets = set(per_frase[per_frase < d['condicio'].nunique()].index.get_level_values('dialeg'))
    # Ordenats abans de barrejar: la partició depèn només de la llavor
    dialegs = sorted(set(d['dialeg']) - incomplets)
    dialegs = [dialegs[i] for i in np.random.default_rng(llavor).permutation(len(dialegs))]
    n_test, n_val = round(len(dialegs) * prop_test), round(len(dialegs) * prop_val)
    return {'test': dialegs[:n_test], 'val': dialegs[n_test:n_test + n_val], 'train': dialegs[n_test + n_val:]}


if __name__ == '__main__':
    # La mateixa partició que farà entrenar.py (90/5/5 per diàleg, llavor 42), sense entrenar res: serveix per
    # avaluar els models originals amb les converses de prova. Ús: python dataset.py INDEX.csv split.json
    import json
    import sys
    from pathlib import Path
    split = partir_per_dialeg(pd.read_csv(sys.argv[1]), 0.05, 0.05, 42)
    Path(sys.argv[2]).write_text(json.dumps(split), encoding='utf-8')
    print({k: len(v) for k, v in split.items()})
