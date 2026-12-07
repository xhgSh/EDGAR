# EDGAR

Official code for **EDGAR: Embedding-Driven Generation and Reconstruction for Unsupervised Dynamic Graph Anomaly Detection** .


## Requirements

```text
python==3.9
pandas==1.5.2
numpy==1.23.5
torch==1.13.1
scikit-learn==1.1.3
tqdm==4.65.0
```


## Datasets

EDGAR is evaluated on four dynamic graphs. All training / evaluation files should live under `data/`.

| Dataset | Description | Download |
| --- | --- | --- |
| Wikipedia | User–page interactions; banned users as anomalies | [JODIE (SNAP)](http://snap.stanford.edu/jodie/) |
| Reddit | User–subreddit interactions; banned users as anomalies | [JODIE (SNAP)](http://snap.stanford.edu/jodie/) |
| Bitcoin-Alpha | Bitcoin trust network; untrustworthy users as anomalies | [SNAP Bitcoin Alpha](https://snap.stanford.edu/data/soc-sign-bitcoin-alpha.html) |
| Bitcoin-OTC | Bitcoin trust network; untrustworthy users as anomalies | [SNAP Bitcoin OTC](http://snap.stanford.edu/data/soc-sign-bitcoinotc.html) |



## Preprocessing


```bash
python utils/preprocess_data.py --data wikipedia
python utils/preprocess_data.py --data reddit
python utils/preprocess_data.py --data bitcoinalpha
python utils/preprocess_data.py --data bitcoinotc
```

This writes `data/ml_<dataset>.csv` (and placeholder `.npy` feature files that EDGAR does not use).

## Main experiments


```bash
python main.py -d wikipedia
python main.py -d reddit
python main.py -d bitcoinalpha
python main.py -d bitcoinotc
```

Default settings: 10 epochs, initial learning rate `3e-6` with power-cosine annealing (`cos_pow=3.0`, `eta_min_ratio=0.05`), and asymmetry-aware DWA (`card_pow=1.2`, `dwa_T=2.0`).

Logs are written to `log/`. The reported metric is **AUC**.



## Acknowledgement

This project is developed based on [SLADE](https://github.com/jhsk777/SLADE).  
We thank the authors for releasing their code.
