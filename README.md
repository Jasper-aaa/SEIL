# SEIL
The implementation of SEIL

Our implementation is mainly based on BAKU(https://github.com/siddhanthaldar/BAKU). 
Please follow the BAKU instructions to set up the environment and prepare the dataset.

We summarize the main changes as follows:

```
Added comprehensive libero data processing in config and dataset;

Added Record python script; # You can record your own initial states

We modified the dataset script in baku/read_dara/* to accommodate the generated demonstrations.

We Implement the Light-weight Selector in 'select' folder
```

Please follow the Train fewshot model -> Train selector -> Record -> Select -> Training loop.

To train the k-shot model in libero_long:

```
python train.py num_demos_per_task=k agent=baku suite=libero dataloader=libero suite/task=libero_10 suite.hidden_dim=256 
```

and record after traning

```
python record.py env_aug=True bc_weight=/path/to/weight record_path=/path/to/record agent=baku suite=libero dataloader=libero suite/task=libero_10 suite.hidden_dim=256 
```
