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

