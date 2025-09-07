# VQEzy: An Open-Source Dataset for Parameter Initialization in VQEs


The authors used [uv](https://docs.astral.sh/uv/) to manage the python environment. Make sure you have `uv` installed. 

The authors curated the dataset on a Ubuntu 22.04 LTS machine, with CUDA version 12.8. To reproduce the dependencies of `VQEzy`, it is highly recommended to use a Linux machine with the same CUDA version. Otherwise the library `TorchQuantum` might have conflicts. 

1. Install dependencies. 
To install the dependencies used, first clone the repo 
```bash
git clone https://github.com/chizhang24/VQEzy.git 
```
Then in the `VQEzy` folder, run 

```bash
uv sync
``` 
to automatically install the dependencies. 

2. Components 
The datasets are stored in 3 subfolders: `qmanybody`, `qchem` and  `qasmbench`, corresponding to applications in quantum manybody physics, quantum chemistry and random VQE application, respectively. 

The subfolder `figures` contains all figures used in the paper, drawn by the `visualization.ipynb` jupyter notebook. 

The `ansatz.py` script contains the definitions of all ansätze used. 

The `data_samply.py` script contains all the main functions for sampling the instances in the dataset. 