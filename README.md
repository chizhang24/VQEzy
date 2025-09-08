# VQEzy: An Open-Source Dataset for Parameter Initialization in VQEs

## Overview

`VQEzy` is a large scale dataset, collecting 12,110 instances across 3 domains and 7 application tasks. Each instance contains the full description of the target VQE Hamiltonian, full optimal trajectory and the optimal parameters after optimization. `VQEzy` is collected via the process shown in 


<embed src="figures/VQEzy_overview.pdf" type="application/pdf" width="600" height="400">


`VQEzy` highlights the contributions below

* `VQEzy` is the first large dataset spanning large scale and various VQE applications, compared to previous work with less than 500 instances
* `VQEzy` records comprehensive VQE optimization data, each instances contains rich attributes: target hamiltonians, ansatz architecture, optimal parameters and full optimization trajectory. 

`VQEzy` can be used for 

* VQE initialization and optimization.
* Transfer learning across VQE tasks
* VQE architecture design and research.

We'll continue to refine and expand this resource to support future research in VQE optimization.

1. Install dependencies.
   The authors used [uv](https://docs.astral.sh/uv/) to manage the python environment. Make sure you have `uv` installed, via the command below

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

The authors curated the dataset on a Ubuntu 22.04 LTS machine, with CUDA version 12.8. To reproduce the dependencies of `VQEzy`, it is highly recommended to use a Linux machine with the same CUDA version. Otherwise the library `TorchQuantum` might have conflicts.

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
