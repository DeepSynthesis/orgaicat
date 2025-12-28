# RxnFP Descriptor Generation

RxnFP requires Python 3.6. Please refer to the [official documentation](https://github.com/rxn4chemistry/rxnfp) for installation and usage.

## Installation

```bash
conda create -n rxnfp python=3.6 -y
conda activate rxnfp
conda install -c rdkit rdkit=2020.03.3 -y
conda install -c tmap tmap -y
pip install rxnfp openpyxl
```

## Usage

Activate the environment before running RxnFP descriptor generation scripts:

```bash
conda activate rxnfp
python generate_rxnfp_descriptor_aldol.py
python generate_rxnfp_descriptor_michael.py
```
