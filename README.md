
Snow Microwave Radiative Transfer model
============================================= 
# Modified SMRT Model

This repository is a modified version of the original [SMRT (Snow Microwave Radiative Transfer) model](https://github.com/smrt-model/smrt) 

SMRT is based on incoherent radiative transfer theory and originally designed for terrestrial snow and sea ice. We adopted and configured SMRT to the case of Enceladus, an icy moon of Saturn for the interpretation of Cassini RADAR observa-
tions both in active and passive mode. 


## Original project

- **Original repository:** https://github.com/smrt-model/smrt
- **Original developers:** Ghislain Picard, Melody Sandells, Henning Löwe, and contributors.
- **Original documentation:** https://smrt.readthedocs.io/

## Modifications and additional developments

This repository includes modifications and extensions to the original SMRT code. These include:

- Effective permittivity calculations.
- Electrical skin or penetration depth calculations.
- Single core, multiprocessing capabilities for job subsmission. 
- Main files to run simulations for Cassini RADAR observations

<!--*Note: This list should be updated as new features are added.*-->

## Installation

### 1. Create a Conda environment

```bash
conda create -n smrt 
conda activate smrt
```

### 2. Install the required dependencies

```bash
conda install numpy scipy xarray pandas matplotlib
```

### 3. Clone this repository

```bash
git clone https://github.com/Rosh-2023/smrt_model.git
```

### 4. Configure PYTHONPATH permanently

Python needs to know where the cloned SMRT repository is located.

**For macOS/Linux:**

Open your shell configuration file:

```bash
nano ~/.bashrc
```

For users of Zsh (the default shell on modern macOS), use:

```bash
nano ~/.zshrc
```

Add the following line at the end of the file, replacing the path with the actual absolute path to the cloned repository:

```bash
export PYTHONPATH="${PYTHONPATH}:/the/full/path/to/smrt_model"
```

Save the file and reload the configuration:

```bash
source ~/.bashrc
```

For Zsh, use:

```bash
source ~/.zshrc
```

**For Windows:**

1. Search for **Edit the system environment variables** in the Windows Start menu.
2. Open **Environment Variables**.
3. Under *User variables*, select **New**.
4. Set the variable name to `PYTHONPATH`.
5. Set its value to the full path of the cloned repository, for example:

   `C:\Users\your_username\smrt_model`

6. Click OK to save the changes and restart your terminal.

### 5. Verify the installation

Activate the Conda environment and run:

```bash
python -c "import smrt; print('SMRT imported successfully')"
```

<!--
Clone this repository:

```bash
git clone https://github.com/Rosh-2023/smrt_model.git
```

Install the required dependencies according to the project's installation instructions.
-->

## License and attribution
<!--

License information
--------------------

-->
See the file ``LICENSE.txt`` for terms & conditions for usage, and a DISCLAIMER OF ALL
WARRANTIES.

DISCLAIMER: This version of SMRT is under peer review. Please use this software with caution, ask for assistance if needed, and let us know any feedback you may have.

Copyright (c) 2016-2025 Ghislain Picard, Melody Sandells, Henning Löwe.
