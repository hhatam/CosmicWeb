# CosmicWeb

CosmicWeb is a pipeline for reconstructing the COSMOS-Web large-scale structure using weighted kernel density estimation (KDE). The workflow produces per-slice density maps, per-galaxy overdensities, and files that can be used for visualization and analysis. For a full detail of the procedure, you can read Hatamnia et al. 2026a. The cosmic-web environments (field, filament, cluster) built on these maps are presented in Hatamnia et al. 2026b.


![Cosmic Web Visualization](Assets/cosmos_web_slice.png)

---

## Data Release

The reconstructed density maps and per-galaxy overdensity catalogs are now publicly available via the official COSMOS-Web data release portal and Google Drive:

https://cosmos2025.iap.fr/lss.html

https://drive.google.com/drive/folders/1FaqB8LKz1Sdrc-vnBJ_cv6pHbGS5rSEJ?usp=sharing

The Google Drive folder has two subfolders, each with its own ReadMe.

- `Hatamnia2026a` holds the density catalog of Hatamnia et al. 2026a, with the density maps of 157 redshift slices over 0.4 < z < 9.5 and the overdensity of each galaxy.
- `Hatamnia2026b` holds the catalog of Hatamnia et al. 2026b, a single FITS file (`cosmosweb_cwlss2_environments.fits`) with the COSMOS2025 ID, overdensity (1 + δ) and cosmic-web environment flag (0 field, 1 filament, 2 cluster) of 157,401 galaxies at 0.4 ≤ z < 5.5, and the 1 + δ maps of the 131 redshift slices over this range with a WCS for plotting in RA and Dec.

Jupyter notebooks demonstrating how to load and use the released catalogs are provided in:  
`Codes/6-Process_Available_Data.ipynb` (Hatamnia et al. 2026a)  
`Codes/7-Environment_Catalog.ipynb` (Hatamnia et al. 2026b)

---

## Pipeline

### 1. Galaxy Weight Estimation
Photometric-redshifts are used to compute statistical weights for each galaxy.  
**File:** `1-Weight_Estimations.ipynb`

### 2. Bandwidth Estimation
Smoothing bandwidths are derived for each redshift slice.  
**File:** `2-Bandwidth.ipynb`

### 3. Density Map Construction
Weighted KDE density maps are generated for all slices across the COSMOS-Web field.  
**File:** `3-Density_Construction.py`

### 4. Per-Galaxy Density Extraction
Each galaxy’s overdensity is computed.  
**File:** `4-Galaxy_Density.ipynb`

### 5. Using the Generated Products
Instructions and examples showing how to load density maps and visualize them.  
**File:** `5-Plotting_Slices.ipynb`

### 6. Using the Public Catalog (Hatamnia et al. 2026a)
Demonstrates how to load and work with the publicly released COSMOS-Web LSS catalog of Hatamnia et al. 2026a.  
**File:** `Codes/6-Process_Available_Data.ipynb`

### 7. Using the Environment Catalog (Hatamnia et al. 2026b)
Demonstrates how to load the cosmic-web environment catalog of Hatamnia et al. 2026b, read each part of the file, plot a density slice in RA and Dec, and look up the overdensity and environment of a galaxy.  
**File:** `Codes/7-Environment_Catalog.ipynb`


---

## Citing This Work

If you use any part of this pipeline or catalog, please cite:

- Hatamnia et al. 2026b [(arXiv)](https://arxiv.org/abs/2612.00137)  
- Hatamnia et al. 2026a [(ADS)](https://ui.adsabs.harvard.edu/abs/2025arXiv251110727H/abstract)  
- Taamoli et al. 2024 [(ADS)](https://ui.adsabs.harvard.edu/abs/2024ApJ...966...18T/abstract)  
- Chartab et al. 2020 [(ADS)](https://ui.adsabs.harvard.edu/abs/2020ApJ...890....7C/abstract)  
- Darvish et al. 2015 [(ADS)](https://ui.adsabs.harvard.edu/abs/2015ApJ...805..121D/abstract)

---

## AR Demonstration

An augmented-reality visualization of COSMOS-Web has been developed in Unity.




https://github.com/user-attachments/assets/f8176ba1-4457-4a67-8840-c80d784037c3
