# TRENDY-models-evaluation-using-DryFlux
This repository contains the scripts associated with Pervin et al. "Importance of plant functional type, dynamic vegetation and fire interaction for process-based modeling of gross carbon uptake across the drylands of western North America"

---------------------------------------------
## Files and Folders

### Code and Figure Generation

- **Fig_1.py:** Reads the climate data (`crujra_halfdeg_v2.3_1970-2021.nc`) and aridity index, applies the study area mask, and generates Figure 1.

- **Fig_2&3_S4_Table2.py:** Reads aridity index, DryFlux, and TRENDY files, applies the crop mask, and generates Figures 2 and 3 and Table 4. It also generates Figure S2, a ridgeline plot of the Kernel Density Estimates.

- **Fig_4.py:** Calculates the area-weighted difference between the standard deviation of TRENDY models and DryFlux GPP, as well as the area-weighted mean PFT covers, to generate Figure 4.

- **Fig_5_S1.py:** Uses TRENDY PFTs, MODIS VCF, and RAP fractional covers to generate Figure 5. It also generates mean PFT cover maps.

- **Fig_6.py:** Generates scatter plots using TRENDY GPP and PFTs, DryFlux GPP, and MODIS VCF and RAP fractional cover data.

- **Fig_7&8_S3.py:** Processes TRENDY model, GFED5, and FireCCI burnt area data and generates maps and plots of burnt area data.

- **Fig_S2.py:** Processes TRENDY and DryFlux GPP and generates supplementary figure 2: mean GPP plot.
