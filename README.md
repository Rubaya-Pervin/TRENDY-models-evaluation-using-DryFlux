# TRENDY-models-evaluation-using-DryFlux
This repository contains the scripts associated with Pervin et al. "Importance of plant functional type, dynamic vegetation and fire interaction for process-based modeling of gross carbon uptake across the drylands of western North America"

---------------------------------------------
## Files and Folders

code: code used in the data analysis and creating plots

  Fig_1.py: Reads climate data crujra_halfdeg_v2.3_1970-2021.nc file, Aridity index, uses study area mask to create figure 1
  
  Fig_2&3_S4_Table2.py: Read aridity index, DryFlux, and TRENDY files, apply crop mask, create Figures 2, 3, and Table 4. Also generate figure S2: a ridgeline plot of the Kernel Density Estimates
  
  Fig_4.py: Calculate the area-weighted difference between the standard deviation of TRENDY models and DryFlux GPP and the area-weighted mean PFT covers to generate Figure 4.
  
  Fig_5_S1.py: Use TRENDY PFTs, MODIS VCF, and RAP fractional covers to generate figure 5; Also generates mean PFT cover maps 
  
  Fig_6.py: Generates scatter plots using TRENDY GPP and PFTs, DryFlux GPP and MODIS VCF and RAP fractional cover data.
  
  Fig_7&8_S3.py: Processes TRENDY model, GFED5, and FireCCI burnt area data and creates maps and plots for burnt area data
  
