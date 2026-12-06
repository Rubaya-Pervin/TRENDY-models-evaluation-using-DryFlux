#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os, random, glob, math, cartopy
from pathlib import Path
from osgeo import gdal
import datetime, calendar, string
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import colors
import cartopy.crs as ccrs
import seaborn as sns
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.image as mpimg
import matplotlib.gridspec as gridspec
import statsmodels.formula.api as smf
from matplotlib.patches import Rectangle
import skimage.transform as st
from scipy.ndimage import zoom
import netCDF4 as nc


# In[2]:


def label_generator(case='lowercase letter', start='', end=''):
	"""
	Generates a label with a), b) etc
	"""
	choose_type = {'lowercase letter': string.ascii_lowercase, \
		       'uppercase letter': string.ascii_uppercase}
		       #'arabic number': string.digits}
		      # 'lowercase roman': [roman.toRoman(int(i)+1).lower() for i in string.digits]+[roman.toRoman(int(i)+11).lower() for i in string.digits], \
		      # 'uppercase roman': [roman.toRoman(int(i)+1) for i in string.digits]+[roman.toRoman(int(i)+11) for i in string.digits] }
	generator = ('%s%s%s' %(start, letter, end) for letter in choose_type[case])

	return generator


# In[3]:


#getting dryland data
def get_dryland(AI,data):
    m1 = np.ma.masked_where(AI>0.5, data)
    dryland = np.ma.masked_where(AI<0.05, m1 )
    #masking out cold dryland
    #m3 = np.ma.masked_where(lat<-55, m2 )
    #dryland = np.ma.masked_where(lat>55, m3)
    return dryland


# In[4]:


def resize(dt):
    for n,x in enumerate(dt):
        dt[n] = st.resize(x, (360, 720), order=0, preserve_range=True, anti_aliasing=False)
    return dt


# In[5]:


def get_lon_lat(num_rows,num_cols,resolution,top_left_y,top_left_x):           # Define the dimensions of the raster dataset
    # Generate the row and column indices
    row = np.arange(num_rows)
    col = np.arange(num_cols)

    # Calculate latitude and longitude for each pixel
    lat = top_left_y - resolution * row
    lon = top_left_x + resolution * col
    return lon,lat


# In[6]:


outdir = '/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Figures/SWUS/PFTmaps/'


# In[7]:


#crop mask and gpp data list 
mask_list = [ 'CLASSIC', 'CLM5','IBIS', 'ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPX Bern', 'OCN', 'ORCHIDEE', 'SDGVM', 'VISIT','YIBs']
model_list = ['CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'OCN', 'ORCHIDEE', 'SDGVM', 'VISIT', 'YIBs']


# In[8]:


model_list = ['CABLE POP', 'CLASSIC', 'CLM5','IBIS','ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPJwsl','LPX Bern', 'OCN', 'ORCHIDEE', 'SDGVM', 'VISIT','YIBs']

# directory containing the files
pft_dir = '/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Trendy/V11/PFT/TRENDY-v11_cropMasked/'

# Create a mapping of model names to their files
model_files = {}
for f in Path(pft_dir).glob('*_masked.npz'):
    model_name = f.stem.replace('_masked', '')
    if model_name == 'ISBA-CTRIP':
        model_name = 'ISBA CTRIP'
    model_files[model_name] = str(f)

# Also check for .npz files without '_masked'
for f in Path(pft_dir).glob('*.npz'):
    if '_masked' not in f.stem:
        model_name = f.stem
        if model_name == 'CABLE POP':
            model_files[model_name] = str(f)
        elif model_name == 'LPJwsl':
            model_files[model_name] = str(f)

# Now create the sorted list
sorted_pft_files = []
for model in model_list:
    if model in model_files:
        sorted_pft_files.append(model_files[model])
    else:
        print(f"Warning: No file found for model {model}")
        sorted_pft_files.append(None)


# In[27]:


# Define file paths and years of interest
years = np.arange(2001, 2017)  
base_path = "/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/FractionalCover/RAP/global_np_files"
cover_types = {
    "woody": [],
    "nonwoody": [],
    "allveg": [],
    "barren": []
}

# Load, process, and sum cover types for each year
for year in years:
    # Load relevant bands for each year
    annual_grass = np.load(os.path.join(base_path, f"{year}Band 1_annual forb and grass_05.npy"))
    bare_ground = np.load(os.path.join(base_path, f"{year}Band 2_bare ground_05.npy"))
    litter = np.load(os.path.join(base_path, f"{year}Band 3_litter_05.npy"))
    perennial_grass = np.load(os.path.join(base_path, f"{year}Band 4_perennial forb and grass_05.npy"))
    shrub = np.load(os.path.join(base_path, f"{year}Band 5_shrub_05.npy"))
    tree = np.load(os.path.join(base_path, f"{year}Band 6_tree_05.npy"))

    # Calculate cover types
    woody = tree + shrub
    nonwoody = annual_grass + perennial_grass
    allveg = woody + nonwoody
    barren = bare_ground

    # Append the arrays to the corresponding lists for each cover type
    cover_types["woody"].append(woody)
    cover_types["nonwoody"].append(nonwoody)
    cover_types["allveg"].append(allveg)
    cover_types["barren"].append(barren)

# Convert lists to 3D arrays with shape (year, lat, lon)
for cover_type in cover_types:
    cover_types[cover_type] = np.stack(cover_types[cover_type], axis=0)
    
# Calculate the mean across years for each cover type
rap_mean_woody = np.ma.mean(cover_types["woody"], axis=0)
rap_mean_nonwoody = np.ma.mean(cover_types["nonwoody"], axis=0)
rap_mean_allveg = np.ma.mean(cover_types["allveg"], axis=0)
rap_mean_barren = np.ma.mean(cover_types["barren"], axis=0)

# Calculate the standard deviation across years for each cover type
rap_std_woody = np.ma.std(cover_types["woody"], axis=0)
rap_std_nonwoody = np.ma.std(cover_types["nonwoody"], axis=0)
rap_std_allveg = np.ma.std(cover_types["allveg"], axis=0)
rap_std_barren = np.ma.std(cover_types["barren"], axis=0)


# In[10]:


lon,lat = get_lon_lat(360,720,0.5,90,-180)


# In[11]:


rap = [std_allveg, std_woody, std_nonwoody, std_barren]


# In[12]:


modis_fn = glob.glob('/Users/rpervin/OneDrive - Indiana University/Research Projects/Evaluation_TRENDY_GPP/Data/FractionalCover/MODIS_VCF_Global_2001_2016/*')
for f in modis_fn: 
    print(f)


# In[13]:


# Define file paths and years of interest
years = np.arange(2001, 2017)  # Modify this range according to your dataset
base_path = "/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/FractionalCover/MODIS_VCF_Global_2001_2016"
cover_types = {
    "woody": [],
    "nonwoody": [],
    "allveg": [],
    "barren": []
}

# Load, process, and sum cover types for each year
for year in years:
    # Load relevant bands for each year
    ds = gdal.Open(os.path.join(base_path, f"MODIS_VCF_Global_{year}.tif"))

    # Calculate cover types
    woody = ds.GetRasterBand(1).ReadAsArray()
    nonwoody =  ds.GetRasterBand(2).ReadAsArray()
    barren = ds.GetRasterBand(3).ReadAsArray()
    allveg = woody + nonwoody

    # Append the arrays to the corresponding lists for each cover type
    cover_types["woody"].append(woody)
    cover_types["nonwoody"].append(nonwoody)
    cover_types["allveg"].append(allveg)
    cover_types["barren"].append(barren)

# Convert lists to 3D arrays with shape (year, lat, lon)
for cover_type in cover_types:
    cover_types[cover_type] = np.stack(cover_types[cover_type], axis=0)

# Calculate the mean across years for each cover type
mean_woody = np.ma.mean(cover_types["woody"], axis=0)
mean_nonwoody = np.ma.mean(cover_types["nonwoody"], axis=0)
mean_allveg = np.ma.mean(cover_types["allveg"], axis=0)
mean_barren = np.ma.mean(cover_types["barren"], axis=0)

# Calculate the standard deviation across years for each cover type
std_woody = np.ma.std(cover_types["woody"], axis=0)
std_nonwoody = np.ma.std(cover_types["nonwoody"], axis=0)
std_allveg = np.ma.std(cover_types["allveg"], axis=0)
std_barren = np.ma.std(cover_types["barren"], axis=0)


# In[14]:


modis = [std_allveg, std_woody, std_nonwoody,std_barren]


# In[15]:


# Flip the mask for TRENDY data orientation
loaded      = np.load('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Dryland/studyarea.npz')
AI  = np.ma.MaskedArray(loaded['data'], mask=loaded['mask'])


# In[16]:


lon, lat = np.meshgrid(lon, lat)


# In[17]:


def pft_sd_combined_plot(pft_files, pft_types, pft_type_titles, model_list, modis, rap, CB_label='PFT Standard Deviation'):
    # Create a figure with 3 rows (one for each plot) and 7 columns (for the models + MODIS + RAP)
    fig, axs = plt.subplots(nrows=3, ncols=6, figsize=(55, 40),
                            subplot_kw={'projection': ccrs.PlateCarree()})
    model_order = [ 'JULES', 'LPJ GUESS', 'LPJwsl', 'LPX Bern']
    cmap = plt.cm.YlGnBu 
    norm = colors.Normalize(vmin=0, vmax=0.20)

    # Adjust the layout and remove excess whitespace
    plt.subplots_adjust(wspace=0.05, hspace=0.0)
    plt.rc('axes', titlesize=60)
    plt.rc('legend', fontsize=50)
    plt.rc('font', size=50)
    plt.rc('axes', labelsize=50)
    plt.rc('xtick', labelsize=50)
    plt.rc('ytick', labelsize=50)

    for i, pft_type in enumerate(pft_types):
        for j, model in enumerate(model_order):
            idx = i * len(model_order) + j
            ax = axs[i, j]  # Get the corresponding subplot for each PFT and model

            ax.coastlines()
            ax.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=1)
            ax.set_global()
            ax.set_ylim(15, 55)
            ax.set_xlim(-125, -97)
            gl = ax.gridlines(draw_labels=True, xlocs=[-125, -115, -105, -95], ylocs=[15, 25, 35, 45, 55], linestyle='--')
            gl.top_labels = False
            gl.right_labels = False
            if j != 0:
                gl.left_labels = False
            if i != 2:  # x labels on the bottom row
                gl.bottom_labels = False

            # Load the data for the current model and PFT type
            model_index = model_list.index(model)
            data = np.load(pft_files[model_index])
            try:
                pft = data[pft_type]
                pfty = st.resize(pft[0], (360, 720), order=0, preserve_range=True, anti_aliasing=False) if pft is not None else None
                pfty = np.expand_dims(pfty, axis=0) if pfty is not None else None
                for n, x in enumerate(pft[1:]):
                    pfy = st.resize(x, (360, 720), order=0, preserve_range=True, anti_aliasing=False) if x is not None else None
                    pfy = np.expand_dims(pfy, axis=0) if pfy is not None else None
                    pfty = np.concatenate((pfty, pfy), axis=0) if pfty is not None else None

                # Calculate the standard deviation
                sd = np.ma.std(pfty, axis=0) if pfty is not None else None
                s = ax.pcolormesh(lon, lat, get_dryland(AI, np.flip(sd, 0)), cmap=cmap, norm=norm)
                ax.set_ylabel('g C m^-2')
                if i==0:
                    ax.set_title(model, fontsize=60)
            except KeyError:
                pass

        # Add MODIS and RAP plots in the last two columns for each PFT type
        for j, pft_type in enumerate(pft_types):
            ax_modis = axs[j, 4]  
            ax_rap = axs[j, 5] 

            # MODIS plot
            ax_modis.coastlines()
            ax_modis.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=1)
            ax_modis.set_global()
            ax_modis.set_ylim(15, 55)
            ax_modis.set_xlim(-125, -97)
            gl = ax_modis.gridlines(draw_labels=True, xlocs=[-125, -115, -105, -95], ylocs=[15, 25, 35, 45, 55], linestyle='--')
            gl.top_labels = False
            gl.right_labels = False
            gl.left_labels = False
            if j != 2:
                gl.bottom_labels = False

            # Select the appropriate MODIS data for the PFT type (e.g., 'woody_allveg', 'allveg', 'allgrass')
            modis_data = modis[j]  # Assuming `modis` is a dictionary with pft_type keys
            s = ax_modis.pcolormesh(lon, lat, get_dryland(AI, modis_data) / 100, cmap=cmap, norm=norm)
            if j==0:
                ax_modis.set_title('MODIS VCF', fontsize=60)

            # RAP plot
            ax_rap.coastlines()
            ax_rap.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=1)
            ax_rap.set_global()
            ax_rap.set_ylim(15, 55)
            ax_rap.set_xlim(-125, -97)
            gl = ax_rap.gridlines(draw_labels=True, xlocs=[-125, -115, -105, -95], ylocs=[15, 25, 35, 45, 55], linestyle='--')
            gl.top_labels = False
            gl.right_labels = False
            gl.left_labels = False
            if j != 2:
                gl.bottom_labels = False

            # Select the appropriate RAP data for the PFT type (e.g., 'woody_allveg', 'allveg', 'allgrass')
            rap_data = rap[j]  
            #s = ax_rap.pcolormesh(lon, lat, np.ma.masked_where(rap_data == 0, rap_data) / 100, cmap=cmap, norm=norm)
            s = ax_rap.pcolormesh(lon, lat, get_dryland(AI, rap_data) / 100, cmap=cmap, norm=norm)
            
            if j==0:
                ax_rap.set_title('RAP', fontsize=60)
        # Add vertical text labels for each row (left side)
        fig.text(0, 0.8 - i * 0.32, pft_type_titles[i], rotation=90, fontsize=60, va='center', ha='center')
            
    # Add a single colorbar for all plots
    cbar_ax = fig.add_axes([1, 0.17, 0.01, 0.65])  # Position for colorbar
    cb = fig.colorbar(s, cax=cbar_ax, cmap=cmap, norm=norm, extend = 'max', label=CB_label)
    cb.ax.tick_params(labelsize=50)

    plt.tight_layout()
    # Save the plot
    out_dir = '/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Figures/Paper/'
    plt.savefig(out_dir + "f05.png", dpi=300, bbox_inches="tight")
    plt.show()


# In[18]:


pft_types = ['allveg', 'woody_allveg', 'allgrass']
pft_type_titles = ['All Vegetation', 'Woody', 'Grass']
pft_sd_combined_plot(sorted_pft_files, pft_types, pft_type_titles, model_list, modis, rap, CB_label='Standard deviation in % PFT fCover (2001-2016)')


# In[19]:


def pft_mean_plot_2ref(pft_files, pft_type, model_list, modis, rap, CB_label='PFT Standard Deviation'):
    fig = plt.figure(figsize=(45, 55))
    model_order = ['CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 'JSBACH', 'JULES', 'ORCHIDEE', 'VISIT', 'YIBs', 'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'OCN', 'SDGVM']
    ncols = 5
    nrows = 4
    spec = fig.add_gridspec(ncols=ncols, nrows=nrows, wspace=0.05, hspace=0.0)
    plt.rc('axes', titlesize=50)
    plt.rc('legend', fontsize=40)
    plt.rc('font', size=40)
    plt.rc('axes', labelsize=40)
    plt.rc('xtick', labelsize=40)
    plt.rc('ytick', labelsize=40)
    labels = label_generator(case='lowercase letter', start='(', end=')')

    cmap = plt.cm.summer_r
    norm = colors.Normalize(vmin=0, vmax=1)

    for i in range(nrows):
        for j in range(ncols):
            idx = i * ncols + j
            if idx < 15:
                ax = fig.add_subplot(spec[i, j], projection=ccrs.PlateCarree())
                ax.coastlines()
                ax.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=1)
                ax.set_global()
                ax.set_ylim(15, 55)
                ax.set_xlim(-125, -97)
                gl = ax.gridlines(draw_labels=True, xlocs=[-120, -110, -100, -90], ylocs=[15, 25, 35, 45, 55],
                                  linestyle='--')
                gl.top_labels = False
                gl.right_labels = False
                if j != 0:
                    gl.left_labels = False
                if i != nrows - 1:
                    gl.bottom_labels = False
                if i == nrows - 2 and j>1:
                    gl.bottom_labels = True
                ax.text(-125, 56, '%s' % (next(labels)), fontsize=50)
                ax.set_title(model_order[idx], fontsize=50)

                # Check if model is in the model_list
                if model_order[idx] in model_list:
                    model_index = model_list.index(model_order[idx])
                    data = np.load(pft_files[model_index])
                    try:
                        pft = data[pft_type]
                        pfty = st.resize(pft[0], (360, 720), order=0, preserve_range=True, anti_aliasing=False) if pft is not None else None
                        pfty = np.expand_dims(pfty, axis=0) if pfty is not None else None  # Adding pft dimension at position 0 
                        for n, x in enumerate(pft[1:]):
                            pfy = st.resize(x, (360, 720), order=0, preserve_range=True, anti_aliasing=False) if x is not None else None
                            pfy = np.expand_dims(pfy, axis=0) if pfy is not None else None  # Adding pft dimension at position 0
                            pfty = np.concatenate((pfty, pfy), axis=0) if pfty is not None else None

                        mean = np.ma.mean(pfty, axis=0) if pfty is not None else None
                        s = ax.pcolormesh(lon, lat, get_dryland(AI, np.flip(mean, 0)), cmap=cmap, norm=norm)
                        ax.set_ylabel('g C m^-2')
                    except KeyError:
                        pass
                else:
                    # Turn off the subplot if model is not found
                    ax.axis('off')

            if idx == 15:
                ax = fig.add_subplot(spec[i, j], projection=ccrs.PlateCarree())
                ax.coastlines()
                ax.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=1)
                ax.set_global()
                ax.set_ylim(15, 55)
                ax.set_xlim(-125, -97)
                gl = ax.gridlines(draw_labels=True, xlocs=[-120, -110, -100, -90], ylocs=[15, 25, 35, 45, 55], linestyle='--')
                gl.top_labels = False
                gl.right_labels = False
                if j != 0:
                    gl.left_labels = False
                if i != nrows - 1:
                    gl.bottom_labels = False
                
                s = ax.pcolormesh(lon, lat, get_dryland(AI, modis) / 100, cmap=cmap, norm=norm)
                plt.ylabel('g C m^-2')
                ax.text(-125, 56, '%s' % (next(labels)), fontsize=50)
                ax.set_title('MODIS VCF', fontsize=50)

            if idx == 16:
                ax = fig.add_subplot(spec[i, j], projection=ccrs.PlateCarree())
                ax.coastlines()
                ax.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=1)
                ax.set_global()
                ax.set_ylim(15, 55)
                ax.set_xlim(-125, -97)
                gl = ax.gridlines(draw_labels=True, xlocs=[-120, -110, -100, -90], ylocs=[15, 25, 35, 45, 55], linestyle='--')
                gl.top_labels = False
                gl.right_labels = False
                if j != 0:
                    gl.left_labels = False
                if i != nrows - 1:
                    gl.bottom_labels = False
                
                s = ax.pcolormesh(lon, lat, get_dryland(AI, rap) / 100, cmap=cmap, norm=norm)
                plt.ylabel('g C m^-2')
                ax.text(-125, 56, '%s' % (next(labels)), fontsize=50)
                ax.set_title('RAP', fontsize=50)

    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.22, 0.01, 0.55])
    cb = fig.colorbar(s, cax=cbar_ax, cmap=cmap, norm=norm, label=CB_label)
    cb.ax.tick_params(labelsize=30)

    plt.tight_layout()
    plt.show()


# In[20]:


pft_mean_plot_2ref(sorted_pft_files,'allveg', model_list,mean_allveg, rap_mean_allveg, CB_label='Mean All Vegetation (Total PFT, 2001-2016)')
pft_mean_plot_2ref(sorted_pft_files,'woody_allveg', model_list,mean_woody, rap_mean_woody, CB_label='Mean Woody (PFT, 2001-2016)')
pft_mean_plot_2ref(sorted_pft_files,'barren', model_list,mean_barren, rap_mean_barren, CB_label='Mean Barren (PFT, 2001-2016)')


# In[35]:


def pft_mean_plot_1ref(pft_files, pft_type, model_list, modis, CB_label='PFT Standard Deviation'):
    fig = plt.figure(figsize=(45, 55))
    model_order = ['CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 'JSBACH', 'JULES', 'ORCHIDEE', 'VISIT', 'YIBs', 'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'OCN', 'SDGVM']
    ncols = 5
    nrows = 4
    spec = fig.add_gridspec(ncols=ncols, nrows=nrows, wspace=0.05, hspace=0.0)
    plt.rc('axes', titlesize=50)
    plt.rc('legend', fontsize=40)
    plt.rc('font', size=40)
    plt.rc('axes', labelsize=40)
    plt.rc('xtick', labelsize=40)
    plt.rc('ytick', labelsize=40)
    labels = label_generator(case='lowercase letter', start='(', end=')')

    cmap = plt.cm.summer_r
    norm = colors.Normalize(vmin=0, vmax=1)

    for i in range(nrows):
        for j in range(ncols):
            idx = i * ncols + j
            if idx < 15:
                ax = fig.add_subplot(spec[i, j], projection=ccrs.PlateCarree())
                ax.coastlines()
                ax.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=1)
                ax.set_global()
                ax.set_ylim(15, 55)
                ax.set_xlim(-125, -97)
                gl = ax.gridlines(draw_labels=True, xlocs=[-120, -110, -100, -90], ylocs=[15, 25, 35, 45, 55],
                                  linestyle='--')
                gl.top_labels = False
                gl.right_labels = False
                if j != 0:
                    gl.left_labels = False
                if i != nrows - 1:
                    gl.bottom_labels = False
                if i == nrows - 2 and j>0:
                    gl.bottom_labels = True
          
                ax.text(-125, 56, '%s' % (next(labels)), fontsize=50)
                ax.set_title(model_order[idx], fontsize=50)

                # Check if model is in the model_list
                if model_order[idx] in model_list:
                    model_index = model_list.index(model_order[idx])
                    data = np.load(pft_files[model_index])
                    try:
                        pft = data[pft_type]
                        pfty = st.resize(pft[0], (360, 720), order=0, preserve_range=True, anti_aliasing=False) if pft is not None else None
                        pfty = np.expand_dims(pfty, axis=0) if pfty is not None else None  # Adding pft dimension at position 0 
                        for n, x in enumerate(pft[1:]):
                            pfy = st.resize(x, (360, 720), order=0, preserve_range=True, anti_aliasing=False) if x is not None else None
                            pfy = np.expand_dims(pfy, axis=0) if pfy is not None else None  # Adding pft dimension at position 0
                            pfty = np.concatenate((pfty, pfy), axis=0) if pfty is not None else None

                        mean = np.ma.mean(pfty, axis=0) if pfty is not None else None
                        s = ax.pcolormesh(lon, lat, get_dryland(AI, np.flip(mean, 0)), cmap=cmap, norm=norm)
                        ax.set_ylabel('g C m^-2')
                    except KeyError:
                        pass
                else:
                    # Turn off the subplot if model is not found
                    ax.axis('off')

            if idx == 15:
                ax = fig.add_subplot(spec[i, j], projection=ccrs.PlateCarree())
                ax.coastlines()
                ax.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=1)
                ax.set_global()
                ax.set_ylim(15, 55)
                ax.set_xlim(-125, -97)
                gl = ax.gridlines(draw_labels=True, xlocs=[-120, -110, -100, -90], ylocs=[15, 25, 35, 45, 55], linestyle='--')
                gl.top_labels = False
                gl.right_labels = False
                if j != 0:
                    gl.left_labels = False
                if i != nrows - 1:
                    gl.bottom_labels = False
                
                s = ax.pcolormesh(lon, lat, get_dryland(AI, modis) / 100, cmap=cmap, norm=norm)
                plt.ylabel('g C m^-2')
                ax.text(-125, 56, '%s' % (next(labels)), fontsize=50)
                ax.set_title('MODIS VCF', fontsize=50)

    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.22, 0.01, 0.55])
    cb = fig.colorbar(s, cax=cbar_ax, cmap=cmap, norm=norm, label=CB_label)
    cb.ax.tick_params(labelsize=30)

    plt.tight_layout()
    plt.show()

pft_mean_plot_1ref(sorted_pft_files,'nonwoody_allveg', model_list,mean_nonwoody, CB_label='Mean Non-woody (PFT, 2001-2016)')


# In[38]:


def pft_mean_plot_1ref(pft_files, pft_type, model_list, rap, CB_label='PFT Standard Deviation'):
    fig = plt.figure(figsize=(45, 55))
    model_order = ['CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 'JSBACH', 'JULES', 'ORCHIDEE', 'VISIT', 'YIBs', 'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'OCN', 'SDGVM']
    ncols = 5
    nrows = 4
    spec = fig.add_gridspec(ncols=ncols, nrows=nrows, wspace=0.05, hspace=0.0)
    plt.rc('axes', titlesize=50)
    plt.rc('legend', fontsize=40)
    plt.rc('font', size=40)
    plt.rc('axes', labelsize=40)
    plt.rc('xtick', labelsize=40)
    plt.rc('ytick', labelsize=40)
    labels = label_generator(case='lowercase letter', start='(', end=')')

    cmap = plt.cm.summer_r
    norm = colors.Normalize(vmin=0, vmax=1)

    for i in range(nrows):
        for j in range(ncols):
            idx = i * ncols + j
            if idx < 15:
                ax = fig.add_subplot(spec[i, j], projection=ccrs.PlateCarree())
                ax.coastlines()
                ax.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=1)
                ax.set_global()
                ax.set_ylim(15, 55)
                ax.set_xlim(-125, -97)
                gl = ax.gridlines(draw_labels=True, xlocs=[-120, -110, -100, -90], ylocs=[15, 25, 35, 45, 55],
                                  linestyle='--')
                gl.top_labels = False
                gl.right_labels = False
                if j != 0:
                    gl.left_labels = False
                if i != nrows - 1:
                    gl.bottom_labels = False
                if i == nrows - 2 and j>0:
                    gl.bottom_labels = True
          
                ax.text(-125, 56, '%s' % (next(labels)), fontsize=50)
                ax.set_title(model_order[idx], fontsize=50)

                # Check if model is in the model_list
                if model_order[idx] in model_list:
                    model_index = model_list.index(model_order[idx])
                    data = np.load(pft_files[model_index])
                    try:
                        pft = data[pft_type]
                        pfty = st.resize(pft[0], (360, 720), order=0, preserve_range=True, anti_aliasing=False) if pft is not None else None
                        pfty = np.expand_dims(pfty, axis=0) if pfty is not None else None  # Adding pft dimension at position 0 
                        for n, x in enumerate(pft[1:]):
                            pfy = st.resize(x, (360, 720), order=0, preserve_range=True, anti_aliasing=False) if x is not None else None
                            pfy = np.expand_dims(pfy, axis=0) if pfy is not None else None  # Adding pft dimension at position 0
                            pfty = np.concatenate((pfty, pfy), axis=0) if pfty is not None else None

                        mean = np.ma.mean(pfty, axis=0) if pfty is not None else None
                        s = ax.pcolormesh(lon, lat, get_dryland(AI, np.flip(mean, 0)), cmap=cmap, norm=norm)
                        ax.set_ylabel('g C m^-2')
                    except KeyError:
                        pass
                else:
                    # Turn off the subplot if model is not found
                    ax.axis('off')

            if idx == 15:
                ax = fig.add_subplot(spec[i, j], projection=ccrs.PlateCarree())
                ax.coastlines()
                ax.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=1)
                ax.set_global()
                ax.set_ylim(15, 55)
                ax.set_xlim(-125, -97)
                gl = ax.gridlines(draw_labels=True, xlocs=[-120, -110, -100, -90], ylocs=[15, 25, 35, 45, 55], linestyle='--')
                gl.top_labels = False
                gl.right_labels = False
                if j != 0:
                    gl.left_labels = False
                if i != nrows - 1:
                    gl.bottom_labels = False
                
                s = ax.pcolormesh(lon, lat, get_dryland(AI, rap) / 100, cmap=cmap, norm=norm)
                plt.ylabel('g C m^-2')
                ax.text(-125, 56, '%s' % (next(labels)), fontsize=50)
                ax.set_title('RAP', fontsize=50)

    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.22, 0.01, 0.55])
    cb = fig.colorbar(s, cax=cbar_ax, cmap=cmap, norm=norm, label=CB_label)
    cb.ax.tick_params(labelsize=30)

    plt.tight_layout()
    plt.show()

pft_mean_plot_1ref(sorted_pft_files,'allgrass', model_list, rap_mean_nonwoody, CB_label='Mean Grass (PFT, 2001-2016)')


# In[23]:


def pft_mean_plot(pft_files, pft_type, model_list, CB_label='PFT mean'):
    fig = plt.figure(figsize=(45, 45))
    model_order = ['CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 'JSBACH', 'JULES', 'ORCHIDEE', 'VISIT', 'YIBs', 'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'OCN', 'SDGVM']
    ncols = 5
    nrows = 3
    spec = fig.add_gridspec(ncols=ncols, nrows=nrows, wspace=0.05, hspace=0.0)
    plt.rc('axes', titlesize=50)
    plt.rc('legend', fontsize=40)
    plt.rc('font', size=40)
    plt.rc('axes', labelsize=40)
    plt.rc('xtick', labelsize=40)
    plt.rc('ytick', labelsize=40)
    labels = label_generator(case='lowercase letter', start='(', end=')')

    cmap = plt.cm.summer_r
    norm = colors.Normalize(vmin=0, vmax=1)

    for i in range(nrows):
        for j in range(ncols):
            idx = i * ncols + j
            if idx < 15:
                ax = fig.add_subplot(spec[i, j], projection=ccrs.PlateCarree())
                ax.coastlines()
                ax.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=1)
                ax.set_global()
                ax.set_ylim(15, 55)
                ax.set_xlim(-125, -97)
                gl = ax.gridlines(draw_labels=True, xlocs=[-120, -110, -100, -90], ylocs=[15, 25, 35, 45, 55],
                                  linestyle='--')
                gl.top_labels = False
                gl.right_labels = False
                if j != 0:
                    gl.left_labels = False
                if i != nrows - 1:
                    gl.bottom_labels = False
                ax.text(-125, 56, '%s' % (next(labels)), fontsize=50)
                ax.set_title(model_order[idx], fontsize=50)

                # Check if model is in the model_list
                if model_order[idx] in model_list:
                    model_index = model_list.index(model_order[idx])
                    data = np.load(pft_files[model_index], allow_pickle=True)  # allow_pickle=True to handle object arrays
                    
                    try:
                        pft = data.get(pft_type, None)
                        # Check if pft is a valid, iterable array with dimensions
                        if pft is None or not hasattr(pft, '__iter__') or pft.ndim == 0:
                            continue  # Skip this iteration if pft_type is not valid

                        # Resize and handle only non-None layers in pft
                        pfty = np.array([
                            st.resize(layer, (360, 720), order=0, preserve_range=True, anti_aliasing=False)
                            for layer in pft if layer is not None
                        ])
                        
                        if pfty.size > 0:
                            mean = np.ma.mean(pfty, axis=0)
                            s = ax.pcolormesh(lon, lat, get_dryland(AI, np.flip(mean, 0)), cmap=cmap, norm=norm)
                            ax.set_ylabel('g C m^-2')

                    except KeyError:
                        pass
                else:
                    # Turn off the subplot if model is not found
                    ax.axis('off')

    # Add colorbar
    cbar_ax = fig.add_axes([0.92, 0.22, 0.01, 0.55])
    cb = fig.colorbar(s, cax=cbar_ax, cmap=cmap, norm=norm, label=CB_label)
    cb.ax.tick_params(labelsize=30)

    plt.tight_layout()
    plt.show()


# In[24]:


pft_mean_plot(sorted_pft_files,'c3grass' ,model_list, CB_label='Mean C3 Grass (PFT, 2001-2016)')
pft_mean_plot(sorted_pft_files,'c4grass' ,model_list, CB_label='Mean C4 Grass (PFT, 2001-2016)')
pft_mean_plot(sorted_pft_files,'allcrop' ,model_list, CB_label='Mean Crop (PFT, 2001-2016)')


# In[ ]:




