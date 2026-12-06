#!/usr/bin/env python
# coding: utf-8

# In[1]:


import sys, os
print(sys.executable)
import netCDF4 as nc
import random, glob, math, cartopy
from osgeo import gdal
import datetime, calendar, string, re
import numpy as np
import pandas as pd
import seaborn as sns
from numpy import zeros, newaxis 
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import colors
from scipy.stats import pearsonr
import matplotlib.colors as mcolors
import warnings
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.stats import linregress
import matplotlib.image as mpimg
import matplotlib.gridspec as gridspec
import statsmodels.formula.api as smf
from matplotlib.patches import Rectangle
import skimage.transform as st
from scipy.ndimage import zoom
from scipy import stats, signal


# In[2]:


#from daily mean monthly to get daily mean annual  
def ann_mean(data,nyears,nlat,nlon):
    years = np.linspace(2001, 2016, nyears)
    ann_mean = np.zeros((nyears,nlat,nlon))
    ann_mean = np.ma.masked_values (ann_mean,0)
    for ny, yy in enumerate(years):       
        ann_mean[ny,:,:] = np.ma.mean(data[ny*12:ny*12+12, :, :], axis=0)
    return ann_mean #daily gpp


# In[3]:


#from daily mean monthly to get annual  
def ann_sum(data,nyears,days,nlat,nlon):
    years = np.linspace(2001, 2016, nyears)
    ann_sum = np.zeros((nyears,nlat,nlon))
    ann_sum = np.ma.masked_values (ann_sum,0)
    for ny, yy in enumerate(years):
        dt =data[ny*12:ny*12+12, :, :]
        for x in range(12):
            dt[x,:,:] = dt[x,:,:]*days[x]
        ann_sum[ny,:,:] = np.ma.sum(dt, axis=0)
    return ann_sum #annual gpp


# In[4]:


# function to create masked array
def masking(ar1, ar2):
    res_mask = np.ma.getmask(ar2)
    masked = np.ma.masked_array(ar1, mask=res_mask)
    return masked


# In[5]:


#functions to get regions 
def North_America (lat,lon,dt):
    m1 = np.ma.masked_where(lon<-125, dt )
    m2 = np.ma.masked_where(lon>-93, m1 )
    m3= np.ma.masked_where(lat<-53, m2 )
    m4= np.ma.masked_where(lat>-15, m3 )
    return m4


# In[6]:


def get_extent(fn):
    "'returns min_x, max_y, max_x, min_y'"
    ds = gdal.Open(fn)
    gt = ds.GetGeoTransform()
    return (gt[0], gt[3], gt[0]+gt[1]*ds.RasterXSize, gt[3]+gt[5]*ds.RasterYSize)


# In[7]:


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


# In[8]:


def coord_to_gridcell(lat, lon, ul_lat=90., ul_lon=-180., grid_resolution=0.5):
		"""
		Takes a lat and lon coordinate and finds the right grid cell depending on the resolution
		Output row, column and grid cell number
		NOTE: assumes lat and lon in top lefthand corner (ACTUAL TOP LEFTHAND CORNER, **NOT** MIDDLE OF THE CELL, SO CHECK YOUR FORCING), and zero base.
		"""

		if type(grid_resolution) == float: grid_resolution = np.array([grid_resolution, grid_resolution])

		row = np.floor( (ul_lat - lat) / grid_resolution[0] )
		col = np.floor( (lon - ul_lon ) / grid_resolution[1] )
		nlon = 360 / grid_resolution[1]
		grid_cell = nlon * row + col
		print(lat,lon)

		return int(row), int(col), int(grid_cell)


# In[9]:


#getting dryland data
def get_dryland(AI,data):
    m1 = np.ma.masked_where(AI>0.5, data)
    m2 = np.ma.masked_where(AI<0.05, m1 )
    #masking out cold dryland
    #m3 = np.ma.masked_where(lat<-55, m2 )
    #dryland = np.ma.masked_where(lat>55, m3)
    return m2


# In[10]:


#getting dryland Aridity index 
dryland_files = glob.glob('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Dryland/Global-AI_ET0_v3_annual/*.tif')
file = gdal.Open(dryland_files[0]) #AI file
data = file.ReadAsArray()
#getting the extent of 1st file in the file list 
min_x, max_y, max_x, min_y = get_extent(dryland_files[0])
gt = file.GetGeoTransform()
rows = math.ceil((max_y-min_y)/-gt[5])
columns = math.ceil((max_x-min_x)/gt[1])
#down scaleing AI
AI =np.zeros((360, 720))
for x in range(360):
    for y in range(720):
        Y=data[x*60:x*60+60,y*60:y*60+60]
        ai = np.ma.mean (Y)
        AI[x,y]=ai
#applying scale factor
scl_AI = AI/10000


# In[11]:


#read DryFlux
# Function to extract year and month from filename
def get_date_from_filename(filename):
    # Extract the date part (e.g., "2001May2001" or "2000Nov2000")
    match = re.search(r'DF_X(\d{4}[A-Za-z]+\d{4})\.tif', filename)
    if not match:
        return (0, 0)  # Default for files that don't match
    
    date_str = match.group(1)
    # Extract the first year (2001 in "2001May2001")
    year = int(date_str[:4])
    # Extract the month name (May in "2001May2001")
    month_str = re.search(r'\d{4}([A-Za-z]+)\d{4}', date_str).group(1)
    
    # Convert month name to number (1-12)
    month_dict = {
        'Jan': 1, 'Feb': 2, 'Mar': 3, 'Apr': 4, 'May': 5, 'Jun': 6,
        'Jul': 7, 'Aug': 8, 'Sep': 9, 'Oct': 10, 'Nov': 11, 'Dec': 12
    }
    month = month_dict.get(month_str, 0)
    
    return (year, month)

# Get all files and sort them by year and month
DryFlux_files = glob.glob('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/DryFlux/*.tif')

# Sort files by year and month
DryFlux_files_sorted = sorted(DryFlux_files, key=lambda x: get_date_from_filename(x))

# Filter files to only include years 2001-2016
DryFlux_files_filtered = [f for f in DryFlux_files_sorted if 2001 <= get_date_from_filename(f)[0] <= 2016]

# Now process the files in order
# Read first file 
if DryFlux_files_filtered:
    first_file = DryFlux_files_filtered[0]
    first_year = get_date_from_filename(first_file)[0]
    
    # If the first year is 2000 skip to 2001
    if first_year == 2000:
        start_index = 12 - get_date_from_filename(first_file)[1]  # Skip remaining months of 2000
        DryFlux_files_filtered = DryFlux_files_filtered[start_index:]
    
    # Process the files
    if DryFlux_files_filtered:
        ds = gdal.Open(DryFlux_files_filtered[0])
        Dryflux_GPP = ds.ReadAsArray()
        Dryflux_GPP = Dryflux_GPP[np.newaxis, :, :]

        # Combine all dryflux data
        for x in DryFlux_files_filtered[1:]: 
            ds = gdal.Open(x)
            dt = ds.ReadAsArray()
            dt = dt[np.newaxis, :, :]
            Dryflux_GPP = np.concatenate((Dryflux_GPP, dt), axis=0)
        
        Dryflux_GPP = np.ma.masked_values(Dryflux_GPP, np.min(Dryflux_GPP))

        # Getting dryflux annual sum
        nyears = int(Dryflux_GPP.shape[0]/12)
        years = np.linspace(2001, 2016, nyears)
        nlat = Dryflux_GPP.shape[1]
        nlon = Dryflux_GPP.shape[2] 
        days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]) 
        
        # annual sum
        Dryflux = ann_sum(Dryflux_GPP, nyears, days, nlat, nlon)
        
        # Convert to kg C 
        Dryflux = Dryflux/1000


# In[12]:


#getting trendy gpp
#  model order
gpp_source_order = ['CABLE-POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA-CTRIP', 
                   'JSBACH', 'JULES', 'LPJ-GUESS', 'LPJwsl', 'LPX-Bern', 
                   'OCN', 'ORCHIDEE', 'SDGVM', 'VISIT', 'YIBs']

# Get all files
TRENDY_gpp_files = glob.glob('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Trendy/V11/yearlyMean/*1979-2021_yearlymean_XYT.nc')

# Create a function to extract model name from filename
def get_model_name(filename):
    # Extract the part between 'fco2_' and '-S3'
    start = filename.find('fco2_') + 5
    end = filename.find('-S3')
    return filename[start:end]

# Sort files according to gpp_source_order
TRENDY_gpp_files_sorted = sorted(TRENDY_gpp_files, 
                                key=lambda x: gpp_source_order.index(get_model_name(x)))

# Verify the order
for file in TRENDY_gpp_files_sorted:
    print(file)

# Process the files in order
# Read first file
data = nc.Dataset(TRENDY_gpp_files_sorted[0], 'r')
gpp_data = data.variables['gpp'][:]
gpp_data = np.flip(gpp_data, 1)
dt = gpp_data[((2001-1979)*1):((2017-1979)*1), :, :]
# hourly mean annual gpp to annual gpp
TRENDY_gpp = dt * 24 * 365
TRENDY = TRENDY_gpp[np.newaxis, :, :, :]

# Combine all TRENDY_gpp data
for x in TRENDY_gpp_files_sorted[1:]: 
    data = nc.Dataset(x, 'r')
    gpp_data = data.variables['gpp'][:]
    gpp_data = np.flip(gpp_data, 1)
    dt = gpp_data[((2001-1979)*1):((2017-1979)*1), :, :]
    dt = dt * 24 * 365  # hourly mean annual gpp to annual gpp
    dt = dt[np.newaxis, :, :, :]
    TRENDY = np.concatenate((TRENDY, dt), axis=0)

print(TRENDY.shape)
TRENDY = np.ma.masked_values(TRENDY, 2.19e+37)
TRENDY = np.ma.masked_values(TRENDY, 1e+34)
TRENDY = np.ma.masked_values(TRENDY, 1.4600001e+37)
print(np.ma.min(TRENDY), np.ma.max(TRENDY))
print(TRENDY.shape)


# In[13]:


#crop mask and gpp data list 
mask_list = [ 'CLASSIC', 'CLM5','IBIS', 'ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPX Bern', 'OCN', 'ORCHIDEE', 'SDGVM', 'VISIT','YIBs']
gpp_source = ['CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'OCN', 'ORCHIDEE', 'SDGVM', 'VISIT', 'YIBs']


# In[14]:


#getting lat lon
TRENDY_gpp_file = TRENDY_gpp_files[0]
file= nc.Dataset(TRENDY_gpp_file,'r')
var_names=file.variables.keys() 
print(var_names)
dim_names=file.dimensions.keys()
print(dim_names)
lat = file.variables['latitude'][:]
lon = file.variables['longitude'][:]
lon, lat = np.meshgrid(lon, lat)


# In[15]:


#getting the cropmask files
crop_mask_files =glob.glob('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Trendy/V11/PFT/TRENDY-v11_cropMasked/mod_masks/*')
for x  in crop_mask_files: 
    print(x)


# In[16]:


# Initialize list to store masks
all_masks = []

# Loop through each model in gpp_source
for mod in gpp_source:
    if mod in mask_list:  # Check if the model has a mask
        mask_index = mask_list.index(mod)
        mask = np.load(crop_mask_files[mask_index])['mask']
        
        # Resize mask to (360, 720) if needed (nearest-neighbor interpolation)
        if mask.shape != (360, 720):
            zoom_factors = (360 / mask.shape[0], 720 / mask.shape[1])
            mask = zoom(mask, zoom_factors, order=0)  # order=0 for nearest-neighbor
        
        all_masks.append(mask)

# Create common_mask (True where ANY model's mask is True)
if all_masks:
    common_mask = np.any(np.stack(all_masks, axis=0), axis=0)
else:
    common_mask = np.zeros((360, 720), dtype=bool)  # No masking if no masks exist


# In[17]:


# Flip the mask for TRENDY data orientation
common_mask_flipped = np.flip(common_mask, axis=0)

# Apply the common mask to all models and years
for idx in range(len(gpp_source)):  # Loop over all models
    for nyear in range(TRENDY.shape[1]):  # Loop over all years
        TRENDY[idx, nyear, :, :] = np.ma.masked_where(
            common_mask_flipped, 
            TRENDY[idx, nyear, :, :]  
        )


# In[18]:


#get north american drynad 
#get AI data in north America
AI_N = North_America (lat,lon,scl_AI)
AI = get_dryland(scl_AI, AI_N)


# In[19]:


#Getting dryland (arid and semi-arid regions)
dryland = get_dryland(scl_AI,scl_AI)
#dryland = masking(dryland, region_mask)


# In[20]:


# applying mask to keep common pixels of dryflux, trendy, and AI data
dryflux = masking(Dryflux, np.ma.mean(TRENDY,axis=0))
for nmod in np.arange(np.shape(TRENDY)[0]):
    TRENDY[nmod,:,:,:] = masking(TRENDY[nmod,:,:,:], dryflux)
dryflux_mean_gpp = np.ma.mean(dryflux, axis=0)
AI = masking(AI, dryflux_mean_gpp)


# In[21]:


# getting north american dryland dryflux gpp
for nyear in np.arange(np.shape(dryflux)[0]):
    dryflux[nyear] = get_dryland(AI,dryflux[nyear])
# getting north american dryland trendy gpp
for nmod in np.arange(np.shape(TRENDY)[0]):
    for nyear in np.arange(np.shape(TRENDY)[1]):
        TRENDY[nmod,nyear,:,:] = get_dryland(AI,TRENDY[nmod,nyear,:,:])
print(TRENDY.shape)


# In[22]:


# getting trendy mean gpp
trendy_mean_gpp = np.ma.mean(TRENDY, axis=1)
dryflux_mean_gpp = np.ma.mean(dryflux, axis=0)


# In[23]:


#getting standard deviation
dry_sd =np.ma.std(dryflux, axis=0)
trendy_sd = np.ma.std(TRENDY, axis=1)


# In[24]:


test_mask = np.ma.array(trendy_mean_gpp).mask
#getting  linregress
slope =np.empty_like(trendy_mean_gpp)
intercept =np.empty_like(trendy_mean_gpp)
r =np.empty_like(trendy_mean_gpp)
p =np.empty_like(trendy_mean_gpp)
se =np.empty_like(trendy_mean_gpp)
for nmod in np.arange(np.shape(TRENDY)[0]):
    for nlat in np.arange(np.shape(dryflux)[1]):
        for nlon in np.arange(np.shape(dryflux)[2]):
            if test_mask[nmod,nlat,nlon] == False:
                slope[nmod,nlat,nlon], intercept[nmod,nlat,nlon], r[nmod,nlat,nlon], p[nmod,nlat,nlon], se[nmod,nlat,nlon] = linregress( masking(dryflux, TRENDY[nmod])[:, nlat, nlon] ,  TRENDY[nmod, :, nlat, nlon])


# In[25]:


r2 = r*r


# In[26]:


# Define the order to plot the GPP sources
gpp_source = [
    'CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 
    'JSBACH', 'JULES', 'LPJ GUESS', 'LPJwsl', 'LPX Bern',
    'OCN', 'ORCHIDEE', 'SDGVM', 'VISIT', 'YIBs']
gpp_source_order = ['CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 'JSBACH', 
                    'JULES', 'ORCHIDEE', 'VISIT', 'YIBs', 'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'OCN', 'SDGVM']
valid_source = ['CLASSIC', 'CLM5','JULES', 'ORCHIDEE',  'JSBACH',  'ISBA CTRIP','CABLE POP',
                'YIBs', 'IBIS', 'VISIT','SDGVM', 'LPJ GUESS', 'LPX Bern', 'OCN','LPJwsl']


# Create a mapping from GPP source to its index
gpp_source_mapping = {source: i for i, source in enumerate(gpp_source)}


# In[27]:


area = np.loadtxt('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Area/orch05_grid_area.dat')
dry_area = get_dryland(AI,area)


# In[28]:


# area weighted totals
trendy_ts = np.nansum(TRENDY * dry_area, axis=(2,3)) / 1e12
dryflux_ts = np.nansum(dryflux * dry_area, axis=(1,2)) / 1e12

# TRENDY ensemble mean
trendy_mean_ts = np.nanmean(trendy_ts, axis=0)

n_years = trendy_ts.shape[1]
years = np.arange(n_years)  # replace if real years known


# In[29]:


#detrending 

# time variable 
years = np.arange(2001, 2001 + trendy_ts.shape[1])

# detrended time series
trendy_ts_detrended = signal.detrend(trendy_ts)
dryflux_ts_detrended = signal.detrend(dryflux_ts)

# ensemble mean (after detrending)
trendy_mean_ts_detrended = np.nanmean(trendy_ts_detrended, axis=0)

results = []

for i, model in enumerate(gpp_source):
    r, p = pearsonr(trendy_ts_detrended[i], dryflux_ts_detrended)
    
    results.append({
        "Model": model,
        "Correlation (r)": r,
        "p-value": p
    })

gpp_allsource_order = [
    'CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 
    'JSBACH', 'JULES', 'ORCHIDEE', 'VISIT', 'YIBs', 
    'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'OCN', 'SDGVM', 'DryFlux', 'TRENDY mean'
]
# Add TRENDY mean
r_mean, p_mean = pearsonr(trendy_mean_ts_detrended, dryflux_ts_detrended)

results.append({
    "Model": "TRENDY mean",
    "Correlation (r)": r_mean,
    "p-value": p_mean
})

# Add DryFlux (self-correlation = 1)
results.append({
    "Model": "DryFlux",
    "Correlation (r)": 1.0,
    "p-value": 0.0
})

df_corr = pd.DataFrame(results)

df_corr["Model"] = pd.Categorical(
    df_corr["Model"],
    categories=gpp_allsource_order,
    ordered=True
)

df_corr = df_corr.sort_values("Model")
print(df_corr.round(3))


# In[30]:


# ---- Define years  ----
years = np.arange(2001, 2001 + trendy_ts.shape[1])

# ---- Compute anomalies for panel b ----
# use detrended instead of mean anomaly
trendy_ts_anom = trendy_ts_detrended
dryflux_ts_anom = dryflux_ts_detrended
trendy_mean_ts_anom = trendy_mean_ts_detrended

# ---- Panel c: Standard deviation (temporal variability) ----
trendyts_sd = np.nanstd(trendy_ts_detrended, axis=1)   # (15 models,)
dryfluxts_sd = np.nanstd(dryflux_ts_detrended)
trendy_meants_sd = np.nanstd(trendy_mean_ts_detrended)

# ---- Three-panel figure ----
fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12), sharex=False)
colors = sns.color_palette("copper_r", 10) + sns.color_palette("Blues", 5)
model_colors = dict(zip(gpp_allsource_order[:-2], colors))
model_colors['DryFlux'] = 'black'
model_colors['TRENDY mean'] = 'grey'

style = ['-.', '--', ':', '--', '-.', ':', '-.', '--', ':', '--', 
          '-', '--', ':', '-.', '-', 'solid', 'solid']
# ========================
# Panel a: GPP time series
# ========================
for i, model in enumerate(gpp_source):
    ax1.plot(
        years,
        trendy_ts[i],
        linestyle=style[gpp_allsource_order.index(model)],
        color=model_colors[model],
        linewidth=2
    )

ax1.plot(years, trendy_mean_ts,
         color=model_colors['TRENDY mean'],
         linestyle=style[gpp_allsource_order.index('TRENDY mean')],
         linewidth=4)

ax1.plot(years, dryflux_ts,
         color=model_colors['DryFlux'],
         linestyle=style[gpp_allsource_order.index('DryFlux')],
         linewidth=4)

ax1.set_ylabel("GPP (PgC)", fontsize=16)
ax1.set_title("a)", fontsize=18, loc='left', y=0.9)
ax1.tick_params(axis='both', labelsize=14)

# ========================
# Panel b: anomalies (IAV)
# ========================
for i, model in enumerate(gpp_source):
    ax2.plot(
        years,
        trendy_ts_anom[i],
        linestyle=style[gpp_allsource_order.index(model)],
        color=model_colors[model],
        linewidth=2
    )

ax2.plot(years, trendy_mean_ts_anom,
         color=model_colors['TRENDY mean'],
         linestyle=style[gpp_allsource_order.index('TRENDY mean')],
         linewidth=4)

ax2.plot(years, dryflux_ts_anom,
         color=model_colors['DryFlux'],
         linestyle=style[gpp_allsource_order.index('DryFlux')],
         linewidth=4)

ax2.set_ylabel("GPP anomaly (PgC)", fontsize=16)
ax2.set_title("b)", fontsize=18, loc='left', y=0.9)
ax2.tick_params(axis='both', labelsize=14)

# ========================
# Panel c: SD bar plot
# ========================

sd_dict = {model: sd for model, sd in zip(gpp_source, trendyts_sd)}

# Add DryFlux and TRENDY mean
sd_dict['DryFlux'] = dryfluxts_sd
sd_dict['TRENDY mean'] = trendy_meants_sd
sd_full_ordered = [sd_dict[m] for m in gpp_allsource_order]

ax3.bar(
    gpp_allsource_order,
    sd_full_ordered,
    color=[model_colors[m] for m in gpp_allsource_order]
)

# Add horizontal dashed line for DryFlux
ax3.axhline(dryfluxts_sd, color=model_colors['DryFlux'], linestyle='--', linewidth=2, label='DryFlux SD')

ax3.set_ylabel("SD of GPP (PgC yr$^{-1}$)", fontsize=16)
ax3.set_title("c)", fontsize=18, loc='left', y=0.9)
ax3.tick_params(axis='both', labelsize=12)
ax3.set_xticklabels(gpp_allsource_order, rotation=45, ha='right')

# ========================
# Legend (unchanged)
# ========================
handles = []
labels = []
for model in gpp_allsource_order:
    handles.append(
        plt.Line2D(
            [],
            [],
            color=model_colors[model],
            linestyle=style[gpp_allsource_order.index(model)],
            linewidth=4 if model in ['DryFlux','TRENDY mean'] else 2
        )
    )
    labels.append(model)

fig.legend(handles, labels, bbox_to_anchor=(1.02,0.5),
           loc="center left", fontsize=16, frameon=False)

plt.tight_layout(rect=[0, 0, 1, 1])
out_dir = "/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Figures/Paper/"
plt.savefig(out_dir + "f02.png", dpi=300, bbox_inches="tight")
plt.show()



# In[31]:


# Data Setup for Figure 3
sd_map_configs = {(i//5, i%5): (m, trendy_sd[gpp_source_mapping[m]]) for i, m in enumerate(gpp_source_order[:15])}
sd_map_configs[(2, 5)] = ("DryFlux", get_dryland(scl_AI, dry_sd))

low_sd = '#BB8EE8'
high_sd = '#003366'
SD_colors = [low_sd, low_sd , low_sd,low_sd, low_sd, low_sd, low_sd, low_sd, low_sd, low_sd, high_sd, high_sd , high_sd, high_sd, high_sd]

# --- GLOBAL FONT SETTINGS ---
PANEL_LETTER_SIZE = 60
LABEL_SIZE = 50
TICK_SIZE = 40
MODEL_TEXT_SIZE = 40

warnings.filterwarnings("ignore", message=".*'partition' will ignore the 'mask'.*")

# --- HELPER 1: SPATIAL GRID (Panels A & C) ---
def add_spatial_panel (fig, subgrid_spec, data_dict, lon, lat, nrows, ncols, 
                              cmap, vmin, vmax, title_prefix, cbar_label, cbar_pos, is_diff=False):
    inner_gs = subgrid_spec.subgridspec(3, 6, wspace=0.03, hspace=0.03)
    
    # CRITICAL: Use TwoSlopeNorm only for difference maps (A)
    # Use standard Normalize for Slope maps (C) to keep original coloring
    if is_diff:
        norm = mcolors.TwoSlopeNorm(vmin=vmin, vcenter=0, vmax=vmax)
    else:
        norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    
    im = None
    for r in range(nrows):
        for c in range(ncols):
            if (r, c) in data_dict:
                name, data = data_dict[(r, c)]
                ax = fig.add_subplot(inner_gs[r, c], projection=ccrs.PlateCarree())
                ax.coastlines(linewidth=2)
                ax.add_feature(cfeature.STATES, edgecolor='black', linewidth=1)
                ax.set_extent([-125, -97, 15, 55], crs=ccrs.PlateCarree())
                
                gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.3)
                gl.top_labels = gl.right_labels = False
                gl.left_labels = (c == 0); gl.bottom_labels = (r == nrows - 1)
                gl.xlabel_style = {'size': TICK_SIZE}; gl.ylabel_style = {'size': TICK_SIZE}
                
                im = ax.pcolormesh(lon, lat, np.flip(data, 0), cmap=cmap, norm=norm, transform=ccrs.PlateCarree())
                ax.set_title(name, fontsize=MODEL_TEXT_SIZE, pad=10)
                
                if r == 0 and c == 0:
                    ax.text(-132, 58, title_prefix, fontsize=PANEL_LETTER_SIZE, 
                            transform=ccrs.PlateCarree(), zorder=20)

    cbar_ax = fig.add_axes(cbar_pos)
    cbar = fig.colorbar(im, cax=cbar_ax, extend='both')
    cbar.set_label(cbar_label, fontsize=LABEL_SIZE, labelpad=25)
    cbar.ax.tick_params(labelsize=TICK_SIZE)

# --- HELPER 2: RIDGE PLOT (Panels B & D) ---
def add_ridge_panel(fig, subgrid_spec, data_array, area, gpp_source_order, gpp_source_mapping, 
                     extra_data=None, colors=None, title_prefix="", xlim=None, ylim=None, 
                     vline=None, xlabel_text="", hspace=0.1):
    num_models = len(gpp_source_order)
    total_plots = num_models + (1 if extra_data is not None else 0)
    inner_gs = subgrid_spec.subgridspec(total_plots, 1, hspace=hspace)
    area_flat = area.flatten()
    axs = []

    for i in range(total_plots):
        ax = fig.add_subplot(inner_gs[i])
        axs.append(ax)
        
        if i < num_models:
            m_name = gpp_source_order[i]
            idx = gpp_source_mapping.get(m_name)
            vals = data_array[idx].flatten()
            label = m_name.upper()
            color = colors[i] if (colors and i < len(colors)) else 'gray'
        else:
            vals = extra_data.flatten()
            label = "DRYFLUX"
            color = '#424242'

        mask = (~np.isnan(vals)) & (~np.isnan(area_flat))
        if len(vals[mask]) > 0:
            sns.kdeplot(x=vals[mask], weights=area_flat[mask], fill=True, ax=ax, 
                        color=color, alpha=0.8, bw_adjust=1, clip=xlim, zorder=i)
            q = np.percentile(vals[mask], [2.5, 97.5])
            ax.fill_between(q, 0, ylim[1]*0.03, color='purple', alpha=0.6, zorder=i+1)

        if vline is not None:
            ax.axvline(vline, color='black', linestyle='--', alpha=0.6, linewidth=3)

        ax.set_xlim(xlim); ax.set_ylim(ylim)
        ax.set_facecolor('none')
        ax.yaxis.set_visible(False)
        for s in ['left', 'right', 'top']: ax.spines[s].set_visible(False)
        
        if i == total_plots - 1:
            ax.spines['bottom'].set_visible(True)
            ax.spines['bottom'].set_linewidth(4)
            ax.set_xlabel(xlabel_text, fontsize=LABEL_SIZE, labelpad=25)
            ax.tick_params(axis='x', labelsize=TICK_SIZE, bottom=True, length=10, width=4)
        else:
            ax.spines['bottom'].set_visible(False)
            ax.set_xticks([])

        ax.text(xlim[1]*0.98, ylim[1]*0.1, label, ha='right', fontsize=MODEL_TEXT_SIZE-4)

    axs[0].text(-0.15, 0.95, title_prefix, transform=axs[0].transAxes, fontsize=PANEL_LETTER_SIZE)


# In[32]:


# --- 1. DATA PREP FOR SD Difference ---
dryflux_sd_ref = get_dryland(scl_AI, dry_sd)
diff_sd_configs = {}
diff_sd_list = [] 

# Ridge colors for the difference plot (Panel D)
light_red = '#f4a582' 
classic_blue = '#0571b0'
ridge_colors_diff = [light_red]*10 + [classic_blue]*5

for i, m in enumerate(gpp_source_order[:15]):
    row, col = i // 5, i % 5
    model_sd = trendy_sd[gpp_source_mapping[m]]
    diff_data = model_sd - dryflux_sd_ref
    
    diff_sd_configs[(row, col)] = (m, diff_data)
    diff_sd_list.append(diff_data)

diff_sd_array = np.array(diff_sd_list)
diff_mapping = {m: i for i, m in enumerate(gpp_source_order[:15])}

# --- 2. MAIN EXECUTION ---
fig = plt.figure(figsize=(50, 65))

outer = gridspec.GridSpec(1, 2, width_ratios=[5, 1], wspace=0.1)
left_column = outer[0].subgridspec(2, 1, hspace=0.1)
right_column = outer[1].subgridspec(2, 1, hspace=0.1)

# --- TOP ROW: ABSOLUTE SD (Panels a & b) ---
# Panel a: Absolute SD Maps
# We use the original helper and configs
add_spatial_panel(fig, left_column[0], sd_map_configs, lon, lat, 3, 6, 
                  plt.cm.PuBu, 0, 0.25, "a)", 
                  r'$SD\ \mathrm{of\ GPP}\ (\mathrm{kgC\ m^{-2}\ yr^{-1}},\ 2001-2016)$', 
                  [0.68, 0.65, 0.008, 0.22])

# Panel b: Absolute SD Ridges
add_ridge_panel(fig, right_column[0], trendy_sd, dry_area, gpp_source_order, 
                gpp_source_mapping, extra_data=dry_sd, colors=SD_colors, 
                title_prefix="b)", xlim=(0, 1), ylim=(0, 12), hspace=0, 
                xlabel_text="SD GPP")


# --- BOTTOM ROW: SD DIFFERENCE (Panels c & d) ---
# Panel c: SD Difference Maps (Replacing Slope)
# We use the updated helper for TwoSlopeNorm (vcenter=0)
add_spatial_panel (fig, left_column[1], diff_sd_configs, lon, lat, 3, 5, 
                          plt.cm.RdBu, -0.2, 0.2, "c)", 
                          r'$\Delta SD\ (\mathrm{Model} - \mathrm{DryFlux})\ \mathrm{of\ GPP}\ (\mathrm{kgC\ m^{-2}\ yr^{-1}})$', 
                          [0.68, 0.12, 0.008, 0.35], is_diff=True)

# Panel d: SD Difference Ridges (Replacing Slope Ridges)
add_ridge_panel(fig, right_column[1], diff_sd_array, dry_area, gpp_source_order[:15], 
                diff_mapping, colors=ridge_colors_diff, title_prefix="d)", 
                xlim=(-0.3, 0.3), ylim=(0, 15), hspace=0, vline=0, 
                xlabel_text=r'$\Delta SD$')

plt.savefig(out_dir + "f03.png", dpi=300, bbox_inches="tight")

plt.show()


# In[33]:


results = []

for i, model_name in enumerate(gpp_source_order[:15]):
    
    diff = diff_sd_list[i]   # (lat, lon) — model SD minus DryFlux SD

    # Valid pixels
    valid = np.isfinite(diff) & np.isfinite(dry_area) & (dry_area > 0)

    d  = diff[valid]
    w  = dry_area[valid]
    w  = w / w.sum()

    # MBE
    mbe  = np.sum(w * d)

    # RMSE
    rmse = np.sqrt(np.sum(w * d**2))

    results.append({
        'Model': model_name,
        'MBE'  : round(mbe,  4),
        'RMSE' : round(rmse, 4),
    })

df = pd.DataFrame(results).set_index('Model')
# No sorting — preserves gpp_source_order which matches your KDE plot order

print(df.to_string())


# In[34]:


#plotting slope
def plot_area_weighted_ridge(slope, area, gpp_source_order,  bins=50, figsize=(10, 6), colors=None, text=None, vline=None, xlim=None, ylim=None):

    # Number of models
    num_models = slope.shape[0]
    
    # Initialize the plot
    fig, axs = plt.subplots(nrows=num_models, ncols=1, figsize=figsize)
    axs = axs.flatten()
    style = ['--', '--', '--', '--', '--', '--', '--', '--', '--', '--', '-', '-', '-', '-', '-']
    
    for model_index in range(num_models):
        gpp_source_index = gpp_source_mapping.get(gpp_source_order[model_index])
        # Flatten the slope and area arrays for the current model
        slope_flat = slope[gpp_source_index].flatten()
        area_flat = area.flatten()
        
        # Create a single mask for both arrays
        mask = (~np.isnan(slope_flat)) & (~np.isnan(area_flat))
        
        # Handle masked arrays if present
        if isinstance(slope_flat, np.ma.MaskedArray):
            mask = mask & (~slope_flat.mask)
        if isinstance(area_flat, np.ma.MaskedArray):
            mask = mask & (~area_flat.mask)
        
        # Apply the mask to both arrays
        slope_flat = slope_flat[mask]
        area_flat = area_flat[mask]
        
        # Ensure we have regular numpy arrays
        if isinstance(slope_flat, np.ma.MaskedArray):
            slope_flat = slope_flat.data
        if isinstance(area_flat, np.ma.MaskedArray):
            area_flat = area_flat.data
        
        # Create a DataFrame for proper weight handling
        import pandas as pd
        df = pd.DataFrame({
            'slope': slope_flat,
            'weights': area_flat
        })
        
        bandwidth = 1  # Control smoothness
        sns.kdeplot(
            data=df,
            x='slope',
            weights='weights',
            fill=True,
            color=colors[model_index],
            label=gpp_source[gpp_source_index],
            alpha=0.7,
            linestyle=style[model_index],
            linewidth=1,
            bw_adjust=bandwidth,
            ax=axs[model_index]
        )
        
        # Compute quantiles
        quantiles = np.percentile(slope_flat, [2.5, 10, 25, 75, 90, 97.5])
        
        # Fill space between quantiles
        for j in range(len(quantiles) - 1):
            axs[model_index].fill_between(
                [quantiles[j], quantiles[j+1]],
                0,
                0.0002,
                color=colors[model_index],
                alpha=0.3
            )
        
        if vline is not None:
            axs[model_index].axvline(vline, color='#525252', linestyle='--')
        
        # Set axis limits
        if xlim:
            axs[model_index].set_xlim(xlim)
        if ylim:
            axs[model_index].set_ylim(ylim)
        axs[model_index].set_ylabel('')
        
        # X-axis scale for last ax
        if model_index == num_models-1 and xlim:
            values = np.linspace(xlim[0], xlim[1], num=5)
            for value in values:
                axs[model_index].text(
                    value, -ylim[1]/3 if ylim else -0.0002/3,
                    f'{value}',
                    ha='center',
                    fontsize=22
                )
        
        # Remove axis
        axs[model_index].set_axis_off()
        
        # Display model names
        axs[model_index].text(
            xlim[1]-1.25 if xlim else 0, 0.5,
            gpp_source[gpp_source_index].upper(),
            ha='left',
            fontsize=22
        )
    
    # X-axis label
    if text is not None:
        fig.text(
            0.5, -0.01,
            text,
            ha='center',
            fontsize=22
        )

    plt.tight_layout()
    out_dir = "/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Figures/Supplementary/"
    plt.savefig(out_dir + "S4.png", dpi=300, bbox_inches="tight")
    plt.show()

low_slope =  '#a0826e'
high_slope = '#48b2bf'
slope_colors = [low_slope, low_slope, low_slope,low_slope, low_slope, low_slope, low_slope, low_slope, low_slope, low_slope, high_slope, high_slope , high_slope, high_slope, high_slope]
plot_area_weighted_ridge(slope, dry_area, gpp_source_order, bins=10, figsize=(5, 20), colors =slope_colors, text = 'Slope', vline = 1, xlim=(-1, 3), ylim=(0, 2))


# In[35]:


#plotting slope
def plot_area_weighted_ridge(slope, area, gpp_source_order,  bins=50, figsize=(10, 6), colors=None, text=None, vline=None, xlim=None, ylim=None):

    # Number of models
    num_models = slope.shape[0]
    
    # Initialize the plot
    fig, axs = plt.subplots(nrows=num_models, ncols=1, figsize=figsize)
    axs = axs.flatten()
    style = ['--', '--', '--', '--', '--', '--', '--', '--', '--', '--', '-', '-', '-', '-', '-']
    
    for model_index in range(num_models):
        gpp_source_index = gpp_source_mapping.get(gpp_source_order[model_index])
        # Flatten the slope and area arrays for the current model
        slope_flat = slope[gpp_source_index].flatten()
        area_flat = area.flatten()
        
        # Create a single mask for both arrays
        mask = (~np.isnan(slope_flat)) & (~np.isnan(area_flat))
        
        # Handle masked arrays if present
        if isinstance(slope_flat, np.ma.MaskedArray):
            mask = mask & (~slope_flat.mask)
        if isinstance(area_flat, np.ma.MaskedArray):
            mask = mask & (~area_flat.mask)
        
        # Apply the mask to both arrays
        slope_flat = slope_flat[mask]
        area_flat = area_flat[mask]
        
        # Ensure we have regular numpy arrays
        if isinstance(slope_flat, np.ma.MaskedArray):
            slope_flat = slope_flat.data
        if isinstance(area_flat, np.ma.MaskedArray):
            area_flat = area_flat.data
        
        # Create a DataFrame for proper weight handling
        import pandas as pd
        df = pd.DataFrame({
            'slope': slope_flat,
            'weights': area_flat
        })
        
        bandwidth = 1  # Control smoothness
        sns.kdeplot(
            data=df,
            x='slope',
            weights='weights',
            fill=True,
            color=colors[model_index],
            label=gpp_source[gpp_source_index],
            alpha=0.7,
            linestyle=style[model_index],
            linewidth=1,
            bw_adjust=bandwidth,
            ax=axs[model_index]
        )
        
        # Compute quantiles
        quantiles = np.percentile(slope_flat, [2.5, 10, 25, 75, 90, 97.5])
        
        # Fill space between quantiles
        for j in range(len(quantiles) - 1):
            axs[model_index].fill_between(
                [quantiles[j], quantiles[j+1]],
                0,
                0.0002,
                color=colors[model_index],
                alpha=0.3
            )
        
        if vline is not None:
            axs[model_index].axvline(vline, color='#525252', linestyle='--')
        
        # Set axis limits
        if xlim:
            axs[model_index].set_xlim(xlim)
        if ylim:
            axs[model_index].set_ylim(ylim)
        axs[model_index].set_ylabel('')
        
        # X-axis scale for last ax
        if model_index == num_models-1 and xlim:
            values = np.linspace(xlim[0], xlim[1], num=5)
            for value in values:
                axs[model_index].text(
                    value, -ylim[1]/3 if ylim else -0.0002/3,
                    f'{value}',
                    ha='center',
                    fontsize=22
                )
        
        # Remove axis
        axs[model_index].set_axis_off()
        
        # Display model names
        axs[model_index].text(
            xlim[1]-1.25 if xlim else 0, 0.5,
            gpp_source[gpp_source_index].upper(),
            ha='left',
            fontsize=22
        )
    
    # X-axis label
    if text is not None:
        fig.text(
            0.5, -0.01,
            text,
            ha='center',
            fontsize=22
        )

    plt.tight_layout()
    plt.show()


# In[ ]:




