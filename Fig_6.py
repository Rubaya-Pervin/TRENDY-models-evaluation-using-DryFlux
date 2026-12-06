#!/usr/bin/env python
# coding: utf-8

# In[1]:


import sys
print(sys.executable)
import netCDF4 as nc
import random, glob, math, cartopy
from osgeo import gdal
import datetime, calendar, string, re
import numpy as np
import pandas as pd
from numpy import zeros, newaxis 
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import colors
import cartopy.crs as ccrs
import seaborn as sns
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import os
from scipy import stats
from scipy.stats import linregress
import matplotlib.image as mpimg
import matplotlib.gridspec as gridspec
import statsmodels.formula.api as smf
from matplotlib.patches import Rectangle
import skimage.transform as st
from scipy.ndimage import zoom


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

TRENDY = np.ma.masked_values(TRENDY, 2.19e+37)
TRENDY = np.ma.masked_values(TRENDY, 1e+34)
TRENDY = np.ma.masked_values(TRENDY, 1.4600001e+37)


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


crop_mask_files =glob.glob('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Trendy/V11/PFT/TRENDY-v11_cropMasked/mod_masks/*')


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


# In[ ]:





# In[22]:


# getting trendy mean gpp
trendy_mean_gpp = np.ma.mean(TRENDY, axis=1)
dryflux_mean_gpp = np.ma.mean(dryflux, axis=0)


# In[23]:


#getting standard deviation
dry_sd =np.ma.std(dryflux, axis=0)
trendy_sd = np.ma.std(TRENDY, axis=1)
sd_diff = trendy_sd-dry_sd
print(sd_diff.shape)


# In[24]:


# Define the order to plot the GPP sources
gpp_source_order = ['CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 'JSBACH', 'JULES', 'ORCHIDEE', 'VISIT', 'YIBs', 'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'OCN', 'SDGVM']
valid_source = ['CLASSIC', 'CLM5','JULES', 'ORCHIDEE',  'JSBACH',  'ISBA CTRIP','CABLE POP','YIBs', 'IBIS', 'VISIT','SDGVM', 'LPJ GUESS', 'LPX Bern', 'OCN','LPJwsl']


# Create a mapping from GPP source to its index
gpp_source_mapping = {source: i for i, source in enumerate(gpp_source)}


# In[25]:


def resize(dt):
    dt = st.resize(dt, (360, 720), order=0, preserve_range=True, anti_aliasing=False)
    return dt


# In[26]:


model_list = ['CABLE POP', 'CLASSIC', 'CLM5','IBIS','ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS','LPJwsl', 'LPX Bern', 'OCN', 'ORCHIDEE', 'SDGVM', 'VISIT', 'YIBs']
print(mask_list)


# In[27]:


from pathlib import Path

# Your directory containing the files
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


# In[28]:


area = np.loadtxt('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Area/orch05_grid_area.dat')


# In[29]:


dry_area = get_dryland(AI,area)


# In[30]:


def get_sd_pft(pft_type, pft_files, AI):
    sd_pft = []  # Initialize an empty list to store the standard deviation results.
    
    # Loop over each file in pft_files
    for idx, mod in enumerate(pft_files):
        data = np.load(mod)  # Load the data from the file using NumPy's load function (assumes .npy files).
        
        # Try to extract the data for the specified plant functional type (pft_type) from the loaded data.
        try:
            pft_dt = data[pft_type] if pft_type in data else None  # Check if pft_type exists in data, otherwise set to None.
            #print(pft_dt.shape, np.min(pft_dt),np.max(pft_dt))
            #plt.imshow(pft_dt[0])
            #plt.show()
            # If the pft_type data exists, calculate the standard deviation along the 0th axis (across a dimension of the data).
            pft_sd = np.ma.std(pft_dt, axis=0) if pft_dt is not None else None
            
            # Resize the standard deviation array (you may need to implement or provide a definition for the resize function).
            sd = resize(pft_sd) if pft_sd is not None else None  # Resize the standard deviation data.
            # getting North American Dryland 
            sd = get_dryland(AI,np.flip(sd,0))
            #plt.imshow(sd)
            #plt.show()
            # Append the result to the list (if valid data was found).
            sd_pft.append(sd)
        except Exception as e:
            print(f"Error processing {mod}: {e}")
    
    # Return the list of standard deviation arrays (some may be None if there was no valid data for a file).
    #print(sd_pft)
    return sd_pft


# In[31]:


allveg_sd = get_sd_pft('allveg', sorted_pft_files, AI)
woody_sd = get_sd_pft('woody_allveg', sorted_pft_files, AI)
nonwoody_sd = get_sd_pft('nonwoody_allveg', sorted_pft_files, AI)
c4grass_sd = get_sd_pft('c4grass', sorted_pft_files, AI)
c3grass_sd = get_sd_pft('c3grass', sorted_pft_files, AI)
crop_sd = get_sd_pft('allcrop', sorted_pft_files, AI)


# In[32]:


def get_mean_pft(pft_type, pft_files, AI):
    mean_pft = []  # Initialize the list to hold the mean values (or None)
    
    # Loop over each file in pft_files
    for idx, mod in enumerate(pft_files):
        data = np.load(mod)  # Load the data from the file using NumPy's load function (assumes .npy files).
        
        # Try to extract the data for the specified plant functional type (pft_type) from the loaded data.
        try:
            pft_dt = data[pft_type] if pft_type in data else None  # Check if pft_type exists in data, otherwise set to None.
            
            if pft_dt is not None:
                #print(pft_dt.shape, np.min(pft_dt), np.max(pft_dt))
                #plt.imshow(pft_dt[0])
                #plt.show()
                
                # Calculate the mean along the 0th axis (across a dimension of the data)
                pft_mean = np.ma.mean(pft_dt, axis=0)
                
                # Resize the mean array (implement or provide a resize function)
                pft_mean = resize(pft_mean) if pft_mean is not None else None
                
                # Apply dryland masking with AI
                pft_mean = get_dryland(AI, np.flip(pft_mean, 0))
                
                #plt.imshow(pft_mean)
                #plt.show()
            else:
                pft_mean = None
            
        except Exception as e:
            print(f"Error processing {mod}: {e}")
            pft_mean = None  # If there's an error, ensure pft_mean is set to None

        # Append the result (or None) to the list
        mean_pft.append(pft_mean)
    
    # Return the list of mean arrays (or None values for files without valid data)
    return mean_pft


# In[33]:


c4grass_mean = get_mean_pft('c4grass', sorted_pft_files, AI)
c3grass_mean = get_mean_pft('c3grass', sorted_pft_files, AI)
allcrop_mean = get_mean_pft('allcrop', sorted_pft_files, AI)
allgrass_mean  = get_mean_pft('allgrass', sorted_pft_files, AI)


# In[34]:


def get_df(pft_type, pft_data, metric_name, metric_data, AI, gpp_source, model_list, dry_area=dry_area):
    df = pd.DataFrame(columns=['Models', pft_type, metric_name, 'Aridity', 'Area'])
    models = []
    pft_dt = []
    metric_dt = []
    aridity = []
    area = []
    
    for idx, model in enumerate(model_list):
        # Check if the model exists in gpp_source
        if model not in gpp_source:
            print(f"Model {model} not in gpp_source, adding empty values for it.")
            models.append(model)
            aridity.append('No Data')
            pft_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue

        gpp_source_index = gpp_source.index(model)

        # Check pft_data and metric_data validity
        if idx >= len(pft_data) or pft_data[idx] is None:
            print(f"pft_data[{idx}] is None or out of range, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            pft_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue
        
        if gpp_source_index >= len(metric_data) or metric_data[gpp_source_index] is None:
            print(f"metric_data[{gpp_source_index}] is None or out of range, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            pft_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue

        # Check if the shape is valid
        if pft_data[idx].shape != (360, 720):
            print(f"pft_data[{idx}] has incorrect shape: {pft_data[idx].shape}, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            pft_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue
        
        if metric_data[gpp_source_index].shape != (360, 720):
            print(f"metric_data[{gpp_source_index}] has incorrect shape: {metric_data[gpp_source_index].shape}, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            pft_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue

        # Apply masking
        pft_data[idx] = masking(pft_data[idx], metric_data[gpp_source_index])
        metric_data[gpp_source_index] = masking(metric_data[gpp_source_index], pft_data[idx])
        AI = masking(AI, metric_data[gpp_source_index])
        dry_area = masking(dry_area, metric_data[gpp_source_index])
        
        # Get the mask for valid data points
        test_mask = np.ma.array(AI).mask
        
        # Iterate over latitude and longitude
        for nlat in range(np.shape(AI)[0]):
            for nlon in range(np.shape(AI)[1]):
                if not test_mask[nlat, nlon] and 0.05 <= AI[nlat, nlon] <= 0.2:
                    models.append(model)
                    aridity.append('Arid')
                    pft_dt.append(pft_data[idx][nlat, nlon])
                    metric_dt.append(metric_data[gpp_source_index][nlat, nlon])
                    area.append(dry_area[nlat, nlon])
                elif not test_mask[nlat, nlon] and 0.2 < AI[nlat, nlon] <= 0.5:
                    models.append(model)
                    aridity.append('Semi-Arid')
                    pft_dt.append(pft_data[idx][nlat, nlon])
                    metric_dt.append(metric_data[gpp_source_index][nlat, nlon])
                    area.append(dry_area[nlat, nlon])
    
    # Ensure consistency across all lists
    min_len = min(len(models), len(aridity), len(pft_dt), len(metric_dt), len(area))
    models, aridity, pft_dt, metric_dt, area = models[:min_len], aridity[:min_len], pft_dt[:min_len], metric_dt[:min_len], area[:min_len]
    
    # Populate DataFrame
    df['Models'] = models
    df['Aridity'] = aridity
    df[pft_type] = pft_dt
    df[metric_name] = metric_dt
    df['Area'] = area
    
    # Convert to float type
    df[pft_type] = df[pft_type].astype('float')
    df[metric_name] = df[metric_name].astype('float')
    df['Area'] = df['Area'].astype('float')
    
    return df


# In[35]:


df_sd_woody = get_df('Woody PFT SD', woody_sd, 'GPP SD', trendy_sd, AI, gpp_source, model_list, dry_area)
df_sd_nonwoody = get_df('Non-woody PFT SD', nonwoody_sd, 'GPP SD', trendy_sd, AI, gpp_source, model_list, dry_area)
df_sd_allveg = get_df('SD of annual total PFT', allveg_sd, 'SD of annual GPP', trendy_sd, AI, gpp_source, model_list, dry_area)
df_sd_c4grass = get_df('C4 Grass PFT SD', c4grass_sd, 'GPP SD', trendy_sd, AI, gpp_source, model_list, dry_area)
df_sd_c3grass = get_df('C3 Grass PFT SD', c3grass_sd, 'GPP SD', trendy_sd, AI, gpp_source, model_list, dry_area)
df_sd_crop = get_df('Crop PFT SD', crop_sd, 'GPP SD', trendy_sd, AI, gpp_source, model_list, dry_area)

df_sddiff_allveg = get_df('SD of annual total PFT', allveg_sd, 'SD diff of annual GPP', sd_diff, AI, gpp_source, model_list, dry_area)
df_sddiff_woody = get_df('Woody PFT SD', woody_sd, 'GPP SD diff', sd_diff, AI, gpp_source, model_list, dry_area)
df_sddiff_nonwoody = get_df('Non-woody PFT SD', nonwoody_sd, 'GPP SD diff', sd_diff, AI, gpp_source, model_list, dry_area)
df_sddiff_c4grass = get_df('C4 Grass PFT SD', c4grass_sd, 'GPP SD diff', sd_diff, AI, gpp_source, model_list, dry_area)
df_sddiff_c3grass = get_df('C3 Grass PFT SD', c3grass_sd, 'GPP SD diff', sd_diff, AI, gpp_source, model_list, dry_area)


# In[36]:


def plot_scatter_fit(df, x_col, y_col, aridity_col, model_col, model_order, 
                    xlabel=None, ylabel=None, xlim=None, ylim=None, add_1to1_line=False):
    """
    Create scatter plots with fit lines for models in model_order. If a model is not available, leave the plot space blank.
    
    Parameters:
    - df: DataFrame containing data to plot
    - x_col: column name for x-axis data
    - y_col: column name for y-axis data
    - aridity_col: column name for hue (e.g., 'Aridity')
    - model_col: column name that contains model names
    - model_order: list of model names specifying the order of plotting
    - xlabel: label for x-axis in the bottom row of subplots
    - ylabel: label for y-axis in the left column of subplots
    - xlim: tuple (xmin, xmax) for x-axis limits
    - ylim: tuple (ymin, ymax) for y-axis limits
    - add_1to1_line: boolean, whether to add a 1:1 line to each subplot
    """
    # Create a figure and a grid of subplots
    ncols = 4
    nrows = 1
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(15, 4))
    
    # Flatten the axes array for easy indexing
    axes = axes.flatten()

    # Define the colors for the 'Arid' and 'Semi-Arid' categories
    aridity_colors = {'Arid': 'orange', 'Semi-Arid': 'blue'}

    # Iterate through model_order and plot accordingly
    for idx, model in enumerate(model_order):
        # Filter the DataFrame for the current model and exclude 0 or negative values in x_col
        df_model = df[(df[model_col] == model) & (df[x_col] >= 0)]  # Filter out 0 or negative values in x_col
        
        if not df_model.empty:
            ax = axes[idx]
            # Plot scatter plot with color corresponding to aridity categories
            sns.scatterplot(data=df_model, x=x_col, y=y_col, ax=ax, color='blue', alpha=0.5)
            
            # Add 1:1 line if requested
            if add_1to1_line:
                min_val = min(df_model[x_col].min(), df_model[y_col].min())
                max_val = max(df_model[x_col].max(), df_model[y_col].max())
                ax.plot([min_val, max_val], [min_val, max_val], 
                        color='black', linestyle=':', linewidth=1, label='1:1 line')
            
            # Calculate and plot regression line
            slope_line, intercept_line, r_value, p_value, std_err = stats.linregress(df_model[x_col], df_model[y_col])
            print(model, ':', p_value)
            fit_line = slope_line * df_model[x_col] + intercept_line
            ax.plot(df_model[x_col], fit_line, color='red', linestyle='--', label='Regression line')
            
            r_squared = r_value ** 2
            
            ax.text(0.05, 0.95, f'$R^2$: {r_squared:.2f}', 
                    transform=ax.transAxes, fontsize=14, verticalalignment='top', 
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.5))
            ax.set_title(model)
            
            # Set axis limits
            if xlim:
                ax.set_xlim(xlim)
            else:
                ax.set_xlim([df_model[x_col].min() * 0.9, df_model[x_col].max() * 1.1])
                
            if ylim:
                ax.set_ylim(ylim)
            else:
                ax.set_ylim([df_model[y_col].min() * 0.9, df_model[y_col].max() * 1.1])

            # Set x-axis label for bottom row of subplots
            if idx // ncols == nrows - 1 and xlabel:
                ax.set_xlabel(xlabel, fontsize=12)

            # Set y-axis label for left column of subplots
            if idx % ncols == 0 and ylabel:
                ax.set_ylabel(ylabel, fontsize=12)
            else: 
                ax.set_ylabel('')

            # Add legend in bottom right if 1:1 line is shown
            if add_1to1_line:
                ax.legend(loc='lower right')

        else:
            # If model is missing, turn off the subplot (blank space)
            axes[idx].axis('off')

    # Turn off any remaining subplots if model_order has fewer models than subplot spaces
    for i in range(len(model_order), len(axes)):
        axes[i].axis('off')

    # Adjust layout for better visualization
    fig.tight_layout()
    plt.show()


# In[37]:


allveg_mean = get_mean_pft('allveg', sorted_pft_files, AI)
woody_mean = get_mean_pft('woody_allveg', sorted_pft_files, AI)
nonwoody_mean = get_mean_pft('nonwoody_allveg', sorted_pft_files, AI)
c4grass_mean = get_mean_pft('c4grass', sorted_pft_files, AI)
c3grass_mean = get_mean_pft('c3grass', sorted_pft_files, AI)
allcrop_mean = get_mean_pft('allcrop', sorted_pft_files, AI)
allgrass_mean  = get_mean_pft('allgrass', sorted_pft_files, AI)


# In[38]:


df_mean_woody_sddiff = get_df('Woody Fractional Mean', woody_mean,r'$\Delta SD\ (\mathrm{Model} - \mathrm{DryFlux})$', sd_diff, AI, gpp_source, model_list, dry_area)
df_mean_c4grass_sddiff = get_df('C4 grass Fractional Mean', c4grass_mean, r'$\Delta SD\ (\mathrm{Model} - \mathrm{DryFlux})$', sd_diff, AI, gpp_source, model_list, dry_area)
df_mean_c3grass_sddiff = get_df('C3 grass Fractional Mean', c3grass_mean, r'$\Delta SD\ (\mathrm{Model} - \mathrm{DryFlux})$', sd_diff, AI, gpp_source, model_list, dry_area)
df_mean_grass_sddiff = get_df('Grass Fractional Mean', allgrass_mean, r'$\Delta SD\ (\mathrm{Model} - \mathrm{DryFlux})$', sd_diff, AI, gpp_source, model_list, dry_area)


# In[39]:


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

# Calculate the mean across years for each cover type and convert from % to fraction 
mod_mean_woody = np.ma.mean(cover_types["woody"], axis=0)/100
mod_mean_nonwoody = np.ma.mean(cover_types["nonwoody"], axis=0)/100
mod_mean_allveg = np.ma.mean(cover_types["allveg"], axis=0)/100
mod_mean_barren = np.ma.mean(cover_types["barren"], axis=0)/100

# Calculate the standard deviation across years for each cover type from % to fraction
mod_std_woody = np.ma.std(cover_types["woody"], axis=0)/ 100
mod_std_nonwoody = np.ma.std(cover_types["nonwoody"], axis=0)/ 100
mod_std_allveg = np.ma.std(cover_types["allveg"], axis=0)/ 100
mod_std_barren = np.ma.std(cover_types["barren"], axis=0)/ 100


# In[40]:


modis = [mod_std_allveg,mod_std_woody,mod_std_nonwoody]
mod_cv_allveg = mod_std_allveg/mod_mean_allveg


# In[41]:


dryflux_cv = np.ma.std(dryflux, axis=0)/np.ma.mean(dryflux, axis=0)
dryflux_sd = np.ma.std(dryflux, axis=0)


# In[42]:


def get_df_2d(pft_type, pft_data, metric_name, metric_data, AI, model_name, dry_area):

    # Squeeze and force to plain numpy float32 — no masked arrays
    def to_plain(arr):
        arr = np.squeeze(arr)
        if np.ma.is_masked(arr):
            arr = np.ma.filled(arr, np.nan)
        return np.array(arr, dtype=np.float32)  # plain ndarray, no mask

    pft_data    = to_plain(pft_data)
    metric_data = to_plain(metric_data)
    AI          = to_plain(AI)
    dry_area    = to_plain(dry_area)

    expected_shape = (360, 720)
    if pft_data.shape != expected_shape or metric_data.shape != expected_shape:
        raise ValueError(
            f"Input arrays must be {expected_shape}. "
            f"Received pft_data={pft_data.shape}, metric_data={metric_data.shape}"
        )

    #  Combined invalid mask
    combined_invalid = (
        ~np.isfinite(pft_data)   |
        ~np.isfinite(metric_data)|
        ~np.isfinite(AI)         |
        ~np.isfinite(dry_area)
    )
    valid = ~combined_invalid

    #  Aridity masks
    arid_mask      = valid & (AI >= 0.05) & (AI <= 0.20)
    semi_arid_mask = valid & (AI >  0.20) & (AI <= 0.50)

    aridity_labels = np.full((360, 720), "None", dtype=object)
    aridity_labels[arid_mask]      = "Arid"
    aridity_labels[semi_arid_mask] = "Semi-Arid"

    extraction_mask = arid_mask | semi_arid_mask


    #  Build DataFrame — all indexed with identical mask
    df = pd.DataFrame({
        'Models'    : model_name,
        'Aridity'   : aridity_labels[extraction_mask],
        pft_type    : pft_data[extraction_mask],
        metric_name : metric_data[extraction_mask],
        'Area'      : dry_area[extraction_mask],
    })

    return df


# In[43]:


source = 'MODIS VCF-DryFlux'
df_mod_sd_allveg = get_df_2d('SD of annual total PFT', mod_std_allveg, 'SD of annual GPP', dryflux_sd, AI, source, dry_area)


# In[44]:


# Stack the new data onto the old data
df_sd_allveg_mod = pd.concat([df_sd_allveg, df_mod_sd_allveg], axis=0, ignore_index=True)


# In[45]:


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

    # Calculate cover types from % to fraction 
    woody = (tree + shrub)/100
    nonwoody = (annual_grass + perennial_grass)/100
    allveg = (woody + nonwoody)
    barren = bare_ground/100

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


# In[46]:


rap= [rap_std_allveg,rap_std_woody, rap_std_nonwoody]


# In[47]:


source = 'RAP-DryFlux'
df_rap_std_allveg = get_df_2d('SD of annual total PFT', rap_std_allveg, 'SD of annual GPP', dryflux_sd, AI, source, dry_area)


# In[48]:


df_sd_allveg_all = pd.concat([df_sd_allveg_mod, df_rap_std_allveg], axis =0, ignore_index=True)


# In[51]:


def plot_scatter_fit(df, x_col, y_col, aridity_col, model_col, model_order, 
                    xlabel=None, ylabel=None, xlim=None, ylim=None):

    nrows = 3
    ncols = 2
    
    # sharex/sharey ensures labels stay on the outer edges (left/bottom)
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(12, 12), 
                             sharex=True, sharey=True)
    
    axes_flat = axes.flatten()

    for idx, model in enumerate(model_order):
        # Drop NaNs to keep the regression from breaking
        df_model = df[(df[model_col] == model) & (df[x_col].notnull()) & (df[y_col].notnull())]
        ax = axes_flat[idx]
        
        if not df_model.empty:
            # 1. Scatter Plot - Blue dots
            # Using 'steelblue' for a professional look with some transparency
            sns.scatterplot(data=df_model, x=x_col, y=y_col, ax=ax, 
                            color='steelblue', alpha=0.5, edgecolor=None, s=25)
            
            # 2. Regression Line - Faint Grey
            slope, intercept, r_val, p_val, std_err = stats.linregress(df_model[x_col], df_model[y_col])
            x_range = np.linspace(df_model[x_col].min(), df_model[x_col].max(), 100)
            fit_line = slope * x_range + intercept
            
            # color='lightgrey' with alpha=0.6 for a fainted background effect
            ax.plot(x_range, fit_line, color='darkgrey', linestyle='--', 
                    linewidth=2, alpha=0.6, label='Linear Fit')
            
            # 3. R-squared Annotation
            r_sq = r_val ** 2
            ax.text(0.05, 0.90, f'$R^2$: {r_sq:.2f}', transform=ax.transAxes, 
                    fontsize=16, bbox=dict(facecolor='white', alpha=0.8, edgecolor='none'))
            
            # Title
            ax.set_title(model, fontsize=18, pad=10)

            # Fix Axis Limits
            if xlim: ax.set_xlim(xlim)
            if ylim: ax.set_ylim(ylim)

            # Ticks
            ax.set_xlabel('')
            ax.set_ylabel('')
            ax.tick_params(axis='both', which='major', labelsize=18)
            
            # 4. Legend (Only on first plot)
            if idx == 0:
                leg = ax.legend(loc='upper right', fontsize=16, frameon=True)
                # Ensure the legend matches the plot's fainted line
                for line in leg.get_lines():
                    if line.get_label() == 'Linear Fit':
                        line.set_alpha(0.6)
            else:
                if ax.get_legend():
                    ax.get_legend().remove()

        else:
            # Handle empty slots if less than 6 models
            ax.axis('off')

    # Turn off unused subplots
    for i in range(len(model_order), len(axes_flat)):
        axes_flat[i].axis('off')

    # 5. Common Labels (X at bottom, Y at left)
    if xlabel:
        fig.text(0.5, 0.03, xlabel, ha='center', va='center', fontsize=22)
    if ylabel:
        fig.text(0.02, 0.5, ylabel, ha='center', va='center', rotation='vertical', fontsize=22)

    # Adjust margins to make room for common labels
    plt.subplots_adjust(left=0.1, bottom=0.1, right=0.95, top=0.95, wspace=0.15, hspace=0.25)
    out_dir = "/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Figures/Paper/"
    plt.savefig(out_dir + "f06.png", dpi=300, bbox_inches="tight")
    plt.show()


# In[52]:


model_order = [
    'JULES', 'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'MODIS VCF-DryFlux', 'RAP-DryFlux'
]
plot_scatter_fit (df_sd_allveg_all, 'SD of annual total PFT', 'SD of annual GPP','Aridity' ,'Models', model_order, xlabel = 'SD of annual total PFT fCover', ylabel=r'$SD\ \mathrm{of\ annual\ GPP}\ (\mathrm{kgC\ m^{-2}\ yr^{-1}},\ 2001-2016)$', xlim=(0,0.4), ylim=(0,0.8))


# In[ ]:




