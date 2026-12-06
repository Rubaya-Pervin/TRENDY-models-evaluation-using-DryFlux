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
from pathlib import Path
import matplotlib.patches as mpatches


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


#  directory containing the files
pft_dir = '/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Trendy/V11/PFT/TRENDY-v11_cropMasked/'

# Create a mapping of model names to their files
model_files = {}
for f in Path(pft_dir).glob('*_masked.npz'):
    model_name = f.stem.replace('_masked', '')
    if model_name == 'ISBA-CTRIP':
        model_name = 'ISBA CTRIP'
    model_files[model_name] = str(f)

# check for .npz files without '_masked'
for f in Path(pft_dir).glob('*.npz'):
    if '_masked' not in f.stem:
        model_name = f.stem
        if model_name == 'CABLE POP':
            model_files[model_name] = str(f)
        elif model_name == 'LPJwsl':
            model_files[model_name] = str(f)

# create the sorted list
sorted_pft_files = []
for model in model_list:
    if model in model_files:
        sorted_pft_files.append(model_files[model])
    else:
        print(f"Warning: No file found for model {model}")
        sorted_pft_files.append(None)

for x  in sorted_pft_files: 
    print(x)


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


# In[32]:


allveg_sd = get_sd_pft('allveg', sorted_pft_files, AI)
woody_sd = get_sd_pft('woody_allveg', sorted_pft_files, AI)
nonwoody_sd = get_sd_pft('nonwoody_allveg', sorted_pft_files, AI)
c4grass_sd = get_sd_pft('c4grass', sorted_pft_files, AI)
c3grass_sd = get_sd_pft('c3grass', sorted_pft_files, AI)
crop_sd = get_sd_pft('allcrop', sorted_pft_files, AI)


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


allveg_mean = get_mean_pft('allveg', sorted_pft_files, AI)
woody_mean = get_mean_pft('woody_allveg', sorted_pft_files, AI)
nonwoody_mean = get_mean_pft('nonwoody_allveg', sorted_pft_files, AI)
c4grass_mean = get_mean_pft('c4grass', sorted_pft_files, AI)
c3grass_mean = get_mean_pft('c3grass', sorted_pft_files, AI)
allcrop_mean = get_mean_pft('allcrop', sorted_pft_files, AI)
allgrass_mean  = get_mean_pft('allgrass', sorted_pft_files, AI)


# In[37]:


df_mean_woody_sddiff = get_df('Woody Fractional Mean', woody_mean,r'$\Delta SD\ (\mathrm{Model} - \mathrm{DryFlux})$', sd_diff, AI, gpp_source, model_list, dry_area)
df_mean_c4grass_sddiff = get_df('C4 grass Fractional Mean', c4grass_mean, r'$\Delta SD\ (\mathrm{Model} - \mathrm{DryFlux})$', sd_diff, AI, gpp_source, model_list, dry_area)
df_mean_c3grass_sddiff = get_df('C3 grass Fractional Mean', c3grass_mean, r'$\Delta SD\ (\mathrm{Model} - \mathrm{DryFlux})$', sd_diff, AI, gpp_source, model_list, dry_area)
df_mean_grass_sddiff = get_df('Grass Fractional Mean', allgrass_mean, r'$\Delta SD\ (\mathrm{Model} - \mathrm{DryFlux})$', sd_diff, AI, gpp_source, model_list, dry_area)


# In[38]:


# Define the GPP source order and colors
gpp_source_order = [
    'CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 
    'JSBACH', 'JULES', 'ORCHIDEE', 'VISIT', 'YIBs', 
    'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'OCN', 'SDGVM'
]

# Define colors for each model in gpp_source_order: first 10 in brown hues, last 5 in blue hues
colors = sns.color_palette("copper_r", 10) + sns.color_palette("Blues", 5)
model_colors = dict(zip(gpp_source_order, colors))


# In[39]:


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
rap_woody = np.ma.mean(cover_types["woody"], axis=0)
rap_grass = np.ma.mean(cover_types["nonwoody"], axis=0)



# In[40]:


modis_fn = glob.glob('/Users/rpervin/OneDrive - Indiana University/Research Projects/Evaluation_TRENDY_GPP/Data/FractionalCover/MODIS_VCF_Global_2001_2016/*')
for f in modis_fn: 
    print(f)


# In[41]:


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
mod_woody = np.ma.mean(cover_types["woody"], axis=0)
mod_nonwoody = np.ma.mean(cover_types["nonwoody"], axis=0)


# In[42]:


def compute_dryland_weighted_stats(cover_dict, dry_area_mask):
    """
    Computes area-weighted mean and weighted standard deviation for cover datasets in dryland areas.
    
    Parameters
    ----------
    cover_dict : dict
        Dictionary of cover arrays, e.g. {
            'mod_woody': mod_woody,
            'mod_nonwoody': mod_nonwoody,
            'rap_woody': rap_woody,
            'rap_grass': rap_grass
        }
    dry_area_mask : np.ndarray
        Array containing cell area values for drylands and NaN/masked/0 elsewhere.
        
    Returns
    -------
    dict
        Dictionary containing {'mean': float, 'std': float, 'minus_1sd': float, 'plus_1sd': float} for each key.
    """
    # 1. Identify valid dryland pixels (where dry_area is finite and > 0)
    # Handles both NumPy masked arrays and regular arrays with NaNs
    if np.ma.is_masked(dry_area_mask):
        valid_mask = ~dry_area_mask.mask & (dry_area_mask.data > 0) & np.isfinite(dry_area_mask.data)
        area_flat = dry_area_mask.data[valid_mask]
    else:
        valid_mask = np.isfinite(dry_area_mask) & (dry_area_mask > 0)
        area_flat = dry_area_mask[valid_mask]

    # Total dryland area for normalization
    total_area = np.sum(area_flat)

    results = {}

    # 2. Compute stats for each cover variable
    for name, data in cover_dict.items():
        # Handle masked array vs ndarray for cover variables
        if np.ma.is_masked(data):
            data_valid_mask = valid_mask & ~data.mask
        else:
            data_valid_mask = valid_mask & np.isfinite(data)

        # Extract 1D valid values & matching cell areas
        vals = data[data_valid_mask]
        weights = dry_area_mask[data_valid_mask] if not np.ma.is_masked(dry_area_mask) else dry_area_mask.data[data_valid_mask]

        # Area-Weighted Mean: sum(val * area) / sum(area)
        weighted_mean = np.average(vals, weights=weights)

        # Area-Weighted Standard Deviation: sqrt( sum(area * (val - mean)^2) / sum(area) )
        variance = np.average((vals - weighted_mean) ** 2, weights=weights)
        weighted_std = np.sqrt(variance)

        # Bounds for plotting shades (+/- 1 SD)
        minus_1sd = weighted_mean - weighted_std
        plus_1sd = weighted_mean + weighted_std

        results[name] = {
            'mean': weighted_mean,
            'std': weighted_std,
            'minus_1sd': minus_1sd,
            'plus_1sd': plus_1sd
        }

    return results

# ==========================================
# EXECUTION CALL
# ==========================================

# Pack your cover arrays into a dictionary
cover_data = {
    'mod_woody': mod_woody,
    #'mod_nonwoody': mod_nonwoody,
    'rap_woody': rap_woody,
    'rap_grass': rap_grass
}

# Compute the values
stats_results = compute_dryland_weighted_stats(cover_data, dry_area)

# Quick Inspection Printout
print(f"{'Cover Type':<15} | {'Mean':<10} | {'Std Dev':<10} | {'-1 SD':<10} | {'+1 SD':<10}")
print("-" * 65)
for key, res in stats_results.items():
    print(f"{key:<15} | {res['mean']:<10.4f} | {res['std']:<10.4f} | {res['minus_1sd']:<10.4f} | {res['plus_1sd']:<10.4f}")


# In[43]:


def format_stats_to_fractions(stats_results):
    """
    Converts stats results from percentage to fraction (0 to 1)
    and clips negative -1 SD values to 0.0.
    """
    fraction_results = {}
    
    for key, res in stats_results.items():
        # Scale to fraction
        mean_frac = res['mean'] / 100.0 if res['mean'] > 1.0 else res['mean']
        std_frac = res['std'] / 100.0 if res['std'] > 1.0 else res['std']
        
        # Calculate bounds and clip lower bound at 0.0
        minus_1sd = max(0.0, mean_frac - std_frac)
        plus_1sd = min(1.0, mean_frac + std_frac)
        
        fraction_results[key] = {
            'mean': mean_frac,
            'std': std_frac,
            'minus_1sd': minus_1sd,
            'plus_1sd': plus_1sd
        }
        
    return fraction_results

# Convert your existing stats
fraction_stats = format_stats_to_fractions(stats_results)

# Print updated results table
print(f"{'Cover Type':<15} | {'Mean':<10} | {'Std Dev':<10} | {'-1 SD':<10} | {'+1 SD':<10}")
print("-" * 65)
for key, res in fraction_stats.items():
    print(f"{key:<15} | {res['mean']:<10.4f} | {res['std']:<10.4f} | {res['minus_1sd']:<10.4f} | {res['plus_1sd']:<10.4f}")


# In[44]:


def plot_mean_cover_vs_gpp(df, cover_col, gpp_metric_col, model_col='Models', threshold=0.5, ax=None, xlabel='', ylabel=''):
    """
    Plot area-weighted means of PFT cover vs GPP metrics and return regression stats (R^2, slope).
    """
    # Filter for cells where cover_col is greater than the threshold
    df_high_cover = df[df[cover_col] > threshold].copy()

    # --- AREA WEIGHTED CALCULATION ---
    def get_weighted_stats(group):
        weights = group['Area']
        # Weighted Average: sum(val * area) / sum(area)
        wm_cover = np.average(group[cover_col], weights=weights)
        wm_gpp = np.average(group[gpp_metric_col], weights=weights)
        
        # Standard deviation (unweighted spread for error bars)
        std_cover = group[cover_col].std()
        std_gpp = group[gpp_metric_col].std()
        
        # Total area for circle scaling
        total_area = group['Area'].sum()
        
        return pd.Series({
            'mean_cover': wm_cover,
            'mean_gpp_metric': wm_gpp,
            'std_cover': std_cover,
            'std_gpp_metric': std_gpp,
            'total_area': total_area
        })

    # Apply the weighted calculation to each model
    model_stats = df_high_cover.groupby(model_col).apply(get_weighted_stats).reset_index()

    cover_values = []
    gpp_values = []

    # Scaling factor for the circles
    area_scale = 1000 / model_stats['total_area'].mean() if not model_stats.empty else 1

    for model in gpp_source_order:
        if model in model_stats[model_col].values:
            model_data = model_stats[model_stats[model_col] == model]
            
            # Extract x and y coordinates
            x_val = model_data['mean_cover'].values[0]
            y_val = model_data['mean_gpp_metric'].values[0]
            
            # Weighted position and total area size
            if ax is not None:
                ax.scatter(
                    x_val, y_val, 
                    s=model_data['total_area'] * area_scale, 
                    color=model_colors[model], label=model,
                    alpha=0.8, linewidths=1.5, edgecolors='black', zorder=3
                )
                
                # Error bars
                ax.errorbar(
                    x_val, y_val, 
                    xerr=model_data['std_cover'], yerr=model_data['std_gpp_metric'], 
                    color=model_colors[model], alpha=0.3, zorder=2, capsize=0
                )
            
            cover_values.append(x_val)
            gpp_values.append(y_val)

    # Linear Regression on the plotted circle positions
    r_squared = None
    slope = None
    if len(cover_values) > 1:
        slope, intercept, r_value, p_value, std_err = stats.linregress(cover_values, gpp_values)
        r_squared = r_value ** 2

    if ax is not None:
        ax.set_xlabel(xlabel, fontsize=24)
        ax.set_ylabel(ylabel, fontsize=20)
        ax.axhline(0, color='black', linestyle='--', linewidth=1.5, alpha=0.7)

        # Axis limits
        if threshold < 0.5:
            ax.set_xlim(0, 1)
            ax.set_ylim(-0.15, 0.25) # Adjusted for Delta SD range
        else:
            ax.set_xlim(0.5, 1)

    # Returns exact R^2 and Slope calculated directly from the plotted points
    return r_squared, slope


def create_figure_without_inset_plots(
    df_mean_c4grass, 
    df_mean_c3grass, 
    df_mean_grass, 
    df_mean_woody, 
    fraction_stats,  # Dictionary containing the calculated dryland cover stats
    gpp_metric_col='Slope', 
    threshold_inset=0.5
):
    fig, axs = plt.subplots(2, 2, figsize=(28, 18))
    
    # Adjust spacing
    fig.subplots_adjust(hspace=0.08, wspace=0.08, right=0.82, left=0.1, bottom=0.12)

    datasets = [
        ('a', df_mean_woody, 'Woody Fractional Mean', 'a) Woody fCover'),
        ('b', df_mean_grass, 'Grass Fractional Mean', 'b) Grass fCover'),
        ('c', df_mean_c3grass, 'C3 grass Fractional Mean', 'c) C3 Grass fCover'),
        ('d', df_mean_c4grass, 'C4 grass Fractional Mean', 'd) C4 Grass fCover')
    ]

    # Style Settings for Background Shades & Dashed Mean Lines
    modis_shade_color = '#D3D3D3'  # Light Grey for MODIS VCF
    rap_shade_color   = '#D8BFD8'  # Soft Thistle/Light Purple for RAP
    shade_alpha       = 0.25

    modis_line_color  = '#4A4A4A'  # Charcoal/Dark Grey for MODIS VCF
    rap_line_color    = '#6A006A'  # Dark Purple for RAP
    mean_linestyle    = (0, (6, 6)) # Loose long-dash pattern

    print("\n--- REGRESSION SLOPE RESULTS ---")

    for i, (ax, (key, df, cover_col, title_text)) in enumerate(zip(axs.flatten(), datasets)):
        
        # --- SUBPLOT A: WOODY COVER (Full-Height MODIS VCF & RAP Woody) ---
        if key == 'a' and fraction_stats is not None:
            if 'mod_woody' in fraction_stats:
                mod_w = fraction_stats['mod_woody']
                ax.axvspan(
                    mod_w['minus_1sd'], mod_w['plus_1sd'], 
                    color=modis_shade_color, alpha=shade_alpha, zorder=1
                )
                ax.axvline(
                    mod_w['mean'], 
                    color=modis_line_color, linestyle=mean_linestyle, linewidth=2.5, zorder=1.5
                )

            if 'rap_woody' in fraction_stats:
                rap_w = fraction_stats['rap_woody']
                ax.axvspan(
                    rap_w['minus_1sd'], rap_w['plus_1sd'], 
                    color=rap_shade_color, alpha=shade_alpha, zorder=1
                )
                ax.axvline(
                    rap_w['mean'], 
                    color=rap_line_color, linestyle=mean_linestyle, linewidth=2.5, zorder=1.5
                )

        # --- SUBPLOT B: GRASS COVER (Full-Height RAP Grass only) ---
        elif key == 'b' and fraction_stats is not None:
            if 'rap_grass' in fraction_stats:
                rap_g = fraction_stats['rap_grass']
                ax.axvspan(
                    rap_g['minus_1sd'], rap_g['plus_1sd'], 
                    color=rap_shade_color, alpha=shade_alpha, zorder=1
                )
                ax.axvline(
                    rap_g['mean'], 
                    color=rap_line_color, linestyle=mean_linestyle, linewidth=2.5, zorder=1.5
                )

        # Execute scatter plotting function & obtain exact regression metrics
        r_squared, slope = plot_mean_cover_vs_gpp(
            df, cover_col=cover_col, gpp_metric_col=gpp_metric_col, 
            threshold=0, ax=ax, xlabel='', ylabel=''
        )

        # Format slope string explicitly to 2 decimal places
        slope_str = f"{slope:.2f}" if slope is not None else "N/A"

        # Print metrics directly to console
        print(f"Subplot {key}) {title_text}: Slope = {slope_str} | R² = {r_squared:.2f}" if r_squared is not None else f"Subplot {key}) {title_text}: N/A")

        # Subplot Title, R^2, and Slope Annotation
        ax.text(0.02, 0.96, title_text, transform=ax.transAxes, ha='left', va='top', fontsize=26, weight='bold')
        
        stat_text = []
        if r_squared is not None:
            stat_text.append(f'$R^2$: {r_squared:.2f}')
        if slope is not None:
            stat_text.append(f'Slope: {slope_str}')
            
        if stat_text:
            ax.text(
                0.02, 0.88, "\n".join(stat_text), 
                transform=ax.transAxes, ha='left', va='top', fontsize=20,
                linespacing=1.3
            )
        
        ax.tick_params(labelsize=20)
        
        # Visibility controls for shared axes
        row, col = divmod(i, 2)
        if row == 0:  # Top row
            ax.tick_params(labelbottom=False)
        if col == 1:  # Right column
            ax.tick_params(labelleft=False)

    print("--------------------------------\n")

    # --- SHARED LABELS ---
    fig.text(0.45, 0.04, 'Area-weighted mean PFT fCover', ha='center', fontsize=32)
    fig.text(
        0.03, 0.5, 
        r'Area-weighted mean $\Delta SD$ (Model $-$ DryFlux) of GPP ($\mathrm{kgC\ m^{-2}\ yr^{-1}}$)', 
        va='center', rotation='vertical', fontsize=32
    )

    # --- LEGEND ---
    # Model circles handles
    handles = [
        plt.Line2D([], [], marker='o', color=model_colors[model], linestyle='', markersize=20) 
        for model in gpp_source_order
    ]
    
    # MODIS VCF and RAP observation handles (Dashed mean line + soft shaded patch)
    modis_handle = plt.Line2D(
        [0], [0], color=modis_line_color, linewidth=2.5, linestyle=mean_linestyle,
        marker='s', markersize=16, markerfacecolor=modis_shade_color, markeredgecolor=modis_line_color
    )
    rap_handle = plt.Line2D(
        [0], [0], color=rap_line_color, linewidth=2.5, linestyle=mean_linestyle,
        marker='s', markersize=16, markerfacecolor=rap_shade_color, markeredgecolor=rap_line_color
    )

    handles.extend([modis_handle, rap_handle])
    legend_labels = list(gpp_source_order) + ['MODIS VCF', 'RAP']

    fig.legend(
        handles, legend_labels, 
        loc='center left', bbox_to_anchor=(0.84, 0.5), 
        fontsize=24, frameon=False
    )
    out_dir = "/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Figures/Paper/"
    plt.savefig(out_dir + "f04.png", dpi=300, bbox_inches="tight")
    plt.show()


create_figure_without_inset_plots(
    df_mean_c4grass_sddiff, 
    df_mean_c3grass_sddiff, 
    df_mean_grass_sddiff, 
    df_mean_woody_sddiff,     
    fraction_stats, 
    gpp_metric_col=r'$\Delta SD\ (\mathrm{Model} - \mathrm{DryFlux})$', 
    threshold_inset = 0.5
)


# In[ ]:





# In[ ]:




