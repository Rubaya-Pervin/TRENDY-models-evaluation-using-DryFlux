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
import xesmf as xe
import xarray as xr
from mpl_toolkits.axes_grid1 import make_axes_locatable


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

#print(TRENDY.shape)
TRENDY = np.ma.masked_values(TRENDY, 2.19e+37)
TRENDY = np.ma.masked_values(TRENDY, 1e+34)
TRENDY = np.ma.masked_values(TRENDY, 1.4600001e+37)
#print(np.ma.min(TRENDY), np.ma.max(TRENDY))
#print(TRENDY.shape)


# In[13]:


#crop mask and gpp data list 
mask_list = [ 'CLASSIC', 'CLM5','IBIS', 'ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPX Bern', 'OCN', 'ORCHIDEE', 'SDGVM', 'VISIT','YIBs']
gpp_source = ['CABLE POP', 'CLASSIC', 'CLM5', 'IBIS', 'ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPJwsl', 'LPX Bern', 'OCN', 'ORCHIDEE', 'SDGVM', 'VISIT', 'YIBs']


# In[14]:


#getting lat lon
TRENDY_gpp_file = TRENDY_gpp_files[0]
file= nc.Dataset(TRENDY_gpp_file,'r')
var_names=file.variables.keys() 
#print(var_names)
dim_names=file.dimensions.keys()
#print(dim_names)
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


# In[22]:


# getting trendy mean gpp
trendy_mean_gpp = np.ma.mean(TRENDY, axis=1)
dryflux_mean_gpp = np.ma.mean(dryflux, axis=0)


# In[23]:


#getting standard deviation
dry_sd =np.ma.std(dryflux, axis=0)
trendy_sd = np.ma.std(TRENDY, axis=1)
trendy_cv = np.ma.std(TRENDY, axis=1)/np.ma.mean(TRENDY, axis=1)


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


# Changing the CWD
os.chdir('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Trendy/V11/burntArea/')
files = glob.glob('*.nc')

model_list = ['CLASSIC', 'CLM5', 'ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPJwsl', 'SDGVM', 'VISIT']


# In[27]:


# Create a mapping from model name to priority based on model_list
priority = {model: idx for idx, model in enumerate(model_list)}

def get_model_name(filename):
    # Extract the model name from the filename
    model_name = filename.split('_')[0]
    # Handle special cases
    if model_name == 'CLM5.0':
        return 'CLM5'
    elif model_name == 'LPJ-GUESS':
        return 'LPJ GUESS'
    elif model_name == 'LPJ':
        return 'LPJwsl'  # Assuming this is what you meant by LPJwsl
    elif model_name == 'ISBA-CTRIP':
        return 'ISBA CTRIP'
    return model_name

# Sort the files based on their position in model_list
sorted_files = sorted(files, key=lambda x: priority[get_model_name(x)])


# In[28]:


area = np.loadtxt('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Area/orch05_grid_area.dat')


# In[29]:


dry_area = get_dryland(AI,area)


# In[30]:


#Getting BA data from BA files
all_ba = []
for mod in sorted_files: 
    file = nc.Dataset(mod,'r')
    ba = file.variables['burntArea'][:]/12
    # Append the result to all_et list
    all_ba.append(ba)


# In[31]:


#As the the data longitude starts from 0 at the begining, we want it at the middle. Therefore we need to shift the data
def shift_x_axis(array,ax=2):
    # Calculate the shift amount
    mid_x_index = array.shape[ax] // 2
    shift_amount = mid_x_index

    # Shift the array along the longitude axis so that the midpoint of the x-axis starts at the beginning
    shifted_array = np.roll(array, -shift_amount, axis=ax)

    return shifted_array


# In[32]:


# lat lon shift for the models where necessary to match GPP alignment 

all_ba[1] = shift_x_axis(all_ba[1], ax=2)
all_ba[4] = shift_x_axis(all_ba[4], ax=2)
all_ba[8] = np.flip(all_ba[8],1)


# In[33]:


#getting lat lon ISBA CTRIP
file= nc.Dataset(sorted_files[2],'r')

#getting lat lon
lat = file.variables['lat_FULL'][:]
lon = file.variables['lon_FULL'][:]


# In[34]:


#global scale to align GPP
#change lat shape
new_lat = np.linspace(-89.5, 89.5, 180)
#changing data array shape
# Step 1: Create the new empty masked array with the desired shape (16, 19, 180, 360)
new_shape = (17, 180, 360)
new_ba = np.ma.masked_all(new_shape)

# Step 2: Find the indices of the original latitudes in the new lat array
lat_indices = np.searchsorted(new_lat, lat)

# Step 3: Fill the new_data array with values from the old data at the correct latitude indices
for i, idx in enumerate(lat_indices):
    new_ba[:, idx, :] = all_ba[2][:, i, :]
all_ba[2] = new_ba


# In[35]:


# ── Target 0.5° grid ──────────────────────────────────────────────────────────
ds_out = xr.Dataset({
    "lat": (["lat"], np.arange(-89.75, 90.0, 0.5)),
    "lon": (["lon"], np.arange(-179.75, 180.0, 0.5)),
})

# ── Model source grid shapes ───────────────────────────────────────────────────
# (time, lat, lon) for each model in all_ba
model_shapes = {
    'CLASSIC':    (17, 180, 360),
    'CLM5':       (17, 192, 288),
    'ISBA-CTRIP': (17, 150, 360),
    'JSBACH':     (17,  96, 192),
    'JULES':      (17, 144, 192),
    'LPJ-GUESS':  (17, 360, 720),
    'LPJwsl':     (17, 360, 720),
    'SDGVM':      (17, 180, 360),
    'VISIT':      (17, 360, 720),
}

# ── Regrid function ────────────────────────────────────────────────────────────
def regrid_ba_conservative(data_3d, src_nlat, src_nlon, model_name):
    """
    Conservatively regrids (time, lat, lon) burnt area to 0.5°.
    Uses conservative_normed — correct for land-masked fractional data.
    """
    # Build source grid coordinates
    lat_src = np.linspace(-90 + 90/src_nlat, 90 - 90/src_nlat, src_nlat)
    lon_src = np.linspace(-180 + 180/src_nlon, 180 - 180/src_nlon, src_nlon)

    # Fill masked values with NaN
    data_filled = np.ma.filled(data_3d.astype(float), np.nan)

    ds_in = xr.Dataset(
        {"burntArea": (["time", "lat", "lon"], data_filled)},
        coords={
            "lat":  lat_src,
            "lon":  lon_src,
            "time": np.arange(data_3d.shape[0]),
        }
    )

    regridder = xe.Regridder(
        ds_in, ds_out,
        method            = "conservative_normed",  # handles land mask/coastlines
        periodic          = True,
        unmapped_to_nan   = True,
        ignore_degenerate = True,
    )

    out = regridder(ds_in["burntArea"]).values   # (time, 360, 720)
    out = np.ma.masked_invalid(out)
    return out

# ── Regrid all models ──────────────────────────────────────────────────────────
all_ba_regridded = []

for i, (model_name, data) in enumerate(zip(model_shapes.keys(), all_ba)):
    src_nlat = data.shape[1]
    src_nlon = data.shape[2]
    ba_05 = regrid_ba_conservative(data, src_nlat, src_nlon, model_name)
    all_ba_regridded.append(ba_05)


# In[36]:


#getting lat lon
file= nc.Dataset(sorted_files[5],'r')

lat = file.variables['latitude'][:]
lon = file.variables['longitude'][:]
lon, lat = np.meshgrid(lon, lat)


# In[37]:


def get_sd_ba(all_ba, AI):
    sd_ba = []  # Initialize an empty list to store the cv results.
    
    # Loop over each file in pft_files
    for idx, mod in enumerate(all_ba):                           
        ba_sd = np.ma.std(mod, axis=0) if mod is not None else None            
        # getting North American Dryland 
        sd = get_dryland(AI,np.flip(ba_sd,0))
        #plt.imshow(sd)
        #plt.show()
        # Append the result to the list (if valid data was found).
        sd_ba.append(sd)
    return sd_ba
def get_mean_ba(all_ba, AI):
    m_ba = []  # Initialize an empty list to store the cv results.
    
    # Loop over each file in pft_files
    for idx, mod in enumerate(all_ba):                          
        ba_m = np.ma.mean(mod, axis=0) if mod is not None else None            
        # getting North American Dryland 
        m = get_dryland(AI,np.flip(ba_m,0))
        #plt.imshow(sd)
        #plt.show()
        # Append the result to the list (if valid data was found).
        m_ba.append(m)
    return m_ba


# In[38]:


ba_sd = get_sd_ba(all_ba_regridded, AI)
ba_m = get_mean_ba(all_ba_regridded, AI)


# In[39]:


def get_df(x_type, x_data, metric_name, metric_data, AI, gpp_source, model_list, dry_area=dry_area):
    df = pd.DataFrame(columns=['Models', x_type, metric_name, 'Aridity', 'Area'])
    models = []
    x_dt = []
    metric_dt = []
    aridity = []
    area = []
    
    for idx, model in enumerate(model_list):
        # Check if the model exists in gpp_source
        if model not in gpp_source:
            print(f"Model {model} not in gpp_source, adding empty values for it.")
            models.append(model)
            aridity.append('No Data')
            x_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue

        gpp_source_index = gpp_source.index(model)

        # Check x_data and metric_data validity
        if idx >= len(x_data) or x_data[idx] is None:
            #print(f"pft_data[{idx}] is None or out of range, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            x_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue
        
        if gpp_source_index >= len(metric_data) or metric_data[gpp_source_index] is None:
            #print(f"metric_data[{gpp_source_index}] is None or out of range, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            x_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue

        # Check if the shape is valid
        if x_data[idx].shape != (360, 720):
            #print(f"pft_data[{idx}] has incorrect shape: {pft_data[idx].shape}, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            x_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue
        
        if metric_data[gpp_source_index].shape != (360, 720):
            #print(f"metric_data[{gpp_source_index}] has incorrect shape: {metric_data[gpp_source_index].shape}, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            x_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue

        # Apply masking
        x_data[idx] = masking(x_data[idx], metric_data[gpp_source_index])
        metric_data[gpp_source_index] = masking(metric_data[gpp_source_index], x_data[idx])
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
                    x_dt.append(x_data[idx][nlat, nlon])
                    metric_dt.append(metric_data[gpp_source_index][nlat, nlon])
                    area.append(dry_area[nlat, nlon])
                elif not test_mask[nlat, nlon] and 0.2 < AI[nlat, nlon] <= 0.5:
                    models.append(model)
                    aridity.append('Semi-Arid')
                    x_dt.append(x_data[idx][nlat, nlon])
                    metric_dt.append(metric_data[gpp_source_index][nlat, nlon])
                    area.append(dry_area[nlat, nlon])
    
    # Ensure consistency across all lists
    min_len = min(len(models), len(aridity), len(x_dt), len(metric_dt), len(area))
    models, aridity, x_dt, metric_dt, area = models[:min_len], aridity[:min_len], x_dt[:min_len], metric_dt[:min_len], area[:min_len]
    
    # Populate DataFrame
    df['Models'] = models
    df['Aridity'] = aridity
    df[x_type] = x_dt
    df[metric_name] = metric_dt
    df['Area'] = area
    
    # Convert to float type
    df[x_type] = df[x_type].astype('float')
    df[metric_name] = df[metric_name].astype('float')
    df['Area'] = df['Area'].astype('float')
    
    return df


# In[40]:


df_sd = get_df('SD(annual burnt area, 2001-2016)', ba_sd, 'SD(annual GPP, 2001-2016)', trendy_sd, AI, gpp_source, model_list, dry_area)
df_m = get_df('CV(annual burnt area, 2001-2016)', ba_m, 'CV(annual GPP, 2001-2016)', trendy_cv, AI, gpp_source, model_list, dry_area)


# In[41]:


# Changing the CWD
os.chdir('/Users/rubayapervin/GFED5/GFED5.1/Ecosystem/')


# In[42]:


files = glob.glob('*.nc')

# Filter and sort to keep files from 2000 to 2016 
keep_files = sorted(
    [
        f for f in files
        if 2000 <= int(f.split('_')[-1].split('.')[0]) <= 2016
    ],
    key=lambda x: int(x.split('_')[-1].split('.')[0])
)

keep_files


# In[43]:


#getting all GFED5 data
GFED5 = []
for mod in keep_files: 
    file = nc.Dataset(mod,'r')
    ba = file.variables['burned_area'][:]
    year_mean = np.mean(ba, axis=0)
    GFED5.append(year_mean)

# Stack all years into one array 
all_years_stack = np.stack(GFED5, axis=0)


# In[44]:


#resize to allign GPP
src_nlat = all_years_stack.shape[1]
src_nlon = all_years_stack.shape[2]
GFED5 = regrid_ba_conservative(all_years_stack, src_nlat, src_nlon, 'GFED5')


# In[45]:


# to match model BA percent, converting total BA to percentage
GFED5_all = (GFED5/np.flip(dry_area,0))*100


# In[46]:


new_ba = all_ba_regridded.copy()
new_ba.append(GFED5_all)


# In[47]:


new_model_list = ['CLASSIC', 'CLM5', 'ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPJwsl', 'SDGVM', 'VISIT', 'GFED5']


# In[48]:


# Changing the CWD to access FireCCI
os.chdir('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Burnt_Area/FireCCI51/')


# In[49]:


#from netCDF4 import Dataset

year_folders = sorted(glob.glob('[0-9][0-9][0-9][0-9]/'))
yearly_maps = []

for folder in year_folders:
    month_data = []
    month_files = sorted(glob.glob(f"{folder}/*.nc"))
    
    for f in month_files:
        with nc.Dataset(f, 'r') as ds:
            month_data.append(ds.variables['burned_area'][0])
    
    # Calculate mean across the 12 months for this year
    # Resulting shape: (720, 1440)
    year_mean = np.mean(month_data, axis=0)
    yearly_maps.append(year_mean)

# Stack all years into one array 
all_years_stack = np.stack(yearly_maps, axis=0)


# In[50]:


#resize to allign GPP
src_nlat = all_years_stack.shape[1]
src_nlon = all_years_stack.shape[2]
FireCCI51 = regrid_ba_conservative(all_years_stack, src_nlat, src_nlon, 'FireCCI51')


# In[51]:


#convert area percentage
FireCCI51_all = (np.flip(FireCCI51,1)/np.flip(dry_area,0))*100
new_ba.append(FireCCI51_all)
new_model_list = ['CLASSIC', 'CLM5', 'ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPJwsl', 'SDGVM', 'VISIT', 'GFED5', 'FireCCI51']


# In[52]:


def ba_sd_plot_individual_cbars(all_ba, model_list, CB_label='SD'):
    fig = plt.figure(figsize=(18, 30))

    model_order = ['CLASSIC', 'CLM5', 'ISBA CTRIP', 'JSBACH', 'JULES',
                   'LPJ GUESS', 'LPJwsl', 'SDGVM', 'VISIT', 'GFED5', 'FireCCI51']

    # Define custom colorbar limits
    custom_limits = {
        'GFED5': 0.1,
        'FireCCI51': 0.1,
        'LPJ GUESS': 0.3
    }

    ncols, nrows = 3, 4
    spec = fig.add_gridspec(nrows=nrows, ncols=ncols,
                            wspace=0.22, hspace=0.12)

    plt.rc('axes', titlesize=35)
    cmap = plt.cm.YlOrRd

    for idx in range(len(model_order)):
        row = idx // ncols
        col = idx % ncols

        ax = fig.add_subplot(spec[row, col],
                             projection=ccrs.PlateCarree())

        ax.coastlines()
        ax.add_feature(cartopy.feature.STATES,
                       edgecolor='black', linewidth=0.5)
        ax.set_extent([-125, -97, 15, 55],
                      crs=ccrs.PlateCarree())

        # Gridlines
        gl = ax.gridlines(draw_labels=True,
                          linestyle='--', alpha=0.4)
        gl.top_labels = gl.right_labels = False
        gl.left_labels = True if col == 0 else False
        gl.bottom_labels = True if (row == nrows - 1 or idx == 10) else False

        ax.set_title(model_order[idx])

        if model_order[idx] in model_list:
            m_idx = model_list.index(model_order[idx])
            data = all_ba[m_idx]

            # Calculate standard deviation
            sd = np.ma.std(data, axis=0)
            processed_data = np.flip(
                get_dryland(AI, np.flip(sd, 0)), 0
            )

            # Assign custom or dynamic vmax
            if model_order[idx] in custom_limits:
                v_max = custom_limits[model_order[idx]]
            else:
                v_max = (
                    np.nanmax(processed_data)
                    if np.nanmax(processed_data) > 0
                    else 0.5
                )

            norm = colors.Normalize(vmin=0, vmax=v_max)

            # Plot
            im = ax.pcolormesh(
                lon, lat, processed_data,
                cmap=cmap, norm=norm,
                transform=ccrs.PlateCarree()
            )

            # Individual colorbar
            cbar = fig.colorbar(
                im, ax=ax, pad=0.08,
                fraction=0.055, extend='max'
            )
            cbar.ax.tick_params(labelsize=22)

            if col == ncols - 1:
                cbar.set_label(f"{CB_label}", fontsize=22)
            else:
                cbar.set_label('')

    # Clean up the empty 12th subplot
    if len(model_order) < (nrows * ncols):
        for empty_idx in range(len(model_order), nrows * ncols):
            fig.add_subplot(spec[empty_idx]).axis('off')

    plt.subplots_adjust(
        left=0.05, right=0.95,
        top=0.95, bottom=0.05
    )
    out_dir = "/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Figures/Paper/"
    plt.savefig(out_dir + "f07.png", dpi=300, bbox_inches="tight")
    plt.show()


# In[53]:


ba_sd_plot_individual_cbars(new_ba, new_model_list, CB_label='SD (annual burnt area %)')


# In[54]:


new_ba_sd = get_sd_ba(new_ba, AI)


# In[55]:


def get_df(x_type, x_data, metric_name, metric_data, AI, gpp_source, model_list, dry_area=dry_area):
    df = pd.DataFrame(columns=['Models', x_type, metric_name, 'Aridity', 'Area'])
    models = []
    x_dt = []
    metric_dt = []
    aridity = []
    area = []
    
    for idx, model in enumerate(model_list):
        # Check if the model exists in gpp_source
        if model not in gpp_source:
            print(f"Model {model} not in gpp_source, adding empty values for it.")
            models.append(model)
            aridity.append('No Data')
            x_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue

        gpp_source_index = gpp_source.index(model)

        # Check x_data and metric_data validity
        if idx >= len(x_data) or x_data[idx] is None:
            print(f"pft_data[{idx}] is None or out of range, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            x_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue
        
        if gpp_source_index >= len(metric_data) or metric_data[gpp_source_index] is None:
            print(f"metric_data[{gpp_source_index}] is None or out of range, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            x_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue

        # Check if the shape is valid
        if x_data[idx].shape != (360, 720):
            print(f"pft_data[{idx}] has incorrect shape: {pft_data[idx].shape}, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            x_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue
        
        if metric_data[gpp_source_index].shape != (360, 720):
            print(f"metric_data[{gpp_source_index}] has incorrect shape: {metric_data[gpp_source_index].shape}, adding empty values for {model}.")
            models.append(model)
            aridity.append('No Data')
            x_dt.append(0)
            metric_dt.append(0)
            area.append(0)
            continue

        # Apply masking
        x_data[idx] = masking(x_data[idx], metric_data[gpp_source_index])
        metric_data[gpp_source_index] = masking(metric_data[gpp_source_index], x_data[idx])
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
                    x_dt.append(x_data[idx][nlat, nlon])
                    metric_dt.append(metric_data[gpp_source_index][nlat, nlon])
                    area.append(dry_area[nlat, nlon])
                elif not test_mask[nlat, nlon] and 0.2 < AI[nlat, nlon] <= 0.5:
                    models.append(model)
                    aridity.append('Semi-Arid')
                    x_dt.append(x_data[idx][nlat, nlon])
                    metric_dt.append(metric_data[gpp_source_index][nlat, nlon])
                    area.append(dry_area[nlat, nlon])
    
    # Ensure consistency across all lists
    min_len = min(len(models), len(aridity), len(x_dt), len(metric_dt), len(area))
    models, aridity, x_dt, metric_dt, area = models[:min_len], aridity[:min_len], x_dt[:min_len], metric_dt[:min_len], area[:min_len]
    
    # Populate DataFrame
    df['Models'] = models
    df['Aridity'] = aridity
    df[x_type] = x_dt
    df[metric_name] = metric_dt
    df['Area'] = area
    
    # Convert to float type
    df[x_type] = df[x_type].astype('float')
    df[metric_name] = df[metric_name].astype('float')
    df['Area'] = df['Area'].astype('float')
    
    return df
def get_df_single_model(x_type, x_data, metric_name, metric_data, AI, model_name, dry_area):
    
    df = pd.DataFrame(columns=['Models', x_type, metric_name, 'Aridity', 'Area'])
    
    models = []
    x_dt = []
    metric_dt = []
    aridity = []
    area = []
    
    # Apply masking exactly like before
    x_data_masked = masking(x_data, metric_data)
    metric_data_masked = masking(metric_data, x_data)
    AI_masked = masking(AI, metric_data_masked)
    dry_area_masked = masking(dry_area, metric_data_masked)
    
    test_mask = np.ma.array(AI_masked).mask
    
    for nlat in range(np.shape(AI_masked)[0]):
        for nlon in range(np.shape(AI_masked)[1]):
            
            if not test_mask[nlat, nlon] and 0.05 <= AI_masked[nlat, nlon] <= 0.2:
                models.append(model_name)
                aridity.append('Arid')
                x_dt.append(x_data_masked[nlat, nlon])
                metric_dt.append(metric_data_masked[nlat, nlon])
                area.append(dry_area_masked[nlat, nlon])
                
            elif not test_mask[nlat, nlon] and 0.2 < AI_masked[nlat, nlon] <= 0.5:
                models.append(model_name)
                aridity.append('Semi-Arid')
                x_dt.append(x_data_masked[nlat, nlon])
                metric_dt.append(metric_data_masked[nlat, nlon])
                area.append(dry_area_masked[nlat, nlon])
    
    df['Models'] = models
    df['Aridity'] = aridity
    df[x_type] = np.array(x_dt, dtype=float)
    df[metric_name] = np.array(metric_dt, dtype=float)
    df['Area'] = np.array(area, dtype=float)
    
    return df


# In[56]:


dryflux_sd = np.ma.std(dryflux, axis = 0)
source = 'GFED5-DryFlux'
df_GFED5_sd = get_df_single_model('SD(annual burnt area, 2001-2016)', new_ba_sd[9], 'SD(annual GPP, 2001-2016)', dryflux_sd, AI, source, dry_area)


# In[57]:


source = 'FireCCI51-DryFlux'
df_FireCCI51_sd = get_df_single_model('SD(annual burnt area, 2001-2016)', new_ba_sd[10], 'SD(annual GPP, 2001-2016)', dryflux_sd, AI, source, dry_area)
#df_FireCCI51_cv = get_df_single_model('CV(annual burnt area, 2001-2016)', FireCCI51_cv, 'CV(annual GPP, 2001-2016)', dryflux_cv, AI, source, dry_area)


# In[58]:


# Stack the new data onto the old data
df_sd_all = pd.concat([df_sd, df_GFED5_sd,df_FireCCI51_sd], axis=0, ignore_index=True)


# In[59]:


def plot_scatter_sd_fit(df, x_col, y_col, aridity_col, model_col, model_order, xlabel=None, ylabel=None, xlim=None, ylim=None):
    """
    Create scatter plots with fit lines for models in model_order. If a model is not available, leave the plot space blank.
    Uses a single shared X and Y label centered across the entire figure.
    """
    ncols = 3
    nrows = (len(model_order) // ncols) + (len(model_order) % ncols > 0)
    
    # Enable sharex and sharey to keep tick values consistent and clean
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(30, 30), sharex=True, sharey=True)
    axes = axes.flatten()

    aridity_colors = {'Arid': 'orange', 'Semi-Arid': 'blue'}

    for idx, model in enumerate(model_order):
        df_model = df[(df[model_col] == model) & (df[x_col] >= 0)]
        
        if not df_model.empty:
            ax = axes[idx]
            sns.scatterplot(data=df_model, x=x_col, y=y_col, ax=ax, color='steelblue', alpha=0.5, edgecolor=None, s=25)
            
            # Linear regression fit line
            slope_line, intercept_line, r_value, p_value, std_err = stats.linregress(df_model[x_col], df_model[y_col])
            print(model, ':', p_value)
            fit_line = slope_line * df_model[x_col] + intercept_line
            ax.plot(df_model[x_col], fit_line, color='darkgrey', linestyle='--', 
                    linewidth=2, alpha=0.6, label='Linear Fit')
            
            r_squared = r_value ** 2
            
            # Annotation & Title
            ax.text(0.05, 0.95, f'$R^2$: {r_squared:.2f}', 
                    transform=ax.transAxes, fontsize=24, verticalalignment='top') 
            ax.set_title(model, fontsize=34)
            
            if xlim: ax.set_xlim(xlim)
            if ylim: ax.set_ylim(ylim)

            # Turn off all individual subplot labels
            ax.set_xlabel('')
            ax.set_ylabel('')

            ax.tick_params(axis='both', which='major', labelsize=20)

            # Legend on the first subplot
            if idx == 0:
                ax.legend(loc='upper right', fontsize=20, frameon=True)

        else:
            axes[idx].axis('off')

    # Turn off unused subplot spaces
    for i in range(len(model_order), len(axes)):
        axes[i].axis('off')

    # --- ADD SINGLE SHARED X AND Y LABELS ---
    if xlabel:
        fig.text(0.5, 0.04, xlabel, ha='center', va='center', fontsize=30)
    if ylabel:
        fig.text(0.04, 0.5, ylabel, ha='center', va='center', rotation='vertical', fontsize=30)

    # Adjust layout to leave room on margins for the common labels
    plt.subplots_adjust(left=0.08, bottom=0.08, right=0.98, top=0.95, wspace=0.15, hspace=0.2)
    out_dir = "/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Figures/Paper/"
    plt.savefig(out_dir + "f08.png", dpi=300, bbox_inches="tight")
    plt.show()

new_model_list = ['CLASSIC', 'CLM5', 'ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPJwsl', 'SDGVM', 'VISIT', 'GFED5-DryFlux', 'FireCCI51-DryFlux']

plot_scatter_sd_fit(df_sd_all, 'SD(annual burnt area, 2001-2016)', 'SD(annual GPP, 2001-2016)', 'Aridity', 'Models', new_model_list, xlabel='SD(annual burnt area, 2001-2016)', ylabel='SD(annual GPP, 2001-2016)')
plot_scatter_sd_fit(df_sd_all, 'SD(annual burnt area, 2001-2016)', 'SD(annual GPP, 2001-2016)', 'Aridity', 'Models', new_model_list, xlabel='SD of annual burnt area (2001-2016)', ylabel=r'$SD\ \mathrm{of\ annual\ GPP}\ (\mathrm{kgC\ m^{-2}\ yr^{-1}},\ 2001-2016)$', xlim = [0,1])


# In[60]:


new_model_list = ['CLASSIC', 'CLM5', 'ISBA CTRIP', 'JSBACH', 'JULES', 'LPJ GUESS', 'LPJwsl', 'SDGVM', 'VISIT', 'GFED5', 'FireCCI51']


# In[61]:


def ba_mean_plot_individual_cbars(all_ba, model_list, CB_label='SD'):
    fig = plt.figure(figsize=(18, 30))
    model_order = ['CLASSIC', 'CLM5', 'ISBA CTRIP', 'JSBACH', 'JULES', 
                   'LPJ GUESS', 'LPJwsl', 'SDGVM', 'VISIT', 'GFED5', 'FireCCI51']
    # Define custom limits at the top of your function
    custom_limits = {
        'GFED5': 0.1,
        'FireCCI51': 0.1,
        'LPJ GUESS': 0.3
    }


    ncols, nrows = 3, 4
    spec = fig.add_gridspec(nrows=nrows, ncols=ncols, wspace=0.3, hspace=0.3)
    
    plt.rc('axes', titlesize=35)
    cmap = plt.cm.YlOrRd

    for idx in range(len(model_order)):
        row = idx // ncols
        col = idx % ncols
        
        ax = fig.add_subplot(spec[row, col], projection=ccrs.PlateCarree())
        ax.coastlines()
        ax.add_feature(cartopy.feature.STATES, edgecolor='black', linewidth=0.5)
        ax.set_extent([-125, -97, 15, 55], crs=ccrs.PlateCarree())

        # Gridlines logic
        gl = ax.gridlines(draw_labels=True, linestyle='--', alpha=0.4)
        gl.top_labels = gl.right_labels = False
        gl.left_labels = True if col == 0 else False
        gl.bottom_labels = True if (row == nrows - 1 or idx == 10) else False

        ax.set_title(model_order[idx])

        if model_order[idx] in model_list:
            m_idx = model_list.index(model_order[idx])
            data = all_ba[m_idx]
            
            # 2. Calculate SD
            m = np.ma.mean(data, axis=0)
            processed_data = np.flip(get_dryland(AI, np.flip(m, 0)), 0)
            
            # 3. Dynamic Normalization (Optional: keep vmin/vmax fixed or dynamic)
            # Using dynamic vmax helps see patterns in low-fire models
            local_vmax = np.nanmax(processed_data) if np.nanmax(processed_data) > 0 else 0.5
            norm = colors.Normalize(vmin=0, vmax=local_vmax)
            
            # Inside the loop:
            if model_order[idx] in custom_limits:
                v_max = custom_limits[model_order[idx]]
            else:
                v_max = np.nanmax(processed_data) if np.nanmax(processed_data) > 0 else 0.5
    
            norm = colors.Normalize(vmin=0, vmax=v_max)
            # --- plot ---
            im = ax.pcolormesh(lon, lat, processed_data, cmap=cmap, norm=norm,
                   transform=ccrs.PlateCarree())        # 5. Add individual colorbar below each subplot
            # We use "fraction" and "pad" to place it tightly under the map
            cbar = fig.colorbar(im, ax=ax,  pad=0.08, fraction=0.046, extend='max')
            cbar.ax.tick_params(labelsize=22)
            if col == ncols - 1:
                cbar.set_label(f"{CB_label}", fontsize=22)
            else:
                cbar.set_label('')

    # Clean up the empty 12th slot
    if len(model_order) < (nrows * ncols):
        for empty_idx in range(len(model_order), nrows * ncols):
            fig.add_subplot(spec[empty_idx]).axis('off')

    plt.subplots_adjust(left=0.05, right=0.95, top=0.92, bottom=0.05)
    out_dir = "/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Figures/Paper/"
    plt.savefig(out_dir + "S3.png", dpi=300, bbox_inches="tight")
    plt.show()


# In[62]:


ba_mean_plot_individual_cbars(new_ba, new_model_list, CB_label='Mean (annual burnt area %, 2001-2016)')


# In[ ]:




