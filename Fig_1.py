#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os, glob
import netCDF4 as nc
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib import colors
import cartopy
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
import matplotlib.patches as mpatches


# In[2]:


def get_lon_lat(num_rows,num_cols,resolution,top_left_y,top_left_x):           # Define the dimensions of the raster dataset
    # Generate the row and column indices
    row = np.arange(num_rows)
    col = np.arange(num_cols)

    # Calculate latitude and longitude for each pixel
    lat = top_left_y - resolution * row
    lon = top_left_x + resolution * col
    return lon,lat


# In[3]:


lon,lat = get_lon_lat(360,720,0.5,90,-180)
loaded      = np.load('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/Dryland/studyarea.npz')
study_area  = np.ma.MaskedArray(loaded['data'], mask=loaded['mask'])


# In[4]:


cl_file = glob.glob('/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Data/*nc')
print(cl_file)


# In[5]:


cl = nc.Dataset(cl_file[0],'r')
var_names=cl.variables.keys() 
print(var_names)
print("Precip units:", cl.variables['Rainf'].units)


# In[6]:


#getting data from 2001 to 2016
tmp =cl.variables['Tair'][((2001-1970)*1):((2017-1970)*1),:,:]
pre =cl.variables['Rainf'][((2001-1970)*1):((2017-1970)*1),:,:]

# ── Compute mean temp and precip over 2001–2016 ───────────────────────────────
mean_tmp = np.nanmean(tmp, axis=0) - 273.15
mean_pre = np.nanmean(pre, axis=0)* 365 * 24 * 3600   

# Apply study area mask to temp and precip
mean_tmp_masked = np.ma.MaskedArray(mean_tmp, mask=study_area.mask)
mean_pre_masked = np.ma.MaskedArray(mean_pre, mask=study_area.mask)


# In[7]:


# ── Compute mean temp and precip over 2001–2016 ───────────────────────────────

sd_pre = np.nanstd(pre, axis=0)* 365 * 24 * 3600   

# Apply study area mask to temp and precip
mean_pre_sd_masked = np.ma.MaskedArray(sd_pre, mask=study_area.mask)


# In[8]:


fig = plt.figure(figsize=(20, 18))

plt.rcParams.update({
    'font.size'        : 24,
    'axes.titlesize'   : 28,
    'axes.labelsize'   : 24,
    'xtick.labelsize'  : 22,
    'ytick.labelsize'  : 22,
    'legend.fontsize'  : 22,
    'figure.titlesize' : 26,
})

proj = ccrs.PlateCarree()

# ── Panel 1: Aridity ──────────────────────────────────────────────────────────
ax1 = fig.add_subplot(2, 2, 1, projection=proj)
cmap_ai = colors.ListedColormap(['#a0522d', '#deb887'])
norm_ai = colors.BoundaryNorm([0.05, 0.2, 0.5], cmap_ai.N)
s1 = ax1.pcolormesh(lon, lat, study_area,
                    cmap=cmap_ai, norm=norm_ai,
                    transform=proj, zorder=1)
ax1.set_xlim(-125, -97)
ax1.set_ylim(15, 55)
ax1.add_feature(cfeature.STATES.with_scale('10m'),
                edgecolor='black', facecolor='none', linewidth=0.6, zorder=2)
ax1.coastlines(zorder=3)
gl1 = ax1.gridlines(draw_labels=True, linestyle='--',
                    xlocs=[-120, -110, -100], ylocs=[20, 30, 40, 50],
                    linewidth=0.4, color='gray', alpha=0.6)
gl1.top_labels    = False
gl1.right_labels  = False
gl1.bottom_labels = False  # Remove x-axis tick labels for top row

# SUBFIGURE LABEL a)
ax1.text(0.01, 0.96, 'a)', transform=ax1.transAxes, fontsize=30, zorder=5)

arid_patch      = mpatches.Patch(color='#a0522d', label='Arid (0.05–0.2)')
semi_arid_patch = mpatches.Patch(color='#deb887', label='Semi-arid (0.2–0.5)')

ax1.legend(handles=[arid_patch, semi_arid_patch],
           loc='lower left',
           fontsize=22,
           framealpha=0.9,
           edgecolor='gray',
           title='AI Range',
           title_fontsize=24)

# ── Panel 2: Mean Temperature ─────────────────────────────────────────────────
ax2 = fig.add_subplot(2, 2, 2, projection=proj)
s2 = ax2.pcolormesh(lon, lat, mean_tmp_masked,
                    cmap='Oranges',
                    transform=proj, zorder=1)
ax2.set_xlim(-125, -97)
ax2.set_ylim(15, 55)
ax2.add_feature(cfeature.STATES.with_scale('10m'),
                edgecolor='black', facecolor='none', linewidth=0.6, zorder=2)
ax2.coastlines(zorder=3)
gl2 = ax2.gridlines(draw_labels=True, linestyle='--',
                    xlocs=[-120, -110, -100], ylocs=[20, 30, 40, 50],
                    linewidth=0.4, color='gray', alpha=0.6)
gl2.top_labels    = False
gl2.right_labels  = False
gl2.left_labels   = False  # Remove y-axis tick labels for right column
gl2.bottom_labels = False  # Remove x-axis tick labels for top row

# SUBFIGURE LABEL b)
ax2.text(0.01, 0.96, 'b)', transform=ax2.transAxes, fontsize=30, zorder=5)

axins2 = inset_axes(ax2, width="5%", height="100%", loc='right', borderpad=-3)
cbar2 = fig.colorbar(s2, cax=axins2, label='Mean Annual Temperature (°C)', extend='max')
cbar2.ax.tick_params(size=0)

# ── Panel 3: Mean Precipitation ───────────────────────────────────────────────
ax3 = fig.add_subplot(2, 2, 3, projection=proj)
s3 = ax3.pcolormesh(lon, lat, mean_pre_masked,
                    cmap='Blues', vmax=1000,
                    transform=proj, zorder=1)
ax3.set_xlim(-125, -97)
ax3.set_ylim(15, 55)
ax3.add_feature(cfeature.STATES.with_scale('10m'),
                edgecolor='black', facecolor='none', linewidth=0.6, zorder=2)
ax3.coastlines(zorder=3)
gl3 = ax3.gridlines(draw_labels=True, linestyle='--',
                    xlocs=[-120, -110, -100], ylocs=[20, 30, 40, 50],
                    linewidth=0.4, color='gray', alpha=0.6)
gl3.top_labels   = False
gl3.right_labels = False

# SUBFIGURE LABEL c)
ax3.text(0.01, 0.96, 'c)', transform=ax3.transAxes, fontsize=30, zorder=5)

axins3 = inset_axes(ax3, width="5%", height="100%", loc='right', borderpad=-3)
cbar3  = fig.colorbar(s3, cax=axins3, label='Mean Annual Precipitation (mm)', extend='max')
cbar3.ax.tick_params(size=0)

# ── Panel 4: Precipitation Standard Deviation ──────────────────────────────────
ax4 = fig.add_subplot(2, 2, 4, projection=proj)
s4 = ax4.pcolormesh(lon, lat, mean_pre_sd_masked,
                    cmap='YlGnBu',
                    transform=proj, zorder=1)
ax4.set_xlim(-125, -97)
ax4.set_ylim(15, 55)
ax4.add_feature(cfeature.STATES.with_scale('10m'),
                edgecolor='black', facecolor='none', linewidth=0.6, zorder=2)
ax4.coastlines(zorder=3)
gl4 = ax4.gridlines(draw_labels=True, linestyle='--',
                    xlocs=[-120, -110, -100], ylocs=[20, 30, 40, 50],
                    linewidth=0.4, color='gray', alpha=0.6)
gl4.top_labels   = False
gl4.right_labels = False
gl4.left_labels  = False  # Remove y-axis tick labels for right column

# SUBFIGURE LABEL d)
ax4.text(0.01, 0.96, 'd)', transform=ax4.transAxes, fontsize=30, zorder=5)

axins4 = inset_axes(ax4, width="5%", height="100%", loc='right', borderpad=-3)
cbar4  = fig.colorbar(s4, cax=axins4, label='Annual Precipitation SD (mm)', extend='max')
cbar4.ax.tick_params(size=0)

plt.tight_layout()
plt.subplots_adjust(left=0.05, right=0.80, wspace=0.2, hspace=0.1)

out_dir = "/Users/rubayapervin/OneDrive - Texas A&M University/Research/Evaluation_TRENDY_GPP/Figures/Paper/"
plt.savefig(out_dir + "f01.png", dpi=300, bbox_inches="tight")
plt.show()


# In[ ]:




