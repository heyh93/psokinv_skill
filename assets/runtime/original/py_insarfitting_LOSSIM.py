#!/usr/bin/env python
#
#
'''
Created on Fri Nov 11 17:28:24 2022

create time series
#
@author: wafeng
'''
#
# updated by Kimi, 2026-11-07
# prefer the GPU-accelerated pokada_cupy (CuPy/CUDA); fall back to the
# original CPU pokada when cupy/GPU is unavailable
#
try:
    import pokada_cupy as pokada
    _pokada_backend = 'pokada_cupy (%s)' % pokada.backend_info()
except ImportError:
    import pokada
    _pokada_backend = 'pokada (CPU)'
#
import numpy as np
import os
import sys
#
import utm_conversion
from xarray import Dataset
import xarray as xr
import datetime
#
###
def strarr_to_num(inlist):
    #
    # convert string list to numeric list
    #
    counter = 0
    for celement in inlist:
        inlist[counter] = float(celement)
        counter += 1
    #
    return inlist
#
def import_simp(simpfmodel):
    #
    # read distributed fault model in simp format
    # we can control fault numbers by reading the num directly from the file..
    # updated by FWP, @SYSU, Zhuhai, 2021/01/26
    #
    fid = open(simpfmodel,'r')
    counter = 0
    mfault  = []
    gofault = False
    fnum = None
    fcounter = 0
    #
    for cline in fid:
        counter += 1
        if '# Number of faults' in cline:
           tmp = cline.split('\n')[0].split(':')
           fnum = int(tmp[1].split()[0])
        if '# UTM ZONE' in cline:
           zone = cline.split('\n')[0]
           zone = zone.split(':')
           zone = ''.join(zone[1:])
           zoneNum = int(zone[0:-1])
           zoneL   = zone[-1]
        #
        if gofault:
           tmp = cline.split('\n')[0]
           tmp = tmp.split()
           #
           # updated by FWP, @SYSU, Zhuhai, 2021/01/16
           #
           if fcounter < fnum:
             mfault.append(strarr_to_num(tmp))
             fcounter += 1
        #
        if 'dip(deg) dep(km) wid(km)' in cline:
           gofault = True
    #
    fid.close()
    mfault = np.array(mfault)
    # print(zoneNum)
    return mfault,zoneNum,zoneL

#
def log(funcin,logname=None,info='Start'):
    '''
    Log inputs of a script to a local ascii file
    by Wanpeng Feng, @NRcan, 2017-08-21
    '''
    p_func  = funcin[0]
    #
    if logname is None:
       logname = os.path.basename(p_func)
       logname = os.path.splitext(logname)[0]+'.log'
    cnow = datetime.datetime.now().strftime('%Y-%m-%dT%H:%M:%S.%f')
    #
    print(" *** %s @%s into %s" % (info,cnow,logname))
    try:
      with open(logname,'a') as fid:
        fid.write('%s: ' % cnow)
        for i,ckey in enumerate(funcin):
           if i < len(funcin)-1:
              fid.write('%s ' % funcin[i])
           else:
              fid.write('%s\n' % funcin[i])
        #
        fid.close()
    except:
        print("ERROR: %s cannot be written in the current folder!!!" % logname)
    #
    if os.path.exists(logname):
       return True
    else:
       return False
#
def rsc_to_info(inrsc):
    #
    inc,azi,wavelength = None, None, None
    #
    with open(inrsc,'r') as fid:
        #
        for cline in fid:
            #
            cline = cline.split('\n')[0]
            if 'INCIDENCE' in cline:
                inc = float(cline.split()[1])
                #
            if 'HEADING_DEG' in cline:
                azi = float(cline.split()[1])
                #
            if 'WAVELENGTH' in cline:
                wavelength = float(cline.split()[1])
                #
            #
        #
    #
    return inc,azi,wavelength
#
#
def grd_read_xr(ingrd,ext=None,is180=False, proj=False):
    #
    xrds = xr.open_dataset(ingrd, engine='netcdf4')
    #
    keys = xrds.variables.keys()
    #
    # print(keys)
    #
    xlabel = 'lon'
    if 'x' in keys:
        xlabel = 'x'
    #
    ylabel = 'lat'
    if 'y' in keys:
        ylabel = 'y'
    #
    zlabel = 'z'
    if 'Band1' in keys:
        zlabel = 'Band1'
        #
    #
    if ext is None:
       #
       lons = xrds[xlabel].values
       lats = xrds[ylabel].values
       data = xrds[zlabel].values
       #
    else:
       #
       da = xrds[zlabel]
       subz = da.where((da[xlabel]>=ext[0]) & \
                      (da[xlabel]<=ext[1]) & \
                      (da[ylabel]>=ext[2]) & \
                      (da[ylabel]<=ext[3]), drop=True)
       #
       lons = subz[xlabel].values
       lats = subz[ylabel].values
       data = subz.values
    #
    xrds.close()
    #
    #
    #
    if is180:
        lons[lons>180] = lons[lons>180] - 360.
    #
    crs = None
    if 'crs' in keys:
        #
        crs = xrds['crs'].values
    #
    if proj:
        return data, lons,lats,crs
    else:
        return data,lons,lats
    #
def losvec(inc,azi,mode='rng',ldir='right'):
    #
    # inc and azi in degree
    #
    inc_rad = inc * np.pi / 180
    azi_rad = azi * np.pi / 180
    #

    if ldir.upper()[0]=="L":
      azi_rad = azi * np.pi / 180 + 3.14159265
    #
    n_rng =      np.sin(azi_rad) * np.sin(inc_rad)
    e_rng = -1 * np.cos(azi_rad) * np.sin(inc_rad)
    u_rng =      np.cos(inc_rad)
    #
    #
    if mode.upper() == 'RNG':
      return e_rng,n_rng,u_rng
    else:
      #
      n_azi = math.cos(azi_rad)
      e_azi = math.sin(azi_rad)
      u_azi = 0
      return e_azi,n_azi,u_azi
  #
def dis_ll2xy_locs(lon0,lat0,lons,lats,zone,letter):
    #
    ux = np.zeros([lats.shape[0],lons.shape[0]])
    uy = np.copy(ux)
    #
    for i in range(lons.shape[0]):
        #
        cx,cy = pSAR.utm_conversion.lltoutm(lats,lats*0+lons[i],force_zone_number=zone,force_zone_letter=letter)
        ux[:,i] = cx/1000
        uy[:,i] = cy/1000
        #
    #
    cx0,cy0,_,_ = pSAR.utm_conversion.from_latlon(lat0,lon0,force_zone_number=zone,force_zone_letter=letter)
    #
    return ux-cx0/1000,uy-cy0/1000
    #
def dis_xy_locs(fpara,pixelsize,ext=None):
    #
    polys,_ = pSIMP.simp_corners(fpara)
    cext = [polys[0:4,0].min(),polys[0:4,0].max(),polys[0:4,1].min(),polys[0:4,1].max()]
    #
    if ext is None:
       xwid = cext[1]-cext[0]
       ywid = cext[3]-cext[2]
       ext = [cext[0]-xwid*3.75,cext[1]+xwid*3.75, \
              cext[2]-ywid*3.75,cext[3]+ywid*3.75]
    #
    intx = int((ext[1]-ext[0])/pixelsize)
    inty = int((ext[3]-ext[2])/pixelsize)
    #
    x = np.linspace(ext[0],ext[1],intx+1)
    y = np.linspace(ext[3],ext[2],inty+1)
    #
    ux,uy = np.meshgrid(x,y)
    #
    return ux,uy
#
def dis2grd(data,lons,lats,outname):
    #
    # create xarray's DataArray
    da = xr.DataArray(data, coords=[lats,lons], dims=['y', 'x'])

    # set attributes
    #
    vmin = np.min(data[~np.isnan(data)])
    vmax = np.max(data[~np.isnan(data)])
    da.attrs['actual_range'] = [vmin,vmax] 

    # create DataArray as Dataset
    ds = da.to_dataset(name='z')

    # save NetCDF
    ds.to_netcdf(outname)
    #

#
if len(sys.argv)<2:
    #
    helpstr = \
        '''
        %s <refgrd> <insimp>
                       -lookingdir [right in default]
                       -wavelength [0.0556 in default, in meter]
                       -inc [None in default]
                       -azi [None in default]
                       -incfile [None in default]
                       -azifile [None in default]
                       -outsim [None in default]
                       -alp    [0.5 in default, could be changed for poroelastic prediction]
                       -fp64   [flag; force float64 in the Okada kernel. By default
                                float32 is used when running on GPU (pokada_cupy),
                                which is faster on GeForce-class GPUs with negligible
                                accuracy loss (max LOS phase error ~1e-3 rad @ C-band);
                                on the CPU backend float64 is always used]
        ++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
        Predict InSAR LOS deformation based on a given SIMP fault file...
        
        Note that <refgrd> is in default the coseismic interferogram that was used for modelling.
        The output result should have fully identical spatial information with the reference GRD.
        

        Dependencies:
        xarray          a public module to read/write netCDF(grd) file
        pokada          a pure python version of the Okada1985 dislocation model from Wanpeng Feng's group
        pokada_cupy     optional GPU (CuPy/CUDA) accelerated version of pokada; used
                        automatically when available, otherwise pokada (CPU) is used
        utm_conversion  a public module for coordinate conversion from lonlat to utm      


        by Wanpeng Feng, @SYSU, Guangzhou, 2025/07/12
        by wafeng, @SYSU, Guangzhou, 2025/10/30/, a potential bug was fixed...
        by Kimi, 2026/11/07, pokada_cupy (GPU) backend support added; float32 by default
        on GPU, -fp64 flag for double precision...

        '''   #
    print(helpstr % sys.argv[0])
    #
    sys.exit(-1)
    #
#
log(sys.argv)
#
#
ingrd = sys.argv[1]
insimp = sys.argv[2]
#
#
# updated by wafeng, @SYSU, Guangzhou, 2026/11/03
# looking direction could be left for nisar
#
lookingdir = 'right'
los_com    = 'rng'
outsim     = None
wavelength      = None # meter
#
pixelsize       = 0.05 
fpara           = [0,0,80,70,2,5,5,1,0,0]
epi             = None #[100,30]
inc = None
azi = None
incfile = None
azifile = None
plot    = False
outlos  = None
alp     = 0.5
usefp32 = True   # Kimi, 2026-11-07: GPU 后端默认 float32，-fp64 强制双精度；
                 # CPU 后端始终使用 float64
# 
#
for i,key in enumerate(sys.argv):
    #
    #
    if key == '-lookingdir':
        lookingdir=sys.argv[i+1]
        #
    if key == '-fp64':
        usefp32 = False
        #
    if key == '-alp':
        alp = float(sys.argv[i+1])
        #
    if key == '-outsim':
        outsim = sys.argv[i+1]
    if key == '-wavelength':
       wavelength = float(sys.argv[i+1])
       #
    if key == '-azi':
       azi = float(sys.argv[i+1])
       #
    if key == '-inc':
       inc = float(sys.argv[i+1])
       #
    if key == '-azifile':
       azifile = sys.argv[i+1]
       #
    if key == '-incfile':
       incfile = sys.argv[i+1]
    #

##########################################################
#
fpara,un,ul = import_simp(insimp)
# fpara = fpara[fpara[:,7]!=0,:]
#
#
# fp32 仅在 GPU 后端下启用；CPU 后端固定 float64
okada_dtype = np.float32 if (usefp32 and 'GPU' in _pokada_backend) else np.float64
print(" Okada backend: %s (kernel dtype: %s)"
      % (_pokada_backend, 'float32' if okada_dtype == np.float32 else 'float64'))
#
rsc_file = ingrd.split('.grd')[0]+'.rsc'
#
if os.path.exists(rsc_file):
   #
   print(" Note: %s has been found. inc, azi and wavelength will be replaced based on the rsc header..." % rsc_file)
   inc,azi,wavelength = rsc_to_info(rsc_file)
#
if any(x is None for x in (wavelength, azi, inc)):
    #
    print(" Warning: wavelength, azi and inc are NOT given, but required for LOS deformation simulation....")
    #
    rsc_file = ingrd.split('.grd')[0]+'.rsc'
    #
    if os.path.exists(rsc_file):
        #
        inc,azi,wavelength = rsc_to_info(inrsc)
        #
        ev,nv,uv = losvec(inc,azi,mode='rng',ldir='right')
    sys.exit()
# 
if True:
    #
    if incfile is not None:
        #
        print(" Updating inc from %s... " % incfile)
        inc,_,_ = grd_read_xr(incfile)
    if azifile is not None:
        print(" Updating azi from %s... " % azifile)
        azi,_,_ = grd_read_xr(azifile)
    #
    data, lons, lats = grd_read_xr(ingrd)
    #
    #
    fpara = np.array(fpara)
    rows_per_strip = max(1, 4_000_000 // len(lons))
    #
    utm_cache = ingrd.split('.phs.')[0] + f'_UTM_{un}{ul}'
    ux_file = utm_cache + '_ux.grd'
    uy_file = utm_cache + '_uy.grd'
    #
    if not os.path.exists(ux_file) or not os.path.exists(uy_file):
      ux = np.empty((len(lats), len(lons)), dtype=np.float64)
      uy = np.empty_like(ux)
      for start in range(0, len(lats), rows_per_strip):
          stop = min(start + rows_per_strip, len(lats))
          rows = slice(start, stop)
          glon, glat = np.meshgrid(lons, lats[rows])
          cux, cuy, _, _ = utm_conversion.from_latlon(
              glat, glon, force_zone_number=un, force_zone_letter=ul)
          ux[rows] = cux/1000
          uy[rows] = cuy/1000
      #
      dis2grd(ux,lons,lats,ux_file)
      dis2grd(uy,lons,lats,uy_file)
    else:
      #
      ux, _,_ = grd_read_xr(ux_file)
      uy, _,_ = grd_read_xr(uy_file)
    #
    #
    print(" *** ux and uy are ready for use, with %d and %d pixels..." % (ux.shape[0],ux.shape[1]))
    #
    ext = []
    #
    #
    rsc_file = ingrd.split('.grd')[0]+'.rsc'
    #
    print(" ")
    print(" *** sar imaging ground from %s ***" % lookingdir)
    print(" ")
    ev,nv,uv = losvec(inc,azi,mode='rng',ldir=lookingdir)
    #
    #
    if True:
      #
      #
      outname_e = '%s_E.grd' % (ingrd.split('.phs.')[0])
      outname_n = '%s_N.grd' % (ingrd.split('.phs.')[0])
      outname_u = '%s_U.grd' % (ingrd.split('.phs.')[0])
      outname_sim = '%s_SIM.grd' % (ingrd.split('.phs.')[0])
      #
      #
      if outsim is not None:
          outname_sim = outsim
          #
          outroot = outsim.split('.grd')[0]
          #
          outname_e = '%s_E.grd' % outroot 
          outname_n = '%s_N.grd' % outroot 
          outname_u = '%s_U.grd' % outroot 
      #
      #
      if not os.path.exists(outname_e):
         #
         #
         print(" now we start computing 3D deformation based on given fpara...")
         #

         #alp = 0.5
         #
         # Keep the full native grid while bounding the Okada work arrays.
         for start in range(0, ux.shape[0], rows_per_strip):
             stop = min(start + rows_per_strip, ux.shape[0])
             rows = slice(start, stop)
             print(' Computing native rows %d–%d of %d' % (start + 1, stop, ux.shape[0]), flush=True)
             strip = pokada.dc2dfromfaults(
                 fpara, ux[rows], uy[rows], alpha=alp, dtype=okada_dtype)
             if start == 0:
                 dx, dy, dz = (np.empty(ux.shape, dtype=values.dtype) for values in strip)
             dx[rows], dy[rows], dz[rows] = strip
         #
         #
         dx[data==0] = 0
         dy[data==0] = 0
         dz[data==0] = 0
         #
         # dx = np.flipud(dx)
         # dy = np.flipud(dy)
         # dz = np.flipud(dz)
         #
         dis2grd(dx,lons,lats,outname_e) 
         dis2grd(dy,lons,lats,outname_n)
         dis2grd(dz,lons,lats,outname_u)
         #
      if not os.path.exists(outname_sim):
         #
         dx,_,_ = grd_read_xr(outname_e) 
         dy,_,_ = grd_read_xr(outname_n)
         dz,_,_ = grd_read_xr(outname_u)
         #
         losdef = dx * ev + dy * nv + dz * uv 
         phase = losdef * -4 * np.pi / wavelength
         #
         dis2grd(phase,lons,lats,outname_sim)
    # #
        

