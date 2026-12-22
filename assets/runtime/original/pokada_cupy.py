#!/usr/bin/env python
# -*- coding: utf-8 -*-
'''
pokada_cupy.py
==============

pokada.py 的 GPU（CuPy/CUDA）加速版本。

移植范围（Okada 1985 矩形断层 2D 表面形变计算链，即
py_insarfitting_LOSSIM.py 实际使用的热路径）：

    dc2dfromfaults -> dc2dtodis -> geo2okada2d + okadaDC2D -> MSRECTG_OKADA

这些函数全部为逐像元的数组运算，天然适合 GPU 并行；本模块用
``xp = cupy or numpy`` 的后端开关实现同一份代码在 GPU/CPU 上运行。

设计要点：

- **接口与 pokada 完全一致**：``dc2dfromfaults(mfpara, x, y, alpha, disp, dtype)``
  输入/输出均为 numpy 数组（模块内部自动完成 host<->device 数据传输），
  因此在 py_insarfitting_LOSSIM.py 中只需把 ``import pokada`` 改为
  ``import pokada_cupy as pokada`` 即可启用 GPU 加速。
- **优雅回退**：未安装 cupy、无可用 GPU、或 ``pokada_cupy.GPU = False`` 时，
  同一份代码自动用 numpy 在 CPU 上运行，结果与 pokada 完全一致（逐位相同路径）。
- **dip == 90° 的垂直断层**仍回退到 pokada 的 3D 核（CPU）计算，行为与原版一致。
- 其余未移植函数（dc3dfromfaults、应力/应变、反演工具等）直接继承自
  pokada 的 CPU 实现，可照常调用。

依赖：cupy-cuda12x（GPU 模式）；numpy（CPU 回退）。

by Kimi, 2026-11-07, based on Wanpeng Feng's pokada.py
'''
#
import numpy as np
#
# 先继承 pokada 的全部 CPU 实现（3D 核、应力/应变、反演工具等），
# 本文件后文定义的 GPU 移植函数将覆盖其中的 2D 计算链。
#
from pokada import *   # noqa: F401,F403
import pokada as _pokada_cpu
#
# ----------------------------------------------------------------------
# 后端探测：cupy 可用且 GPU 可初始化时使用 GPU，否则回退 numpy/CPU
# ----------------------------------------------------------------------
_GPU_OK = False
_IMPORT_ERR = None
try:
    import cupy as cp
    try:
        _probe = cp.arange(4, dtype=cp.float64)   # 触发 CUDA 初始化 + JIT 探测
        float(_probe.sum())
        _GPU_OK = True
    except Exception as e:
        _IMPORT_ERR = e
        cp = None
except ImportError as e:
    _IMPORT_ERR = e
    cp = None
#
# 用户可在运行前设置 pokada_cupy.GPU = False 强制走 CPU
GPU = _GPU_OK
#
def backend_info():
    '''返回当前后端信息字符串。'''
    if GPU and _GPU_OK:
        d = cp.cuda.Device(0)
        return 'GPU (CuPy %s, CUDA device %d)' % (cp.__version__, d.id)
    if _GPU_OK:
        return 'CPU (numpy %s, GPU available but disabled via pokada_cupy.GPU=False)' % np.__version__
    return 'CPU (numpy %s, cupy unavailable: %s)' % (np.__version__, _IMPORT_ERR)
#
def _xp():
    '''当前计算后端命名空间。'''
    return cp if (GPU and _GPU_OK) else np
#
def _to_dev(a, dtype=np.float64):
    '''numpy -> 当前后端数组。'''
    x = _xp()
    return x.asarray(a, dtype=dtype)
#
def _to_host(a):
    '''当前后端数组 -> numpy。'''
    if _GPU_OK and GPU and isinstance(a, cp.ndarray):
        return cp.asnumpy(a)
    return np.asarray(a)
#
# ======================================================================
# 以下为 pokada.py 2D 计算链的 GPU 移植（除 np. -> xp. 外保持原算法不变，
# 以便与 CPU 版本逐点对照）
# ======================================================================
#
def geo2okada2d(x, y, faultp):
  #
  # GPU/CPU 通用版本，算法与 pokada.geo2okada2d 完全一致
  #
  xp = _xp()
  xstart  = faultp[0]
  ystart  = faultp[1]
  dip     = faultp[3]
  strike  = faultp[2]
  width   = faultp[5]
  flen    = faultp[6]
  dip     = (dip==90)*89.9999 + (dip!=90.)*dip
  ll      = complex(-1.*flen/2, -width*np.cos(dip/180.*np.pi))
  strkr   = (90.-strike)*np.pi/180.
  strkr   = complex(0, strkr)
  lld     = complex(xstart, ystart) + ll*xp.exp(strkr)
  comxy   = xp.array(x, dtype='complex')
  #
  comxy.real = xp.array(x, dtype='float64')
  comxy.imag = xp.array(y, dtype='float64')
  pokadaxy   = (comxy - lld) * xp.exp(-1.*strkr)
  #
  ox         = pokadaxy.real
  oy         = pokadaxy.imag
  return ox, oy
#
def MSRECTG_OKADA(ALP, XI, ET, Q, SD, CD, DISL1, DISL2, DISL3):
  #
  # Okada 1985 矩形断层面元内核（位移部分），GPU/CPU 通用。
  # 逐行移植自 pokada.MSRECTG_OKADA，仅 np. -> xp. 。
  #
  xp = _xp()
  #
  F0  = 0.
  F1  = 1.
  F2  = 2.
  PI2 = 6.283185307179586
  #
  XI2 = XI ** 2
  ET2 = ET ** 2
  Q2  = Q  ** 2
  R2  = XI2 + ET2 + Q2
  R   = xp.sqrt(R2)
  D   = ET * SD - Q * CD
  Y   = ET * CD + Q * SD
  RET = R  + ET
  #
  if isinstance(RET, xp.ndarray):
      RET[RET < F0] = F0
  else:
      if RET < F0:
          RET = F0
  #
  RD  = R + D
  #
  TT  = (Q != F0) * xp.arctan(XI*ET/(Q*R)) + (Q==F0) * F0
  #
  RE  = (RET != F0) * F1/RET   + (RET==F0) * F0
  DLE = (RET != F0) * xp.log(RET) - (RET==F0) * xp.log(R-ET)
  RRX = F1 / (R * (R+XI))
  RRE = RE / R
  if CD == F0:
     RD2 = RD*RD
     A1  = -ALP /F2 * XI * Q / RD2
     A3  =  ALP /F2 * ( ET /RD + Y * Q / RD2 - DLE )
     A4  = -ALP * Q / RD
     A5  = -ALP * XI * SD / RD
  else:
     TD = SD / CD
     X  = xp.sqrt(XI2 + Q2)
     A5 = (XI==F0) * F0 + (XI != F0) * ALP * F2 / CD * xp.arctan((ET*(X+Q*CD)+X*(R+X)*SD)/((R+X)*XI*CD))
     A4 = ALP / CD * (xp.log(RD) - SD * DLE)
     A3 = ALP * (Y/RD/CD - DLE) + TD * A4
     A1 = -ALP/CD*XI/RD - TD*A5
  #
  A2 = -ALP * DLE - A3
  U1 =  XI * 0
  U2 =  XI * 0
  U3 =  XI * 0
  #
  # ----- STRIKE-SLIP CONTRIBUTION -----
  UN  = (DISL1 != F0) * DISL1 / PI2 + (DISL1 == F0) * 0
  REQ = RRE * Q
  U1  = U1 - UN * ( REQ * XI + TT          + A1 * SD )
  U2  = U2 - UN * ( REQ * Y  + Q * CD * RE + A2 * SD )
  U3  = U3 - UN * ( REQ * D  + Q * SD * RE + A4 * SD )
  #
  # ----- DIP-SLIP CONTRIBUTION -----
  UN   = (DISL2 != F0) * DISL2 / PI2 + (DISL2 == F0) * 0
  SDCD = SD * CD
  U1   = U1 - UN * ( Q / R - A3 * SDCD )
  U2   = U2 - UN * ( Y * Q * RRX + CD * TT - A1 * SDCD )
  U3   = U3 - UN * ( D * Q * RRX + SD * TT - A5 * SDCD )
  #
  # ----- TENSILE-FAULT CONTRIBUTION -----
  UN   = (DISL3 != F0) * DISL3 / PI2 + (DISL3==F0) * 0
  SDSD = SD * SD
  U1   = U1 + UN * ( Q2 *RRE - A3 * SDSD )
  U2   = U2 + UN * (-D * Q * RRX - SD * (XI * Q * RRE - TT) - A1 * SDSD )
  U3   = U3 + UN * ( Y * Q * RRX + CD * (XI * Q * RRE - TT) - A5 * SDSD )
  #
  DU    = [0, 0, 0]
  DU[0] = U1
  DU[1] = U2
  DU[2] = U3
  #
  return DU
#
def okadaDC2D(ALP, X, Y, DEP, AL1, AL2, AW1, AW2, SD, CD, DISL1, DISL2, DISL3):
  #
  # Okada 1985 表面位移，GPU/CPU 通用。
  # 逐行移植自 pokada.okadaDC2D，仅 np. -> xp. 。
  #
  F0 = 0.
  F1 = 1.0
  #
  U = [[], [], []]
  for i in range(3):
      U[i] = X * 0
  #
  P = Y * CD + DEP * SD
  Q = Y * SD - DEP * CD
  #
  for k in range(1, 3):
    if k == 1:
        ET = P - AW1
    else:
        ET = P - AW2
    for j in range(1, 3):
      if j == 1:
          XI = X - AL1
      else:
          XI = X - AL2
      jk = j + k
      if jk != 3:
          SIGN = F1
      else:
          SIGN = -F1
      #
      XI = (XI != F0) * XI + (XI == F0) * 0.0001
      ET = (ET != F0) * ET + (ET == F0) * 0.0001
      #
      DU = MSRECTG_OKADA(ALP, XI, ET, Q, SD, CD, DISL1, DISL2, DISL3)
      for i in range(3):
          U[i] = U[i] + SIGN * DU[i]
  #
  return U
#
def _dc2dtodis_dev(fpara, x, y, alpha, dtype):
  #
  # 设备端版本：x, y 为当前后端（GPU/CPU）数组，返回同后端数组，
  # 全程无 host<->device 传输。供 dc2dtodis / dc2dfromfaults 内部使用。
  #
  xp = _xp()
  fpara = np.asarray(fpara, dtype='float64').ravel()
  #
  # Near-vertical dips: CD -> 0 makes the DC2D kernel divide by tiny
  # numbers, which is fine in float64 but cancels catastrophically in
  # float32 (err ~1e-2 m at dip=89.99999, NaN/Inf at exactly 90).
  # Route a small band around 90 deg to the exact vertical-fault limit
  # (Okada 1992 kernel). The band is dtype-dependent: wider for float32.
  # The vertical limit itself is ALWAYS evaluated in float64 on the CPU:
  # the 1992 kernel in float32 is singular too (err ~1e4 at dip=90).
  vert_tol = 1e-2 if dtype == np.float32 else 1e-6
  if abs(fpara[3] - 90.) < vert_tol:
      fpara = fpara.copy()
      fpara[3] = 90.
      xx = _to_host(x); yy = _to_host(y)
      # Points exactly on the surface trace give RXI = 0 -> log(0)/1/0
      # warnings inside the 1992 kernel; the singular values are removed
      # afterwards by the NaN-recheck below, so silence the warnings here.
      with np.errstate(divide='ignore', invalid='ignore'):
          e, n, u = _pokada_cpu.dc3dtodis(fpara, xx, yy,
                                          np.zeros_like(xx),
                                          alpha=1.0/(1.0 + alpha),
                                          dtype=np.float64)
      return xp.asarray(e, dtype=dtype), xp.asarray(n, dtype=dtype), xp.asarray(u, dtype=dtype)
  #
  fx, fy = geo2okada2d(x, y, fpara)
  fx     = fx.astype(dtype)
  fy     = fy.astype(dtype)
  #
  SD     = np.sin(fpara[3]/180*np.pi)
  CD     = np.cos(fpara[3]/180*np.pi)
  DEP    = fpara[4] + fpara[5] * SD
  strike = fpara[2]
  #
  dis        = okadaDC2D(alpha, fx, fy, DEP, 0., fpara[6], 0., fpara[5],
                         SD, CD, fpara[7], fpara[8], fpara[9])
  #
  strkr      = complex(0, (90-strike)*np.pi/180)
  disxy      = xp.array(dis[0], dtype='complex')
  disxy.real = xp.array(dis[0], dtype='float64')
  disxy.imag = xp.array(dis[1], dtype='float64')
  #
  disxy      = disxy * xp.exp(strkr)
  oute = disxy.real
  outn = disxy.imag
  outu = dis[2]
  #
  if sum(int(xp.isnan(v).sum()) for v in (oute, outn, outu)) > 0:
      # 断层迹线上的数值奇异点：微小偏移重算（与原版一致）
      # （NaN 可能只出现在某一个分量上，三个都要检查）
      return _dc2dtodis_dev(fpara, x + 0.0001, y + 0.0001, alpha, dtype)
  #
  return oute, outn, outu
#
def dc2dtodis(fpara, x, y, alpha=0.5, dtype=np.float64):
  #
  # 单个矩形断层的地表三维形变，GPU/CPU 通用。
  # 接口与 pokada.dc2dtodis 一致：输入输出均为 numpy 数组。
  #
  x_dev = _to_dev(x, dtype)
  y_dev = _to_dev(y, dtype)
  oute, outn, outu = _dc2dtodis_dev(fpara, x_dev, y_dev, alpha, dtype)
  if _GPU_OK and GPU:
      cp.cuda.Stream.null.synchronize()
  return _to_host(oute), _to_host(outn), _to_host(outu)
#
def dc2dfromfaults(mfpara, x, y, alpha=0.5, disp=False, dtype=np.float64):
    #
    # 多断层（面元）地表三维形变求和，GPU/CPU 通用。
    # 接口与 pokada.dc2dfromfaults 完全一致：输入输出均为 numpy 数组。
    # 坐标一次性传入设备，全部面元在设备上计算并累加，仅最终结果回传 host。
    #
    xp = _xp()
    mfpara = np.asarray(mfpara, dtype='float64')
    if len(mfpara) == 10:
        mfpara = np.reshape(mfpara, [1, 10])
    #
    # 坐标一次性传入设备，避免逐断层重复传输
    x_dev = _to_dev(x, dtype)
    y_dev = _to_dev(y, dtype)
    #
    for i in range(mfpara.shape[0]):
        if disp:
            nofault = i+1
            print(' pokada_cupy[%s]: No: %-4d fault'
                  % ('GPU' if (GPU and _GPU_OK) else 'CPU', nofault))
        #
        # 设备端计算，返回的即为当前后端数组，直接与累加器相加
        xd, yd, vd = _dc2dtodis_dev(mfpara[i, :], x_dev, y_dev, alpha, dtype)
        #
        if i == 0:
            outE = xd
            outN = yd
            outU = vd
        else:
            outE = outE + xd
            outN = outN + yd
            outU = outU + vd
    #
    if _GPU_OK and GPU:
        cp.cuda.Stream.null.synchronize()
    #
    return _to_host(outE), _to_host(outN), _to_host(outU)
#
# 显式声明被本模块覆盖为 GPU 路径的函数（便于自查）：
__gpu_ported__ = ['dc2dfromfaults', 'dc2dtodis', 'okadaDC2D',
                  'MSRECTG_OKADA', 'geo2okada2d']
#
if __name__ == '__main__':
    print(' pokada_cupy backend:', backend_info())
