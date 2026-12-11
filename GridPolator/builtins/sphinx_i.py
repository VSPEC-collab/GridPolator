"""
Integrate Aisha's stellar models in to Gridpolator
"""
import gzip
import tarfile
import numpy as np
import requests
from astropy.table import Table
from astropy import units as u
from .cache import GRIDS_PATH
from .. import config


BASE_URL = 'https://zenodo.org/records/11392341/files/SPHINX_MAY2024_CLOUDFREE_UPDATED.tar.gz'
GRID_PATH = GRIDS_PATH / 'sphinx_i'
DOWNLOAD_PATH_GZ = GRID_PATH / 'SPHINX_MAY2024_CLOUDFREE_UPDATED.tar.gz'
DOWNLOAD_PATH_TAR = GRID_PATH / 'SPHINX_MAY2024_CLOUDFREE_UPDATED.tar'
FINAL_PATH = GRID_PATH / 'NEWCORRECTED_CLOUDFREE'

WL_UNIT = u.um
FLUX_UNIT = u.Unit('W m-2 m-1')


ALLOWED_TEFF = np.arange(20,40+1,dtype=int) * 100
ALLOWED_LOGG = np.array(
    [4.0, 4.25, 4.5, 4.75, 5.0, 5.25, 5.5]
)
ALLOWED_LOGZ = np.array([
    -1.0, -0.75, -0.5, -0.25, 0.0, 0.25, 0.5, 0.75, 1.0
])
ALLOWED_C_TO_O = np.array([
    0.3, 0.5, 0.7, 0.9
])

def _download():
    if not GRID_PATH.exists():
        GRID_PATH.mkdir(parents=True)
    with requests.get(
        BASE_URL,
        timeout=30,
        headers = {'User-Agent': config.user_agent},
        stream=True
    ) as r:
        r.raise_for_status()
        with open(DOWNLOAD_PATH_GZ,mode='wb') as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
    with gzip.open(DOWNLOAD_PATH_GZ,'rb') as fgz, open(DOWNLOAD_PATH_TAR, 'wb') as ftar:
        content = fgz.read()
        ftar.write(content)
    DOWNLOAD_PATH_GZ.unlink()
    with tarfile.open(DOWNLOAD_PATH_TAR,mode='r') as t:
        t.extractall(GRID_PATH)
    DOWNLOAD_PATH_TAR.unlink()

def _format(f:float):
    full = f'{f:.2f}'
    left, right = full.split('.')
    if right[1]=='0':
        right = right[0]
    return f'{left}.{right}'

def get_filename(
    teff: float,
    logg: float,
    logz: float,
    c_to_o: float
):
    return f'Teff_{_format(teff)}_logg_{_format(logg)}_logZ_{"+"if logz>=0 else "-"}{_format(logz)}_CtoO_{_format(c_to_o)}.txt'
    
def read_spectrum(
    teff: float,
    logg: float,
    logz: float,
    c_to_o: float
):
    fname = get_filename(teff,logg,logz,c_to_o)
    wl = []
    fl = []
    with open(FINAL_PATH / fname, 'r', encoding='utf-8') as f:
        _ = f.readline()
        _ = f.readline() # the first wl point looks unphysical
        for line in f:
            if len(line.strip()) > 0:
                _w, _f = line.split(' ')
                wl.append(float(_w))
                fl.append(float(_f))
    return np.array(wl).astype(float), np.array(fl).astype(float)