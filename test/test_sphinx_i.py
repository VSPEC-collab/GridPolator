from astropy import units as u
import matplotlib.pyplot as plt
import numpy as np
import pytest

from GridPolator.builtins import sphinx_i
from GridPolator import config

@pytest.mark.skip()
def test_download():
    sphinx_i._download()

def test_filename():
    assert sphinx_i.get_filename(2000,4.25,-0.5,0.3) == 'Teff_2000.0_logg_4.25_logZ_-0.5_CtoO_0.3.txt'
    wl, fl = sphinx_i.read_spectrum(2000,4.25,-0.5,0.3)
    assert not np.any(np.isnan(wl))
    assert not np.any(np.isnan(fl))
    plt.plot(wl,fl)
    plt.xscale('log')
    plt.yscale('log')
    plt.show()

if __name__ == '__main__':
    test_filename()