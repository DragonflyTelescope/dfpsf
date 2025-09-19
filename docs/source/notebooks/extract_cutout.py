from astropy.io import fits
from astropy.wcs import WCS
from astropy.nddata import Cutout2D



def fits_cutout(filename, position, size):
    """
    Extract a cutout from a FITS file while preserving WCS information.

    Parameters:
    -----------
    filename : str
        Path to the FITS file
    position : tuple or Astropy SkyCoord
        Central position of the cutout in pixels (x, y) or sky coordinates
    size : tuple or Astropy Quantity
        Size of the cutout in pixels (width, height) or angular units

    Returns:
    --------
    cutout : Cutout2D object
        Cutout image with WCS information
    """
    # Open the FITS file
    hdul = fits.open(filename)
    data = hdul[0].data
    header = hdul[0].header

    # Create a WCS object
    wcs = WCS(header)

    # Make the cutout, preserving the WCS information
    cutout = Cutout2D(data, position, size, wcs=wcs)

    # Create a new FITS header with updated WCS
    new_header = header.copy()
    new_header.update(cutout.wcs.to_header())

    # Close the original file
    hdul.close()

    return cutout, new_header