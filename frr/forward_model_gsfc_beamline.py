"""
Forward model a MOXSI image from a 1D spectra
"""
import pathlib
import warnings

import astropy.table
import astropy.units as u
import astropy.wcs
import click
import ndcube
import numpy as np
import tqdm

from astropy.coordinates import SkyCoord
from astropy.utils.exceptions import AstropyUserWarning
from astropy.wcs.utils import wcs_to_celestial_frame
from mocksipipeline.util import stack_components
from mocksipipeline.modeling import convolve_with_response, project_spectral_cube
from overlappy.io import write_overlappogram
from scipy.interpolate import PchipInterpolator
from sunpy.coordinates import get_earth, Helioprojective
from sunpy.map import make_fitswcs_header
from synthesizAR.instruments.util import add_wave_keys_to_header


SHARED_CUBIXSS_DRIVE = pathlib.Path('/Users/wtbarnes/Library/CloudStorage/GoogleDrive-will.t.barnes.work@gmail.com/Shared drives/CubIXSS Data')
X55_DATA_DIR = SHARED_CUBIXSS_DRIVE / 'X55_analysis'
SPOT_SIZE = 4*u.arcsec**2


@u.quantity_input
def cleanup_block_table(block_name, angular_size:u.steradian, x55_spectra, clip_lower_bound=0.65*u.keV,):
    """
    Cleanup an individual X55 spectrum table.
    """
    tab = x55_spectra[x55_spectra['block']==block_name]
    tab = tab[['energy_keV', 'flux_live']]
    tab.rename_columns(('energy_keV', 'flux_live'), ('Energy', 'Flux'))
    tab['Energy'].unit = 'keV'
    tab['Flux'].unit = 'ph / (s keV cm2)'
    tab['Wavelength'] = tab['Energy'].to('Angstrom', equivalencies=u.spectral())
    tab = astropy.table.QTable(tab)
    # Assume angular spot size
    tab['Flux'] /= angular_size.to('steradian')
    # Rescale from per keV to per angstrom
    tab['Flux'] *= np.fabs(np.gradient(tab['Energy']) / np.gradient(tab['Wavelength']))
    # Clip X55 spectra as it is not trusted below this energy
    tab['Flux'] = np.where(tab['Energy']<clip_lower_bound, 0*tab['Flux'].unit, tab['Flux'])
    return tab


@u.quantity_input
def make_spectral_cube(table, plate_scale:u.Unit('arcsec/pixel'), spot_size: u.arcsec, array_size=(30,30)):
    """
    Make an NDCube from a 1D spectra.
    """
    earth_observer = get_earth('2020-01-01')
    ref_coord = SkyCoord(0, 0, unit='arcsec', frame=Helioprojective(observer=earth_observer))
    delta_wave = np.fabs(np.diff(table['Wavelength'])).min().to_value('Angstrom')
    common_wavelength = np.arange(table['Wavelength'].min().to_value('Angstrom'),
                                  table['Wavelength'].max().to_value('Angstrom'),
                                  delta_wave) * u.Angstrom
    wavelength = common_wavelength #table['Wavelength']
    f_interp = PchipInterpolator(table['Energy'].to_value('keV'), table['Flux'].value, extrapolate=True)
    data = f_interp(common_wavelength.to_value('keV', equivalencies=u.spectral())) * table['Flux'].unit
    data_array = np.zeros(wavelength.shape+array_size) * data.unit
    spot_size_pix = np.ceil((spot_size / plate_scale).to_value('pixel')).astype('int')
    # NOTE: This forces the spot size to be even
    spot_size_pix = np.array([1,1], dtype=int)  # np.where(spot_size_pix.value%2, spot_size_pix+1, spot_size_pix)
    data_array[:,
               array_size[0]//2-spot_size_pix[1]//2:array_size[0]//2+spot_size_pix[1]//2+1,
               array_size[1]//2-spot_size_pix[0]//2:array_size[1]//2+spot_size_pix[0]//2+1] = data[:, None, None]
    header = make_fitswcs_header(
        array_size,
        ref_coord,
        scale=plate_scale,
        unit=data.unit,
    )
    header = add_wave_keys_to_header(wavelength, header)
    wcs = astropy.wcs.WCS(header=header)
    return ndcube.NDCube(data_array, wcs=wcs, meta=header)


@click.command()
@click.option('--list-blocks', is_flag=True, help='Print unique X55 block names and exit.')
@click.argument('block_name', nargs=-1, required=False, type=str)
def main(block_name: tuple[str, ...], list_blocks: bool) -> None:
    """Forward model MOXSI images for one or more X55 BLOCK_NAME values."""
    if not block_name and not list_blocks:
        raise click.UsageError('BLOCK_NAME is required unless --list-blocks is specified.')

    x55_blocks = astropy.table.Table.read(X55_DATA_DIR / 'x55_blocks.csv')
    if list_blocks:
        click.echo('BLOCK\tX55_TRUSTED')
        seen_blocks = set()
        for row in x55_blocks:
            name = str(row['block'])
            if name in seen_blocks:
                continue
            seen_blocks.add(name)
            click.echo(f"{name}\t{row['x55_trusted']}")
        return

    from mocksipipeline.instrument.configuration import moxsi_built_spectrogram_slot

    x55_spectra = astropy.table.Table.read(X55_DATA_DIR / 'x55_block_spectra.csv')
    exposure_time = 5 * u.s
    for current_block_name in block_name:
        click.echo(f'Processing MOXSI forward modeled images for {current_block_name}')
        start_time, end_time = x55_blocks[x55_blocks['block'] == current_block_name][0][['utc_start', 'utc_end']]
        # Because the exposure time may not be constant, this is not quite right...
        integration_time = np.diff(astropy.time.Time([start_time, end_time]))[0].to('h')
        spec_table = cleanup_block_table(current_block_name, SPOT_SIZE, x55_spectra)
        spec_cube = make_spectral_cube(spec_table,
                                       moxsi_built_spectrogram_slot.optical_design.spatial_plate_scale,
                                       np.sqrt(SPOT_SIZE))
        observer = wcs_to_celestial_frame(spec_cube.wcs).observer
        for channel in tqdm.tqdm(moxsi_built_spectrogram_slot):
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    'ignore',
                    message='divide by zero encountered.*',
                    category=RuntimeWarning,
                )
                warnings.filterwarnings(
                    'ignore',
                    message='No observer defined on WCS, SpectralCoord will be converted without any velocity frame change',
                    category=AstropyUserWarning,
                    module=r'astropy\.wcs\.wcsapi\.fitswcs',
                )
                warnings.simplefilter('ignore', category=astropy.wcs.FITSFixedWarning)
                instr_cube = convolve_with_response(spec_cube, channel, include_gain=False)
                det_cube = project_spectral_cube(instr_cube,
                                                 channel,
                                                 observer,
                                                 exposure=exposure_time,
                                                 integration=integration_time,
                                                 include_psf=True,
                                                 include_charge_spreading=False,
                                                 apply_gain_conversion=True,
                                                 apply_electron_conversion=True)
            moxsi_image_dir = X55_DATA_DIR / 'moxsi-forward-model' / current_block_name
            moxsi_image_dir.mkdir(parents=True, exist_ok=True)
            filename = moxsi_image_dir / f'{channel.name}_{channel.spectral_order}.fits'
            write_overlappogram(det_cube, filename)
        # NOTE: using an index of 12 to set the reference WCS as the zeroth order.
        combined_overlappogram = stack_components(list(moxsi_image_dir.glob('*.fits')), wcs_index=12)
        write_overlappogram(combined_overlappogram, moxsi_image_dir / 'all_components.fits')


if __name__ == '__main__':
    main()
    