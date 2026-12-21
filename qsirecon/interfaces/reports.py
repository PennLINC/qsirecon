# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""
Interfaces to generate reportlets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


"""

import html
import json
import os.path as op
import time

import matplotlib as mpl
import matplotlib.pyplot as plt
import nibabel as nb
import numpy as np
import pandas as pd
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    Directory,
    File,
    InputMultiObject,
    InputMultiPath,
    SimpleInterface,
    Str,
    TraitedSpec,
    isdefined,
    traits,
)
from nipype.interfaces.mixins import reporting
from scipy.io.matlab import loadmat

from .qc import createB0_ColorFA_Mask_Sprites, createSprite4D

SUBJECT_TEMPLATE = """\
\t<ul class="elem-desc">
\t\t<li>Subject ID: {subject_id}</li>
\t\t<li>Structural images: {anat_summary}</li>
\t\t<li>Diffusion-weighted series: {n_dwi:d}</li>
\t\t<li>Standard output spaces: {std_spaces}</li>
\t\t<li>Non-standard output spaces: {nstd_spaces}</li>
{template_sources}\t\t<li>FreeSurfer reconstruction: {freesurfer_status}</li>
\t</ul>
"""

TEMPLATE_SOURCES_TEMPLATE = """\
\t\t<li>Template-space maps made from one of several inputs:
\t\t\t<ul>
{items}\t\t\t</ul>
\t\t</li>
"""

ABOUT_TEMPLATE = """\t<ul>
\t\t<li>QSIRecon version: {version}</li>
\t\t<li>QSIRecon command: <code>{command}</code></li>
\t\t<li>Date postprocessed: {date}</li>
\t</ul>
</div>
"""

INTERACTIVE_TEMPLATE = """
<script src="https://unpkg.com/vue"></script>
<script src="https://nipreps.github.io/dmriprep-viewer/dmriprepReport.umd.min.js"></script>
<link rel="stylesheet" href="https://nipreps.github.io/dmriprep-viewer/dmriprepReport.css">

<div id="app">
  <demo :report="report"></demo>
</div>

<script>
var report = REPORT
  new Vue({
    components: {
      demo: dmriprepReport
    },
    data () {
      return {
        report
      }
    }
  }).$mount('#app')

</script>
"""


class SummaryOutputSpec(TraitedSpec):
    out_report = File(exists=True, desc='HTML segment containing summary')


class AboutSummaryInputSpec(BaseInterfaceInputSpec):
    version = Str(desc='QSIRecon version')
    command = Str(desc='QSIRecon command')
    # Date not included - update timestamp only if version or command changes


class SummaryInterface(SimpleInterface):
    output_spec = SummaryOutputSpec

    def _generate_segment(self):
        raise NotImplementedError()

    def _run_interface(self, runtime):
        segment = self._generate_segment()
        fname = op.join(runtime.cwd, 'report.html')
        with open(fname, 'w') as fobj:
            fobj.write(segment)
        self._results['out_report'] = fname
        return runtime


class SubjectSummaryInputSpec(BaseInterfaceInputSpec):
    t1w = InputMultiPath(File(exists=True), desc='T1w structural images')
    t2w = InputMultiPath(File(exists=True), desc='T2w structural images')
    subjects_dir = traits.Either(
        Directory,
        None,
        desc='FreeSurfer subjects directory',
    )
    subject_id = Str(desc='Subject ID')
    dwi = InputMultiObject(
        traits.Either(File(exists=True), traits.List(File(exists=True))),
        desc='Preprocessed DWI series',
    )
    std_spaces = traits.List(Str, desc='list of standard spaces')
    nstd_spaces = traits.List(Str, desc='list of non-standard spaces')
    template_sources = traits.List(
        Str,
        desc=(
            'Which preprocessed DWI each template-space output was made from, when '
            'several resolutions of one DWI could have made it'
        ),
    )


class SubjectSummaryOutputSpec(SummaryOutputSpec):
    # This exists to ensure that the summary is run prior to the first ReconAll
    # call, allowing a determination whether there is a pre-existing directory
    subject_id = Str(desc='FreeSurfer subject ID')


class SubjectSummary(SummaryInterface):
    input_spec = SubjectSummaryInputSpec
    output_spec = SubjectSummaryOutputSpec

    def _run_interface(self, runtime):
        if isdefined(self.inputs.subject_id):
            self._results['subject_id'] = self.inputs.subject_id
        return super()._run_interface(runtime)

    def _generate_segment(self):
        if not isdefined(self.inputs.subjects_dir):
            freesurfer_status = 'Not run'
        else:
            freesurfer_status = 'Pre-existing directory'

        anat_parts = []
        if self.inputs.t1w:
            anat_parts.append(f'{len(self.inputs.t1w):d} T1-weighted')
        if self.inputs.t2w:
            anat_parts.append(f'{len(self.inputs.t2w):d} T2-weighted')
        anat_summary = ', '.join(anat_parts) or 'None'

        # Add list of tasks with number of runs
        dwi_series = self.inputs.dwi if isdefined(self.inputs.dwi) else []
        dwi_series = [s[0] if isinstance(s, list) else s for s in dwi_series]

        template_sources = ''
        if self.inputs.template_sources:
            items = ''.join(
                f'\t\t\t\t<li>{html.escape(text)}</li>\n' for text in self.inputs.template_sources
            )
            template_sources = TEMPLATE_SOURCES_TEMPLATE.format(items=items)

        return SUBJECT_TEMPLATE.format(
            subject_id=self.inputs.subject_id,
            anat_summary=anat_summary,
            n_dwi=len(dwi_series),
            std_spaces=', '.join(self.inputs.std_spaces),
            nstd_spaces=', '.join(self.inputs.nstd_spaces),
            template_sources=template_sources,
            freesurfer_status=freesurfer_status,
        )


class AboutSummary(SummaryInterface):
    input_spec = AboutSummaryInputSpec

    def _generate_segment(self):
        return ABOUT_TEMPLATE.format(
            version=self.inputs.version,
            command=self.inputs.command,
            date=time.strftime('%Y-%m-%d %H:%M:%S %z'),
        )


class _InteractiveReportInputSpec(TraitedSpec):
    raw_dwi_file = File(exists=True, mandatory=True)
    processed_dwi_file = File(exists=True, mandatory=True)
    confounds_file = File(exists=True, mandatory=True)
    mask_file = File(exists=True, mandatory=True)
    color_fa = File(exists=True, mandatory=True)
    carpetplot_data = File(exists=True, mandatory=True)
    series_qc_file = File(exists=True, mandatory=True)


class InteractiveReport(SimpleInterface):
    input_spec = _InteractiveReportInputSpec
    output_spec = SummaryOutputSpec

    def _run_interface(self, runtime):
        report = {}
        report['dwi_corrected'] = createSprite4D(self.inputs.processed_dwi_file)

        b0, colorFA, mask = createB0_ColorFA_Mask_Sprites(
            self.inputs.processed_dwi_file, self.inputs.color_fa, self.inputs.mask_file
        )
        report['carpetplot'] = []
        if isdefined(self.inputs.carpetplot_data):
            with open(self.inputs.carpetplot_data) as carpet_f:
                carpet_data = json.load(carpet_f)
            report.update(carpet_data)

        # Load the QC file
        report['qc_scores'] = json.loads(
            pd.read_csv(self.inputs.series_qc_file).to_json(orient='records')
        )[0]

        report['b0'] = b0
        report['colorFA'] = colorFA
        report['anat_mask'] = mask
        report['outlier_volumes'] = []
        report['eddy_params'] = [[i, i] for i in range(30)]
        eddy_qc = {}
        report['eddy_quad'] = eddy_qc
        report['subject_id'] = 'sub-test'
        report['analysis_level'] = 'participant'
        report['pipeline'] = 'qsirecon'
        report['boilerplate'] = 'boilerplate'

        df = pd.read_csv(self.inputs.confounds_file, delimiter='\t')
        translations = df[['trans_x', 'trans_y', 'trans_z']].values
        rms = np.sqrt((translations**2).sum(1))
        fdisp = df['framewise_displacement'].tolist()
        fdisp[0] = None
        report['eddy_params'] = [[fd_, rms_] for fd_, rms_ in zip(fdisp, rms)]

        # Get the sampling scheme
        xyz = df[['grad_x', 'grad_y', 'grad_z']].values
        bval = df['bval'].values
        qxyz = np.sqrt(bval)[:, None] * xyz
        report['q_coords'] = qxyz.tolist()
        report['color'] = _filename_to_colors(df['original_file'])

        safe_json = json.dumps(report)
        out_file = op.join(runtime.cwd, 'interactive_report.json')
        with open(out_file, 'w') as out_html:
            out_html.write(safe_json)
        self._results['out_report'] = out_file
        return runtime


def _filename_to_colors(labels_column, colormap='rainbow'):
    cmap = mpl.cm.get_cmap(colormap)
    labels, _ = pd.factorize(labels_column)
    n_samples = labels.shape[0]
    max_label = labels.max()
    if max_label == 0:
        return [(1.0, 0.0, 0.0)] * n_samples
    labels = labels / max_label
    colors = np.array([cmap(label) for label in labels])
    return colors.tolist()


class _ReconPeaksReportInputSpec(BaseInterfaceInputSpec):
    mif_file = File(exists=True, desc='MRtrix SH (FOD) image')
    fib_file = File(exists=True, desc='DSI Studio fib file')
    odf_file = File(exists=True, desc='4D image of ODF amplitudes')
    directions_file = File(exists=True, desc='.npy file with the directions of odf_file')
    mask_file = File(exists=True, desc='brain mask; peaks and ODFs are drawn inside it')
    background_image = File(
        exists=True,
        desc=(
            'background image on the ODF voxel grid. Required with fib_file. '
            'The mean ODF amplitude is used if it is not set.'
        ),
    )
    odf_rois = File(exists=True, desc='image with ROIs 1, 2, and 3 for the ODF report')
    anat_file = File(
        exists=True,
        desc=(
            'anatomical image aligned to the ODFs (QSIPrep AC-PC T1w or T2w). '
            'If set, it is shown behind the peaks and ODFs instead of background_image.'
        ),
    )
    anat_mask_file = File(exists=True, desc='brain mask of anat_file')
    peak_report = File('peaks_mosaic.png', usedefault=True, desc='name of the peaks report')
    odf_report = File('odfs_mosaic.png', usedefault=True, desc='name of the ODF report')
    peaks_only = traits.Bool(False, usedefault=True, desc='only produce a peak directions report')
    subtract_iso = traits.Bool(
        False,
        usedefault=True,
        desc='subtract isotropic component from ODFs',
    )
    n_cuts = traits.Int(3, usedefault=True, desc='number of slices per axis in the peaks report')
    padding = traits.Int(
        10,
        usedefault=True,
        desc='controls how close to the center of the brain the peak slices are',
    )
    tile_size = traits.Int(800, usedefault=True, desc='size (pixels) of each rendered slice')


class _ReconPeaksReportOutputSpec(TraitedSpec):
    peak_report = File(exists=True)
    odf_report = File()


class ReconPeaksReport(SimpleInterface):
    """Plot ODF peaks (and ODFs in ROIs) with TRXViz's headless renderer."""

    input_spec = _ReconPeaksReportInputSpec
    output_spec = _ReconPeaksReportOutputSpec

    def _run_interface(self, runtime):
        from ..viz.trxviz import plot_odfs_and_peaks
        from .converters import fib2amps, mif2amps

        inputs = self.inputs
        background_img = None
        if isdefined(inputs.background_image):
            background_img = nb.load(inputs.background_image)

        if isdefined(inputs.mif_file):
            odf_img, directions = mif2amps(inputs.mif_file, runtime.cwd)
        elif isdefined(inputs.fib_file):
            if background_img is None:
                raise ValueError('background_image is required to plot a fib file.')
            odf_img, directions = fib2amps(inputs.fib_file, inputs.background_image)
        elif isdefined(inputs.odf_file) and isdefined(inputs.directions_file):
            odf_img = nb.load(inputs.odf_file)
            directions = np.load(inputs.directions_file)
        else:
            raise ValueError(
                'Plotting peaks requires mif_file, fib_file, or odf_file and directions_file.'
            )

        if background_img is None:
            background_img = nb.Nifti1Image(
                odf_img.get_fdata(dtype='float32').mean(3),
                odf_img.affine,
            )

        mask_img = nb.load(inputs.mask_file) if isdefined(inputs.mask_file) else None
        plot_odfs = isdefined(inputs.odf_rois) and not inputs.peaks_only
        peaks_file = op.join(runtime.cwd, inputs.peak_report)
        odfs_file = op.join(runtime.cwd, inputs.odf_report) if plot_odfs else None

        plot_odfs_and_peaks(
            odf_img,
            directions,
            background_img,
            peaks_file,
            mask_img=mask_img,
            odf_rois_img=nb.load(inputs.odf_rois) if plot_odfs else None,
            odfs_file=odfs_file,
            subtract_iso=inputs.subtract_iso,
            n_cuts=inputs.n_cuts,
            padding=inputs.padding,
            tile_size=inputs.tile_size,
            workdir=op.join(runtime.cwd, 'trxviz'),
            anat_img=nb.load(inputs.anat_file) if isdefined(inputs.anat_file) else None,
            anat_mask_img=(
                nb.load(inputs.anat_mask_file) if isdefined(inputs.anat_mask_file) else None
            ),
        )
        self._results['peak_report'] = peaks_file
        if plot_odfs:
            self._results['odf_report'] = odfs_file

        return runtime


class _ConnectivityReportInputSpec(BaseInterfaceInputSpec):
    connectivity_matfile = File(exists=True)


class _ConnectivityReportOutputSpec(reporting.ReportCapableOutputSpec):
    out_report = File(exists=True)


class ConnectivityReport(SimpleInterface):
    input_spec = _ConnectivityReportInputSpec
    output_spec = _ConnectivityReportOutputSpec

    def _run_interface(self, runtime):
        """Generate a reportlet."""
        mat = loadmat(self.inputs.connectivity_matfile)
        connectivity_keys = [key for key in mat.keys() if key.endswith('connectivity')]
        atlases = sorted({key.split('_')[0] for key in connectivity_keys})
        measures = sorted({'_'.join(key.split('_')[1:-1]) for key in connectivity_keys})
        nrows = len(atlases)
        ncols = len(measures)
        fig, ax = plt.subplots(nrows=nrows, ncols=ncols, squeeze=False)
        for connectivity_key in connectivity_keys:
            atlas = connectivity_key.split('_')[0]
            measure = '_'.join(connectivity_key.split('_')[1:-1])
            row = atlases.index(atlas)
            col = measures.index(measure)
            ax[row, col].imshow(
                mat[connectivity_key], interpolation='nearest', cmap='Greys', aspect='equal'
            )
            ax[row, col].set_xticks([])
            ax[row, col].set_yticks([])
        fig.set_size_inches((ncols, nrows))
        fig.subplots_adjust(left=0.05, top=0.95, wspace=0, hspace=0, bottom=0, right=1)

        for measure_num, measure_name in enumerate(measures):
            ax[0, measure_num].set_title(measure_name.replace('_', '/'), fontdict={'fontsize': 6})
        for atlas_num, atlas_name in enumerate(atlases):
            ax[atlas_num, 0].set_ylabel(atlas_name, fontdict={'fontsize': 8})

        conn_report = op.join(runtime.cwd, 'conn_report.svg')
        fig.savefig(conn_report)
        self._results['out_report'] = conn_report
        return runtime


class _ScalarReportInputSpec(BaseInterfaceInputSpec):
    underlay = File(mandatory=True, exists=True)
    scalar_maps = traits.List(File(exists=True), mandatory=True)
    scalar_metadata = traits.List(traits.Dict, mandatory=True)
    dseg = File(mandatory=False, exists=True)
    mask_file = File(mandatory=True, exists=True)


class _ScalarReportOutputSpec(reporting.ReportCapableOutputSpec):
    out_report = File(exists=True)


class ScalarReport(SimpleInterface):
    """Plot scalar maps in a matrix of images."""

    input_spec = _ScalarReportInputSpec
    output_spec = _ScalarReportOutputSpec

    def _run_interface(self, runtime):
        """Generate a reportlet."""
        import matplotlib.pyplot as plt
        import nibabel as nb
        from nilearn import image
        from nilearn.masking import apply_mask, unmask
        from nireports.reportlets.utils import cuts_from_bbox

        scalar_imgs = [nb.load(scalar_map) for scalar_map in self.inputs.scalar_maps]
        scalar_metadata = [
            dct
            for i_dct, dct in enumerate(self.inputs.scalar_metadata)
            if scalar_imgs[i_dct].ndim == 3
        ]
        scalar_imgs = [scalar_img for scalar_img in scalar_imgs if scalar_img.ndim == 3]
        n_scalars = len(scalar_imgs)
        fig, axes = plt.subplots(
            nrows=n_scalars,
            ncols=3,
            figsize=(43, 6 * n_scalars),
            gridspec_kw={'width_ratios': [6, 36, 0.25], 'wspace': 0},
            # Keep axes 2D, so a single scalar can be indexed as axes[0, :]
            squeeze=False,
        )

        underlay = self.inputs.underlay
        resampled_underlay = image.resample_to_img(underlay, scalar_imgs[0])
        resampled_mask = image.resample_to_img(self.inputs.mask_file, scalar_imgs[0])
        underlay_masked = unmask(apply_mask(resampled_underlay, resampled_mask), resampled_mask)

        dseg = None
        if isdefined(self.inputs.dseg):
            dseg = image.resample_to_img(
                self.inputs.dseg,
                scalar_imgs[0],
                interpolation='nearest',
            )

        cuts = cuts_from_bbox(underlay_masked, cuts=6)
        z_cuts = cuts['z']
        for i_scalar, scalar_img in enumerate(scalar_imgs):
            scalar_name = scalar_metadata[i_scalar]['metadata']['Description']
            kwargs = {}
            if 'figure' in scalar_metadata[i_scalar].keys():
                kwargs = scalar_metadata[i_scalar]['figure']

            overlay_masked = unmask(apply_mask(scalar_img, resampled_mask), resampled_mask)
            plot_scalar_map(
                underlay=underlay_masked,
                overlay=overlay_masked,
                title=scalar_name,
                z_cuts=z_cuts,
                axes=axes[i_scalar, :],
                dseg=dseg,
                mask=resampled_mask,
                **kwargs,
            )

        self._results['out_report'] = op.join(runtime.cwd, 'scalar_report.svg')
        fig.savefig(self._results['out_report'], bbox_inches='tight')
        return runtime


def plot_scalar_map(
    underlay,
    overlay,
    mask,
    title,
    z_cuts,
    axes,
    dseg=None,
    vmin=None,
    vmax=None,
    cmap='viridis',
):
    """Plot a scalar map with a histogram of the voxel-wise values."""
    import seaborn as sns
    from matplotlib import cm
    from nilearn import image, masking, plotting

    if dseg is not None:
        tissue_types = ['CSF', 'GM', 'WM']
        tissue_values = [1, 2, 3]
        tissue_colors = ['#1b60a5', '#2da467', '#9d8f25']
    else:
        tissue_types = ['Brain']
        tissue_values = [1]
        tissue_colors = ['#1b60a5']
        dseg = mask

    tissue_palette = dict(zip(tissue_types, tissue_colors))

    # Extract voxel-wise values for the histogram
    dfs = []
    for i_tissue_type, tissue_type in enumerate(tissue_types):
        tissue_type_val = tissue_values[i_tissue_type]
        mask_img = image.math_img(
            f'(img == {tissue_type_val}).astype(int)',
            img=dseg,
        )
        tissue_type_vals = masking.apply_mask(overlay, mask_img)
        df = pd.DataFrame(
            columns=['Data', 'Tissue Type'],
            data=list(map(list, zip(*[tissue_type_vals, [tissue_type] * tissue_type_vals.size]))),
        )
        dfs.append(df)

    df = pd.concat(dfs, axis=0)
    ax0, ax1, ax2 = axes
    with sns.axes_style('whitegrid'), sns.plotting_context(font_scale=3):
        sns.kdeplot(
            data=df,
            x='Data',
            palette=tissue_palette,
            hue='Tissue Type',
            fill=True,
            ax=ax0,
        )

    # We want the x-ticks of the histogram to match the colorbar ticks for the map image
    xticks = ax0.get_xticklabels()
    xlim = list(ax0.get_xlim())
    if vmin is not None:
        xlim[0] = vmin

    if vmax is not None:
        xlim[1] = vmax

    ax0.set_xlim(xlim)
    ax0.set_title(title)

    xticks = [
        i for i in xticks if i.get_position()[0] <= xlim[1] and i.get_position()[0] >= xlim[0]
    ]
    xticklabels = [xtick.get_text() for xtick in xticks]
    xticks = [xtick.get_position()[0] for xtick in xticks]
    xmin = xlim[0]
    xmax = xlim[1]

    # Plot the scalar map
    # The colormap is set to Reds, but we want to use the same colormap as the histogram.
    if xmin < 0:
        kwargs = {'symmetric_cbar': True}
    else:
        kwargs = {'symmetric_cbar': False}

    plotting.plot_stat_map(
        stat_map_img=overlay,
        bg_img=underlay,
        resampling_interpolation='nearest',
        display_mode='z',
        cut_coords=z_cuts,
        threshold=0.00001,
        draw_cross=False,
        colorbar=False,
        black_bg=False,
        vmax=xmax,
        axes=ax1,
        cmap=cmap,
        **kwargs,
    )
    mappable = cm.ScalarMappable(norm=plt.Normalize(vmin=xmin, vmax=xmax), cmap=cmap)
    cbar = plt.colorbar(cax=ax2, mappable=mappable)
    cbar.set_ticks(xticks)
    cbar.set_ticklabels(xticklabels)
    return
