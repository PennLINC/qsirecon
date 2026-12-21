"""Command-line interface tests."""

import os
import shutil
import sys
from unittest.mock import patch

import pytest
import yaml
from nipype import config as nipype_config

from qsirecon.cli import run
from qsirecon.cli.parser import parse_args
from qsirecon.cli.workflow import build_boilerplate, build_workflow, copy_boilerplate
from qsirecon.data import load as load_data
from qsirecon.reports.core import generate_reports
from qsirecon.tests.utils import (
    add_synthetic_qc_maps,
    check_generated_files,
    download_test_data,
    freesurfer_license,
    get_test_data_path,
    shrink_dataset_fov,
)
from qsirecon.utils.bids import (
    write_atlas_dataset_description,
    write_bidsignore,
    write_derivative_description,
)
from qsirecon.utils.misc import load_yaml

nipype_config.enable_debug_mode()


@pytest.mark.integration
@pytest.mark.ss3t_fod_autotrack
def test_mrtrix_singleshell_ss3t_fod_autotrack(data_dir, output_dir, working_dir):
    """Test the ss3t FOD-based autotrack workflow.

    Inputs
    ------
    - qsirecon single shell results
    """
    TEST_NAME = 'ss3t_fod_autotrack'

    dataset_dir = download_test_data('singleshell_output', data_dir)
    dataset_dir = os.path.join(dataset_dir, 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=ss3t_fod_autotrack',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.mrtrix_multishell_msmt_hsvs
def test_mrtrix_multishell_msmt_hsvs(data_dir, output_dir, working_dir):
    """Run reconstruction workflow tests.

    Tests the mrtrix msmt hsvs workflow on data generously uploaded to openneuro
    by araikes.

    Inputs
    ------
    - hsvs input data (data/araikes/qsiprep, data/araikes/freesurfer)
    """

    TEST_NAME = 'mrtrix_multishell_msmt_hsvs'

    dataset_dir = download_test_data('hsvs_data', data_dir)
    qsiprep_dir = os.path.join(dataset_dir, 'araikes/qsiprep')
    freesurfer_dir = os.path.join(dataset_dir, 'araikes/freesurfer')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        qsiprep_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        f'--fs-subjects-dir={freesurfer_dir}',
        '--recon-spec=mrtrix_multishell_msmt_ACT-hsvs',
        '--atlases',
        'AAL116',
        '--report-output-level=root',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.mrtrix_singleshell_ss3t_noact
def test_mrtrix_singleshell_ss3t_noact(data_dir, output_dir, working_dir):
    """Run reconstruction workflow tests.

    Was in 3TissueReconTests.sh. I split it between this and the single-shell test.

    All supported reconstruction workflows get tested

    This tests the following features:
    - Blip-up + Blip-down DWI series for TOPUP/Eddy
    - Eddy is run on a CPU
    - Denoising is skipped
    - A follow-up reconstruction using the dsi_studio_gqi workflow

    Inputs
    ------
    - qsirecon multi shell results (data/DSDTI_fmap)
    - custom atlases (data/custom_atlases)
    """
    TEST_NAME = 'mrtrix_singleshell_ss3t_noact'

    dataset_dir = download_test_data('singleshell_output', data_dir)
    dataset_dir = os.path.join(dataset_dir, 'qsiprep')
    custom_atlases_dir = download_test_data('custom_atlases', data_dir)
    custom_atlases_dir = os.path.join(custom_atlases_dir, 'custom_atlases')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=mrtrix_singleshell_ss3t_noACT',
        '--atlases',
        'AAL116',
        'carpet',
        '--report-output-level=subject',
        f'--datasets={custom_atlases_dir}',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.multises_post1_qsiprep
def test_multises_post1_qsiprep_reportroot(data_dir, output_dir, working_dir):
    """Test reading inputs from post-1.0.0rc0 qsiprep"""
    TEST_NAME = 'multises_post1_qsiprep_reportroot'

    dataset_dir = download_test_data('multises_post1_output', data_dir)

    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'derivatives')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--recon-spec=test_workflow',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.multises_post1_qsiprep
def test_multises_post1_qsiprep_reportsubject(data_dir, output_dir, working_dir):
    """Test reading inputs from post-1.0.0rc0 qsiprep"""
    TEST_NAME = 'multises_post1_qsiprep_reportsubject'

    dataset_dir = download_test_data('multises_post1_output', data_dir)

    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'derivatives')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--report-output-level=subject',
        '--recon-spec=test_workflow',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.multises_post1_qsiprep
def test_multises_post1_qsiprep_reportsession(data_dir, output_dir, working_dir):
    """Test reading inputs from post-1.0.0rc0 qsiprep"""
    TEST_NAME = 'multises_post1_qsiprep_reportsession'

    dataset_dir = download_test_data('multises_post1_output', data_dir)

    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'derivatives')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--report-output-level=session',
        '--recon-spec=test_workflow',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.multises_pre1_qsiprep
def test_multises_pre1_qsiprep_reportroot(data_dir, output_dir, working_dir):
    """Test reading inputs from post-1.0.0rc0 qsiprep"""
    TEST_NAME = 'multises_pre1_qsiprep_reportroot'

    dataset_dir = download_test_data('multises_pre1_output', data_dir)

    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'derivatives')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--recon-spec=test_workflow',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.multises_pre1_qsiprep
def test_multises_pre1_qsiprep_reportsubject(data_dir, output_dir, working_dir):
    """Test reading inputs from pre-1.0.0rc0 qsiprep"""
    TEST_NAME = 'multises_pre1_qsiprep_reportsubject'

    dataset_dir = download_test_data('multises_pre1_output', data_dir)

    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'derivatives')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--report-output-level=subject',
        '--recon-spec=test_workflow',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.multises_pre1_qsiprep
def test_multises_pre1_qsiprep_reportsession(data_dir, output_dir, working_dir):
    """Test reading inputs from pre-1.0.0rc0 qsiprep"""
    TEST_NAME = 'multises_pre1_qsiprep_reportsession'

    dataset_dir = download_test_data('multises_pre1_output', data_dir)

    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'derivatives')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--report-output-level=session',
        '--recon-spec=test_workflow',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.amico_noddi
def test_amico_noddi(data_dir, output_dir, working_dir):
    """Run reconstruction workflow test.

    Was in AMICOReconTests.sh.
    All supported reconstruction workflows get tested.

    This tests the following features:
    - Blip-up + Blip-down DWI series for TOPUP/Eddy
    - Eddy is run on a CPU
    - Denoising is skipped
    - A follow-up reconstruction using the dsi_studio_gqi workflow

    Inputs
    ------
    - DSDTI BIDS data (data/singleshell_output)
    """
    TEST_NAME = 'amico_noddi'

    dataset_dir = download_test_data('singleshell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=amico_noddi',
        '--report-output-level=session',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.abcd_rsi
def test_abcd_rsi(data_dir, output_dir, working_dir):
    """Run the ABCD Study RSI reconstruction workflow.

    Inputs
    ------
    - qsiprep multi shell results (data/multishell_output)
    """
    TEST_NAME = 'abcd_rsi'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=abcd_rsi',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.autotrack
def test_autotrack(data_dir, output_dir, working_dir):
    """Run reconstruction workflow test.

    Was in AutoTrackTest.sh.

    All supported reconstruction workflows get tested.

    This tests the following features:
    - Blip-up + Blip-down DWI series for TOPUP/Eddy
    - Eddy is run on a CPU
    - Denoising is skipped
    - A follow-up reconstruction using the dsi_studio_gqi workflow

    Inputs
    ------
    - DSDTI BIDS data (data/multishell_output)
    """
    TEST_NAME = 'autotrack'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=dsi_studio_autotrack',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.chen_autotrack
def test_chen_autotrack_small_fov(data_dir, output_dir, working_dir):
    """Reproduce the DSI Studio "Chen" autotrack small-head/infant crash.

    The HBCD ``hbcd_scalar_maps`` pipeline runs DSI Studio "Chen" autotrack, which crashes
    on infant DWI with "no tractography atlas in dHCP_neonate template" when the DSI Studio
    binary's internal ``is_human_size`` field-of-view check (~130 mm threshold) selects a
    neonate template. We have no infant test data (real HBCD data cannot be used), so this
    test synthesizes a neonate-sized input by uniformly shrinking the physical field of view
    of the adult ``multishell_output`` derivative to ~100 mm (a header-only affine edit that
    leaves bvecs untouched), then runs GQI + Chen autotrack.

    With a fixed DSI Studio (Chen SHA b7b1f10d) this completes and the autotrack map file is
    registered to ``icbm152_adult``; a broken build crashes on the missing dHCP_neonate
    atlas (or would emit a ``dhcp_neonate`` map), either of which fails this test.

    Inputs
    ------
    - DSDTI BIDS data (data/multishell_output), field of view shrunk to neonate size
    """
    TEST_NAME = 'chen_autotrack'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    # Synthesize a neonate-sized ("small head") input so DSI Studio's is_human_size check
    # selects a non-adult template -- the condition that triggers the Chen autotrack crash.
    shrunk_dir = shrink_dataset_fov(
        dataset_dir,
        os.path.join(work_dir, 'shrunk_qsiprep'),
        target_fov_mm=100.0,
    )

    parameters = [
        shrunk_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=chen_autotrack_test',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.dsi_studio_gqi_recon
def test_dsi_studio_gqi_recon(data_dir, output_dir, working_dir):
    """Test the DSI Studio GQI recon workflow
    All supported reconstruction workflows get tested
    Inputs
    ------
    - qsirecon multi shell results (data/DSDTI_fmap)
    """
    TEST_NAME = 'dsi_studio_gqi_recon'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=dsi_studio_gqi',
        '--atlases',
        '4S156Parcels',
        'Brainnetome246Ext',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.dipy_mapmri
def test_dipy_mapmri(data_dir, output_dir, working_dir):
    """Run reconstruction workflow test.

    Was in DipyReconTests.sh. I split it between this and the dipy_dki test.

    All supported reconstruction workflows get tested

    This tests the following features:
    - Blip-up + Blip-down DWI series for TOPUP/Eddy
    - Eddy is run on a CPU
    - Denoising is skipped
    - A follow-up reconstruction using the dsi_studio_gqi workflow

    Inputs:
    -------

    - qsirecon single shell results (data/DSDTI_fmap)
    - qsirecon multi shell results (data/DSDTI_fmap)
    """
    TEST_NAME = 'dipy_mapmri'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=dipy_mapmri',
        '--output-spaces',
        'MNI152NLin2009cAsym:res-5mm',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.dipy_dki
def test_dipy_dki(data_dir, output_dir, working_dir):
    """Run reconstruction workflow test.

    Was in DipyReconTests.sh. I split it between this and the dipy_mapmri test.

    All supported reconstruction workflows get tested

    This tests the following features:
    - Blip-up + Blip-down DWI series for TOPUP/Eddy
    - Eddy is run on a CPU
    - Denoising is skipped
    - A follow-up reconstruction using the dsi_studio_gqi workflow

    Inputs:
    -------

    - qsirecon single shell results (data/DSDTI_fmap)
    - qsirecon multi shell results (data/DSDTI_fmap)
    """
    TEST_NAME = 'dipy_dki'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=dipy_dki',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.dipy_force
def test_dipy_force(data_dir, output_dir, working_dir):
    """Run the DIPY FORCE reconstruction workflow.

    Uses the multishell dataset because FORCE's kurtosis metrics need at least two
    non-zero shells. ``--sloppy`` shrinks the simulation library from 500000 entries to
    5000 and turns off the DKI metrics, so the kurtosis maps are expected to be absent
    from the outputs.

    Inputs:
    -------

    - qsirecon multi shell results (data/DSDTI_fmap)
    """
    TEST_NAME = 'dipy_force'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=dipy_force',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.scalar_mapper
def test_scalar_mapper(data_dir, output_dir, working_dir):
    """Test the TORTOISE recon workflow.

    All supported reconstruction workflows get tested

    Inputs
    ------
    - qsirecon multi shell results (data/DSDTI_fmap)
    """
    TEST_NAME = 'scalar_mapper'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    # TEMPORARY: multishell_output predates QSIPrep's QC maps, so add synthetic ones to
    # exercise the qsiprep_qc_scalars node. Remove once the dataset is regenerated.
    dataset_dir = add_synthetic_qc_maps(dataset_dir, os.path.join(work_dir, 'qc_qsiprep'))

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=test_scalar_maps',
        '--output-spaces',
        'MNI152NLin2009cAsym:res-3p5mm',
        '--nthreads=1',
        '--atlases',
        '4S156Parcels',
        'Brainnetome246Ext',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.pyafq_recon_external_trk
def test_pyafq_recon_external_trk(data_dir, output_dir, working_dir):
    """Reconstruction workflow tests

    All supported reconstruction workflows get tested

    This tests the following features:
    - pyAFQ pipeline with tractography done in mrtrix

    Inputs
    ------
    - qsirecon multi shell results (data/DSDTI_fmap)
    """
    TEST_NAME = 'pyafq_recon_external_trk'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=mrtrix_multishell_msmt_pyafq_tractometry',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.pyafq_recon_full
def test_pyafq_recon_full(data_dir, output_dir, working_dir):
    """Reconstruction workflow tests

    All supported reconstruction workflows get tested

    This tests the following features:
    - Full pyAFQ pipeline

    Inputs
    ------
    - qsirecon multi shell results (data/DSDTI_fmap)
    """
    TEST_NAME = 'pyafq_recon_full'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=pyafq_tractometry',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.mpat_recon
def test_mpat_recon(data_dir, output_dir, working_dir):
    """Reconstruction workflow tests

    This tests the following features:
    - MPAT bundle tractography on pyAFQ's fODF, seeds and bundle ROIs
    - Sloppy mode (two bundles, an affine mapping and a loose solver tolerance)

    Inputs
    ------
    - qsirecon multi shell results (data/DSDTI_fmap)
    """
    TEST_NAME = 'mpat_recon'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=mpat_tractography',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.tractseg_recon
def test_tractseg_recon(data_dir, output_dir, working_dir):
    """Reconstruction workflow tests

    This tests the following features:
    - TractSeg bundle and bundle end segmentation on MRtrix3 msmt_csd peaks, on the CPU,
      with the weights cached in the image

    Inputs
    ------
    - qsiprep multi shell results
    """
    TEST_NAME = 'tractseg_recon'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=mrtrix_multishell_msmt_tractseg',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.mrtrix3_recon
def test_mrtrix3_recon(data_dir, output_dir, working_dir):
    """Reconstruction workflow tests

    All supported reconstruction workflows get tested

    This tests the following features:
    - Blip-up + Blip-down DWI series for TOPUP/Eddy
    - Eddy is run on a CPU
    - Denoising is skipped
    - A follow-up reconstruction using the dsi_studio_gqi workflow

    Inputs
    ------
    - qsirecon single shell results (data/DSDTI_fmap)
    - qsirecon multi shell results (data/DSDTI_fmap)
    """
    TEST_NAME = 'mrtrix3_recon'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=mrtrix_multishell_msmt_noACT',
        '--atlases',
        '4S156Parcels',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.tortoise_recon
def test_tortoise_recon(data_dir, output_dir, working_dir):
    """Test the TORTOISE recon workflow

    All supported reconstruction workflows get tested

    Inputs
    ------
    - qsirecon multi shell results (data/DSDTI_fmap)
    """
    TEST_NAME = 'tortoise_recon'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    out_dir = os.path.join(output_dir, TEST_NAME)
    work_dir = os.path.join(working_dir, TEST_NAME)

    parameters = [
        dataset_dir,
        out_dir,
        'participant',
        f'-w={work_dir}',
        '--sloppy',
        '--recon-spec=TORTOISE',
    ]

    _run_and_generate(TEST_NAME, parameters, test_main=False)


@pytest.mark.integration
@pytest.mark.mrtrix3_recon_with_response_functions
def test_mrtrix3_recon_with_response_functions(data_dir, output_dir, working_dir):
    """Test the MRtrix3 recon workflow with response functions.

    Inputs
    ------
    - qsirecon multi shell results (data/DSDTI_fmap)
    """

    TEST_NAME = 'mrtrix3_recon_with_response_functions'

    dataset_dir = download_test_data('multishell_output', data_dir)
    # XXX: Having to modify dataset_dirs is suboptimal.
    dataset_dir = os.path.join(dataset_dir, 'multishell_output', 'qsiprep')
    test_dir = os.path.join(output_dir, TEST_NAME)

    estimate_work_dir = os.path.join(working_dir, f'{TEST_NAME}_estimate')
    estimate_dir = os.path.join(test_dir, 'estimate')
    parameters = [
        dataset_dir,
        estimate_dir,
        'participant',
        f'-w={estimate_work_dir}',
        '--sloppy',
        '--recon-spec=mrtrix_multishell_msmt_noACT_estimate',
    ]

    _run_and_generate(f'{TEST_NAME}_estimate', parameters, test_main=False)

    # Point a copy of the built-in "apply" spec at the estimated response functions.
    # Precomputed response function paths must be absolute.
    apply_spec = load_yaml(load_data('pipelines/mrtrix_multishell_msmt_noACT_apply.yaml'))
    response = apply_spec['nodes'][0]['parameters']['response']
    assert response['algorithm'] == 'precomputed'

    # Now convert the response functions from JSON to MRtrix format
    for tissue in ['wm', 'gm', 'csf']:
        label = tissue.upper()
        in_txt_file = os.path.join(
            estimate_dir,
            'derivatives',
            'qsirecon-MRtrix3_act-None_response-subject',
            'sub-ABCD',
            'dwi',
            f'sub-ABCD_acq-10per000_space-T1w_model-dhollander_label-{label}_response.txt',
        )
        out_txt_file = os.path.abspath(os.path.join(test_dir, f'{tissue}.txt'))
        shutil.copyfile(in_txt_file, out_txt_file)
        response[f'{tissue}_txt'] = out_txt_file

    apply_spec_file = os.path.join(test_dir, 'mrtrix_multishell_msmt_noACT_apply.yaml')
    with open(apply_spec_file, 'w') as fobj:
        yaml.safe_dump(apply_spec, fobj, sort_keys=False)

    # Now apply the response functions
    apply_work_dir = os.path.join(working_dir, f'{TEST_NAME}_apply')
    apply_dir = os.path.join(test_dir, 'apply')
    parameters = [
        dataset_dir,
        apply_dir,
        'participant',
        f'-w={apply_work_dir}',
        '--sloppy',
        f'--recon-spec={apply_spec_file}',
        '--atlases',
        'Gordon333Ext',
    ]
    _run_and_generate(f'{TEST_NAME}_apply', parameters, test_main=False)


@pytest.fixture
def atlas_cli(tmp_path, monkeypatch):
    """Parse a minimal command line plus extra arguments, without TemplateFlow or the network."""
    from qsirecon.cli import parser as cli_parser
    from qsirecon.cli import version as _version
    from qsirecon.utils import spaces

    cohorts = {'MNI152NLin2009cAsym': [], 'MNIInfant': ['1', '2']}
    monkeypatch.setattr(_version, 'check_latest', lambda *args, **kwargs: None)
    monkeypatch.setattr(_version, 'is_flagged', lambda *args, **kwargs: (False, None))
    monkeypatch.setattr(spaces, '_templates', lambda: list(cohorts))
    monkeypatch.setattr(spaces, '_cohorts', lambda template: cohorts[template])
    input_dir = tmp_path / 'qsiprep'
    input_dir.mkdir()
    base = [str(input_dir), str(tmp_path / 'out'), 'participant', '--recon-spec', 'dipy_dki']

    def _parse(*extra):
        return cli_parser._build_parser().parse_args([*base, *extra])

    return _parse


def test_cli_atlases(atlas_cli):
    """--atlases is stored as canonical tokens, with or without selectors."""
    assert atlas_cli().atlases is None
    assert atlas_cli('--atlases', 'AAL116', '4S156Parcels').atlases == ['AAL116', '4S156Parcels']

    opts = atlas_cli(
        '--atlases',
        '4S156Parcels:res-01:tpl-MNI152NLin2009cAsym',
        'Mine:tpl-MNIInfant:cohort-2',
        'AAL116',
        'AAL116',
    )
    assert opts.atlases == [
        '4S156Parcels:tpl-MNI152NLin2009cAsym:res-01',
        'Mine:tpl-MNIInfant:cohort-2',
        'AAL116',
    ]
    # The built-in dataset lookup still sees the atlas name at the start of the token
    assert opts.atlases[0].startswith('4S')

    # The option adds up when it is given more than once
    opts = atlas_cli('--atlases', 'AAL116', '--atlases', '4S156Parcels:res-01', 'AAL116')
    assert opts.atlases == ['AAL116', '4S156Parcels:res-01']

    with pytest.raises(SystemExit):
        atlas_cli('--atlases', 'AAL116', '--atlases', 'AAL116:res-01')


@pytest.mark.parametrize(
    ('atlases', 'message'),
    [
        (['AAL116:MNI152NLin2009cAsym'], 'is not a key-value specification'),
        (['AAL116:space-MNI152NLin2009cAsym'], 'QSIRecon accepts: tpl, cohort, res, desc, seg'),
        (['AAL116:res-2mm'], 'res- only selects the atlas file'),
        (['AAL116:tpl-MNIInfant'], 'it needs a cohort'),
        (['AAL116:cohort-2'], 'names a cohort without a template'),
        (['AAL116', 'AAL116:res-01'], 'The atlas AAL116 was requested more than once'),
    ],
)
def test_cli_atlases_errors(atlas_cli, capsys, atlases, message):
    """Malformed selectors and repeated atlases stop the parser with a helpful message."""
    with pytest.raises(SystemExit):
        atlas_cli('--atlases', *atlases)

    assert message in capsys.readouterr().err


def _run_and_generate(test_name, parameters, test_main=False):
    from qsirecon import config

    # TODO: Add --clean-workdir param to CLI
    parameters.append('--stop-on-first-crash')
    parameters.append('--notrack')
    parameters.append('-vv')

    if test_main:
        # This runs, but for some reason doesn't count toward coverage.
        argv = ['qsirecon'] + parameters
        with patch.object(sys, 'argv', argv):
            with pytest.raises(SystemExit) as e:
                run.main()

            assert e.value.code == 0
    else:
        parse_args(parameters)
        config_file = config.execution.work_dir / f'config-{config.execution.run_uuid}.toml'
        config.loggers.cli.warning(f'Saving config file to {config_file}')
        config.execution.fs_license_file = freesurfer_license(config.execution.work_dir)
        config.to_filename(config_file)

        retval = build_workflow(config_file, retval={})
        qsirecon_wf = retval['workflow']
        build_boilerplate(str(config_file), qsirecon_wf)
        config.loggers.workflow.log(
            15,
            '\n'.join(['config:'] + [f'\t\t{s}' for s in config.dumps().splitlines()]),
        )

        qsirecon_wf.run(**config.nipype.get_plugin())

        write_derivative_description(
            config.execution.bids_dir,
            config.execution.output_dir,
            dataset_links=config.execution.dataset_links,
        )

        if config.execution.atlases:
            write_atlas_dataset_description(config.execution.output_dir / 'sourcedata' / 'atlases')

        # Compile list of output folders
        qsirecon_suffixes = config.workflow.qsirecon_suffixes
        config.loggers.cli.info(f'QSIRecon pipeline suffixes: {qsirecon_suffixes}')
        failed_reports = []
        for qsirecon_suffix in qsirecon_suffixes:
            suffix_dir = str(
                config.execution.output_dir / 'derivatives' / f'qsirecon-{qsirecon_suffix}'
            )

            # Add other pipeline-specific suffixes to the dataset links
            other_suffixes = [s for s in qsirecon_suffixes if s != qsirecon_suffix]
            dataset_links = config.execution.dataset_links.copy()
            dataset_links['qsirecon'] = str(config.execution.output_dir)
            dataset_links.update(
                {
                    f'qsirecon-{s}': str(
                        config.execution.output_dir / 'derivatives' / f'qsirecon-{s}'
                    )
                    for s in other_suffixes
                }
            )

            # Copy the boilerplate files
            copy_boilerplate(config.execution.output_dir, suffix_dir)

            suffix_failed_reports = generate_reports(
                output_level=config.execution.report_output_level,
                output_dir=suffix_dir,
                run_uuid=config.execution.run_uuid,
                qsirecon_suffix=qsirecon_suffix,
            )
            failed_reports += suffix_failed_reports
            write_derivative_description(
                config.execution.bids_dir,
                suffix_dir,
                dataset_links=dataset_links,
            )
            write_bidsignore(suffix_dir)

        if failed_reports:
            print(failed_reports)

    output_list_file = os.path.join(get_test_data_path(), f'{test_name}_outputs.txt')
    optional_outputs_list = os.path.join(get_test_data_path(), f'{test_name}_optional_outputs.txt')
    if not os.path.isfile(optional_outputs_list):
        optional_outputs_list = None

    check_generated_files(config.execution.output_dir, output_list_file, optional_outputs_list)
