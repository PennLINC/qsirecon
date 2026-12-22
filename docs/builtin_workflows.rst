.. include:: links.rst

.. _builtin_workflows:

#################################
Built-In Reconstruction Workflows
#################################

The Built-In recon workflows can be easily selected by specifying their name
after the ``--recon-spec`` flag (e.g. ``--recon-spec amico_noddi``).
Many of these workflows were originally described in :footcite:t:`cieslak2021qsiprep`.
Not all workflows are suitable for all kinds of dMRI data.
Be sure to check :ref:`appropriate_schemes`.

By specifying just a name for ``--recon_spec``, you will be using all the default arguments
for the various steps in that workflow. Workflows can be customized
(see :ref:`building_workflows`).


*********
Workflows
*********

MRtrix3-based Workflows
=======================

The MRtrix workflows are identical up to the FOD estimation. In each case the fiber response
function is estimated using ``dwi2response dhollander`` :footcite:p:`dhollander2019response`
with a mask based on the T1w.
The main differences are in

   * the CSD algorithm used in dwi2fod (msmt_csd or ss3t_csd)
   * whether a T1w-based tissue segmentation is used during tractography

.. note::
    The built-in three-tissue MSMT-CSD fits require b=0 and at least two
    diffusion-weighted shells. For b=0 plus one shell, use a custom MSMT-CSD
    spec with ``fod.include_gm`` set to ``false`` to fit white matter and CSF.
    See :ref:`two_tissue_msmt` for a worked example and the infant-specific
    response threshold used by :footcite:t:`grotheer2022` in multi-shell data.

In the ``*_noACT`` versions of the pipelines, no T1w-based segmentation is used during
tractography. Otherwise, cropping is performed at the GM/WM interface, along with backtracking.

In all pipelines, tractography is performed using
tckgen_, which uses the iFOD2 probabilistic tracking method to generate 1e7 streamlines with a
maximum length of 250mm, minimum length of 30mm, FOD power of 0.33. Weights for each streamline
were calculated using SIFT2_ :footcite:p:`smith2015sift2` and were included for while estimating the
structural connectivity matrix.

.. warning::
  The ACT workflows use the ``hsvs`` segmentation, which requires ``--fs-subjects-dir``.

  In previous versions, the ``*_ACT-fast`` workflows and :ref:`csdsi_3dshore` ran without
  creating a tissue segmentation, so their tractography and SIFT2 outputs
  (including those in ``qsirecon-MRtrix3_act-FAST`` and ``qsirecon-MRtrix3_fork-SS3T_act-FAST``)
  were computed *without* anatomical constraints.


.. _mrtrix_dwi_outputs:

MRtrix3 DWI Outputs
-------------------
These files are located in the ``dwi/`` directories.

.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/mrtrix_dwi.csv
   :widths: 15, 30


.. _mrtrix_anatomical_outputs:

MRtrix3 Anatomical Outputs
--------------------------
These files are located ``anat/`` directories.

.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/mrtrix_anat.csv
   :widths: 15, 30


.. _mrtrix_multishell_msmt_ACT-hsvs:

``mrtrix_multishell_msmt_ACT-hsvs``
===================================

This workflow uses the ``msmt_csd`` algorithm :footcite:p:`msmt5tt` to estimate FODs for white matter,
gray matter and cerebrospinal fluid using *multi-shell acquisitions*. The white matter FODs are
used for tractography and the T1w segmentation is used for anatomical constraints :footcite:p:`smith2012anatomically`.
The T1w segmentation uses the hybrid surface volume segmentation (hsvs) :footcite:p:`smith2020hybrid` and
requires ``--fs-subjects-dir``.
This workflow produces :ref:`mrtrix_dwi_outputs` and :ref:`mrtrix_anatomical_outputs`.

.. _mrtrix_multishell_msmt_noACT:


``mrtrix_multishell_msmt_noACT``
================================

This workflow uses the ``msmt_csd`` algorithm :footcite:p:`msmt5tt` to estimate FODs for white matter,
gray matter and cerebrospinal fluid using *multi-shell acquisitions*. The white matter FODs are
used for tractography with no T1w-based anatomical constraints.
This workflow produces :ref:`mrtrix_dwi_outputs`.


.. _mrtrix_multishell_msmt_noACT_estimate:

``mrtrix_multishell_msmt_noACT_estimate``
=========================================

This workflow only estimates multi-tissue response functions
(``dwi2response dhollander``) for each participant, so they can be averaged across participants.
It is the first step of :ref:`precomputed_response_functions`.


.. _mrtrix_multishell_msmt_noACT_apply:

``mrtrix_multishell_msmt_noACT_apply``
======================================

Identical to :ref:`mrtrix_multishell_msmt_noACT`, except that FODs are estimated with
precomputed (e.g., group-average) response functions read from
``/responses/wm.txt``, ``/responses/gm.txt``, and ``/responses/csf.txt``,
and outputs are written to ``qsirecon-MRtrix3_act-None_response-common``.
Mount your response functions at ``/responses`` when running it.
See :ref:`precomputed_response_functions` for a worked example.


.. _mrtrix_singleshell_ss3t_ACT-hsvs:


``mrtrix_singleshell_ss3t_ACT-hsvs``
====================================

This workflow uses the ``ss3t_csd_beta1`` algorithm :footcite:p:`dhollander2016novel`
to estimate FODs for white matter,
and cerebrospinal fluid using *single shell (DTI) acquisitions*. The white matter FODs are
used for tractography and the T1w segmentation is used for anatomical constraints :footcite:p:`smith2012anatomically`.
The T1w segmentation uses the hybrid surface volume segmentation (hsvs) :footcite:p:`smith2020hybrid` and
requires ``--fs-subjects-dir``.
This workflow produces :ref:`mrtrix_dwi_outputs` and :ref:`mrtrix_anatomical_outputs`.

.. _mrtrix_singleshell_ss3t_noACT:

``mrtrix_singleshell_ss3t_noACT``
=================================

This workflow uses the ``ss3t_csd_beta1`` algorithm :footcite:p:`dhollander2016novel`
to estimate FODs for white matter,
and cerebrospinal fluid using *single shell (DTI) acquisitions*. The white matter FODs are
used for tractography with no T1w-based anatomical constraints.
This workflow produces :ref:`mrtrix_dwi_outputs`.

.. _pyafq_input_trk:
.. _pyafq_tractometry:

``pyafq_tractometry``
=====================

This workflow uses the AFQ :footcite:p:`pyafq2` implemented in Python
:footcite:p:`pyafq,pyafq3` to recognize major white matter pathways within the tractography,
and then extract tissue properties along those pathways. See the `pyAFQ documentation <https://tractometry.org/pyAFQ/>`_ .

pyAFQ (version 3 and later) requires anatomical images that are aligned with the DWI data:
the preprocessed T1w image and its brain mask.
The brain mask is used as the brain mask of the DWI data.
pyAFQ also uses CSF, GM and WM tissue probability maps to constrain tractography anatomically
and to define the white matter/gray matter interface in which tractography is seeded.
If the preprocessed data include all three maps (``label-{CSF,GM,WM}_probseg``),
as older versions of QSIPrep wrote them, QSIRecon passes them to pyAFQ.
Otherwise, pyAFQ estimates them by segmenting the T1w image
with SynthSeg2 :footcite:p:`synthseg,synthseg2`.
Any pyAFQ parameter in the recon spec that the installed version of pyAFQ does not recognize
is dropped with a warning in the log.
A top-level parameter set to an empty string (``''``) is passed to pyAFQ as ``None``.
A tracking, segmentation or cleaning parameter set to an empty string is not passed,
so pyAFQ's own default applies.

pyAFQ loads its bundle templates and the SynthSeg2 model from ``$AFQ_HOME``
(``~/AFQ_data`` by default) and downloads them from figshare when they are missing.
The QSIRecon container image ships these files, so containerized runs do not need network
access for them.
Outside the container, pyAFQ's own download can be answered by figshare with a bot-check page
instead of the file, which later fails with an ``is not a gzip file`` or
``File is not a zip file`` error.
In that case, delete the offending file and run ``scripts/fetch_afq_templates.py`` from the
QSIRecon repository to populate ``$AFQ_HOME``.

PyAFQ Outputs
-------------

The ``qsirecon-PYAFQ`` derivative dataset includes a
:ref:`bundle shape TSV and JSON sidecar <bundle_shape>` for the recognized bundles.

+------------------------+-------------------------------------------+
| File Name              | Description                               |
+========================+===========================================+
| sub-* (directory)      | PyAFQ results direcrory for each subject  |
+------------------------+-------------------------------------------+


.. _mrtrix_multishell_msmt_pyafq_tractometry:

``mrtrix_multishell_msmt_pyafq_tractometry``
============================================

Identical to :ref:`pyafq_tractometry` except that tractography generated using IFOD2 from MRTrix3,
instead of using pyAFQ's default DIPY tractography.
This can also be used as an example for how to import tractographies from other
reconstruciton pipelines to pyAFQ.
This workflow produces :ref:`mrtrix_dwi_outputs`.

PyAFQ Outputs
-------------

+------------------------+-------------------------------------------+
| File Name              | Description                               |
+========================+===========================================+
| sub-* (directory)      | PyAFQ results direcrory for each subject  |
+------------------------+-------------------------------------------+


.. _mrtrix_multishell_msmt_tractseg:

``mrtrix_multishell_msmt_tractseg``
===================================

This workflow segments 72 white matter bundles, estimates the start and end regions of each
bundle, computes tract orientation maps (TOMs) :footcite:p:`tractseg_tom`, and performs
bundle-specific tractography with TractSeg :footcite:p:`tractseg,tractseg_endings`.
TractSeg runs pretrained convolutional neural networks on the three largest peaks of the white
matter FODs in each voxel.
The FODs come from multi-shell multi-tissue CSD with ``dhollander`` response functions,
as in TractSeg's own pipeline, and are not intensity-normalized with ``mtnormalise``.
The FODs are written to ``qsirecon-TractSeg``, along with TractSeg's outputs.

TractSeg runs on the CPU.
Segmenting bundles takes about 5 GB of memory, segmenting bundle ends about 9 GB, and
estimating TOMs about 8 GB (run part-by-part in single-orientation mode),
whatever the size of the data.
TractSeg's networks were trained on Human Connectome Project data at 1.25 mm resolution.
TractSeg's authors note that the anterior commissure and fornix are often incomplete
in other data.
TractSeg needs images whose voxel axes run left-right, posterior-anterior and
inferior-superior, as QSIPrep's outputs do. It does not need the brain to be in MNI space,
but images more than about 23 degrees oblique are rejected, because TractSeg's networks
were not trained on larger rotations.
TractSeg's TOM networks were trained without rotations, so TOMs (and the tractograms built on
them) are most accurate when the brain is aligned with the voxel axes, as in QSIPrep's
AC-PC-aligned outputs. They degrade gradually with rotation (rotating the grid by 6, 11, and
23 degrees changed TOM directions by a median of 2, 3, and 4.5 degrees on QSIRecon's test
data). Like TractSeg's own tracking, bundle-specific tracking requires isotropic voxels and is
random (not seeded), so tractograms differ between runs.

The ``TractSeg`` node accepts these parameters:

``output_types``
  Any subset of ``tract_segmentation`` (bundle masks), ``endings_segmentation`` (masks of the
  two ends of each bundle), and ``TOM`` (tract orientation maps, which require
  ``tract_segmentation`` for masking). The default runs both segmentations.
``tract_definition``
  ``TractQuerier+`` (the default) or ``xtract`` :footcite:p:`xtract`.
  ``xtract`` only works with ``tract_segmentation``.
``get_probabilities``
  Write probability maps (``_probseg``) instead of binary masks (``_mask``) for
  ``tract_segmentation`` and ``endings_segmentation``.
  TractSeg does not postprocess probability maps. Default: ``false``.
  TOM masking and tracking treat probabilities of 0.5 or higher as foreground.
``tom_dilation``
  Dilation (in voxels) applied to bundle masks when masking TOMs. The default is ``1``.
  Set to ``0`` to use the original bundle masks.
``do_tracking``
  Run bundle-specific tractography from the bundle masks, endings masks, and TOMs.
  Requires all three ``output_types`` and defaults to ``false``. Tracking always
  filters by the bundle and endpoint masks. Set to ``true`` when specifying any
  of the tracking options below.
``tracking_algorithm``
  ``prob`` (TractSeg probabilistic TOM-based tracking, the default) or ``det`` (MRtrix3 FACT).
``nr_fibers``
  Number of streamlines to generate per bundle. Default: ``2000``.
``tracking_dilation``
  Dilation (in voxels) applied to bundle and endpoint masks during tracking. Default: ``0``.
``bundles``
  Optional list of bundle names to track (e.g., ``[AF_left, AF_right]``). Default: all bundles.

When ``do_tracking`` is enabled, the ``TractSeg`` node exposes ``tck_files`` and
``bundle_names`` on its ``outputnode``, so a downstream ``bundle_map`` node can map scalar
images onto TractSeg bundles in custom recon specs.

TractSeg downloads its pretrained weights from Zenodo the first time it needs them,
into the directory in ``$TRACTSEG_WEIGHTS_DIR`` (``~/.tractseg`` if it is unset).
The QSIRecon container image ships all weights these outputs need (including the four TOM
models).

TractSeg Outputs
----------------

These files are located in the ``dwi/`` directories of ``qsirecon-TractSeg``.
Each segmentation has one volume per bundle (or bundle end), and the TOM image has three
volumes (peak vector components) per bundle.
Their JSON sidecars list the bundles in order in ``BundleNames``.
Per-bundle streamlines are saved in compressed ``.tck.gz`` format with alphanumeric BIDS
``bundle`` labels (e.g., ``bundle-AFleft`` for ``AF_left``); bundles with zero streamlines
are omitted.
The :ref:`bundle shape TSV and JSON sidecar <bundle_shape>` summarize the macrostructure of the reconstructed bundles.

.. list-table::
   :header-rows: 1
   :widths: 30 20

   * - File Name
     - Description
   * - ``*_model-tractseg_param-peaks_dwimap.nii.gz``
     - The three largest FOD peaks in each voxel
   * - ``*_model-tractseg_bundles-tractquerier_param-tracts_mask.nii.gz``
     - Bundle masks (``bundles-xtract`` with the XTRACT definitions)
   * - ``*_model-tractseg_bundles-tractquerier_param-endings_mask.nii.gz``
     - Bundle end masks
   * - ``*_model-tractseg_bundles-tractquerier_param-tom_dwimap.nii.gz``
     - Tract Orientation Maps (TOMs, 3 peak-vector volumes per bundle)
   * - ``*_model-tractseg_bundle-<Bundle>_streamlines.tck.gz``
     - Per-bundle tractography streamlines (one file per non-empty bundle)


.. _mpat_tractography:

``mpat_tractography``
=====================

This workflow uses Markov probabilistic absorbing tractography (MPAT) :footcite:p:`mpat`
to compute the major white matter bundles that pyAFQ :footcite:p:`pyafq,pyafq2` defines.
Instead of sampling streamlines, MPAT treats probabilistic tractography as an absorbing Markov
chain on (white matter voxel, direction) states, and solves for the expected result of
infinitely many streamlines.
The transition probabilities come from the analytic hop geometry of MITTENS
:footcite:p:`mittens`, applied to the fiber orientation distributions (fODFs) that pyAFQ fits.
Each bundle's include, exclude and endpoint regions are applied exactly, with forward and
backward passes over the chain.
See the `MPAT documentation <https://github.com/rokemlab/MPAT>`_ for a description of the method.

pyAFQ supplies everything apart from the chain: the constrained spherical deconvolution
fODFs, the white matter/gray matter interface in which walkers are seeded, the bundle
definitions, and their regions of interest warped from the MNI template into the subject.
As with :ref:`pyafq_tractometry`, the preprocessed anatomical image and brain mask are required.
If the preprocessed data include CSF, GM and WM probability maps (``label-{CSF,GM,WM}_probseg``),
QSIRecon passes them to pyAFQ.
Otherwise, pyAFQ estimates them by segmenting the T1w image with SynthSeg2
:footcite:p:`synthseg,synthseg2`.
In that case, MPAT also uses SynthSeg2's thalami in place of the template's thalamus
in bundle start and end regions.
Because the chain's absorbing states come from these T1w-based tissue maps,
susceptibility distortion correction is recommended so that the DWI data line up with them.
Walkers move through voxels where the WM partial volume exceeds 0.4, end in gray matter,
and never enter CSF.
pyAFQ's streamline-based criteria (curvature, length and cleaning) do not apply to MPAT,
and no tract profiles are computed.

This workflow does not produce connectivity matrices.
Its bundles also cannot be the input of a ``bundle_map`` node, which summarizes scalar maps
along streamlines: MPAT computes density maps instead, so building such a workflow is an error.

By default, MPAT computes pyAFQ's default, superior longitudinal fasciculus and callosal
bundles, and applies MPAT's own rules for them (for example, excluding the fornix from the
anterior thalamic radiations).
MPAT's standalone default also includes the hippocampal cingulum and the fornix,
whose endpoints are SynthSeg labels.
SynthSeg's neural network models are not in the QSIRecon image, so QSIRecon leaves those
bundles out.

The node's parameters have two sections.
``pyafq`` takes the ParticipantAFQ settings that the :ref:`pyafq_tractometry` workflow takes,
such as ``bundle_info``, ``odf_model`` and ``mapping_definition``.
``mpat`` takes the settings of MPAT itself:

``angle`` (default 35)
  Maximum turn per one-voxel hop, in degrees.
``bundles`` (default ``null``)
  pyAFQ names of the bundles to compute, such as ``Left Arcuate``.
  ``null`` computes every bundle in ``bundle_info``.
``double_odf`` (default ``true``)
  Weight each hop by how well the fODF of the next voxel supports it, similar to iFOD2.
  ``false`` gives first-order hops, like pyAFQ's probabilistic tracker.
``fornix_exclude`` (default ``true``)
  Exclude the fornix and septum on the midline from the anterior thalamic radiations.
``max_length`` (default 250)
  Soft maximum streamline length, in mm. States from which most walkers would still be
  walking after this length end them as invalid. ``0`` turns this off.
``max_mem`` (default ``auto``)
  Memory budget for the solves, such as ``16GB``. With ``auto``, MPAT uses
  min(80%, memory - 10 GB) of the memory given with ``--mem``, but at least half of it.
  Without ``--mem``, MPAT reads the memory limit of the job (cgroup, SLURM or physical memory).
  The budget sets how many bundles share each pass over the transition matrix,
  and does not change the results.
``midline_tol`` (default ``null``)
  Distance in mm past the midline the corticospinal tracts may go before the other hemisphere
  is excluded. ``null`` uses MPAT's rule (10 mm).
``moments`` (default ``false``)
  Track spatial first moments, which gives narrower, more accurate bundles but takes about
  five times longer.
``tol`` (default ``1e-6``)
  Remaining walker mass at which the solves stop.
``viz`` (default ``true``)
  Write a collage of the bundles and standalone HTML viewer pages.
  The viewer pages load NiiVue from a CDN when they are opened.

MPAT runs with ``--omp-nthreads`` threads.
Its memory use grows with the number of white matter voxels, so allow at least 16 GB.
Because MPAT sizes its solves to the memory it is given, QSIRecon runs one MPAT node at a time.
The node reserves all of the memory given with ``--mem``, or 85% of the system's memory without
``--mem``, so in a recon spec with other nodes, those nodes may wait until MPAT finishes.

MPAT is installed in the QSIRecon container.
Outside the container, install it with the ``mpat`` extra (``pip install "qsirecon[mpat]"``).

MPAT Outputs
------------

Outputs are written to the ``dwi`` folder of ``qsirecon-MPAT``.
Each file name starts with the entities of the preprocessed DWI (``sub-*[_ses-*]_..._space-*``),
followed by ``model-mpat``.
Each bundle's files carry its pyAFQ name without spaces or hyphens (``bundle-LeftArcuate``).

The density, endpoint, ``visitodf`` and ``tdimm`` maps and the streamline counts scale with the
number of seed voxels (the white matter/gray matter interface), which differs between subjects.
Do not compare their raw values across subjects.

``*_model-mpat_param-density_bundle-*_dwimap.nii.gz``
  Expected number of steps of the bundle's streamlines in each voxel, summed over all seeds.
  Its JSON sidecar holds MPAT's settings, solver diagnostics and a mass check for the bundle.
``*_model-mpat_param-endpoints_bundle-*_dwimap.nii.gz``
  Expected number of bundle endpoints in each gray matter or edge voxel (two per streamline).
``*_model-mpat_param-seedprob_bundle-*_dwimap.nii.gz``
  Probability that a streamline seeded in each white matter/gray matter interface voxel
  belongs to the bundle.
``*_model-mpat_param-visitodf_bundle-*_dwimap.nii.gz``
  Visitation ODF: the directions in which the bundle's streamlines travel in each voxel,
  as spherical harmonics (DIPY ``descoteaux07``, lmax 8), in expected visits per steradian.
``*_model-mpat_param-afd_bundle-*_dwimap.nii.gz``
  The bundle's share of the apparent fiber density in each voxel.
``*_model-mpat_param-tdimm_bundle-*_dwimap.nii.gz``
  Expected length of the bundle's streamlines in each voxel, in mm, summed over all seeds.
``*_model-mpat_param-qharmonic_bundle-*_dwimap.nii.gz``
  Position along the bundle, from 0 at one end to 1 at the other
  (0.5 in voxels the bundle does not pass through).
``*_model-mpat_param-coherence_bundle-*_dwimap.nii.gz``
  How consistently the bundle's streamlines leave each voxel along one orientation, from 0 to 1.
``*_model-mpat_param-keff_bundle-*_dwimap.nii.gz``
  Effective number of neighboring voxels that the bundle's streamlines continue to, from 1 to 26.
  This map and the four above it are not written with ``moments: true``.
``*_model-mpat_bundle-*_desc-{start,end}_mask.nii.gz``
  The endpoint regions used.
``*_model-mpat_bundle-*_desc-include_mask.nii.gz``, ``*_model-mpat_bundle-*_desc-exclude_mask.nii.gz``
  The include regions (labeled 1, 2, ... in pyAFQ's order) and the exclude regions used.
``*_model-mpat_bundle-*_desc-core_streamlines.trx``
  The bundle's core: the ridge path of its density, with 100 nodes, in TRX format.
  Its JSON sidecar describes how the core was found.
``*_model-mpat_bundle-*_desc-core_bundlestats.tsv``
  The coordinates of the core's nodes (mm) and the density along it, relative to its peak.
``*_model-mpat_bundlestats.tsv``
  The expected number of streamlines, solver steps and run time of each bundle and,
  unless ``moments`` is ``true``, its mean streamline length (mm), apparent fiber density volume
  (mm\ :sup:`3`) and area (mm\ :sup:`2`), and median flux.
  The mean length is not meaningful for bundles with almost no expected streamlines.
``*_model-mpat_desc-tissue_dseg.nii.gz``
  Tissue labels used: 1 white matter, 2 gray matter, 3 CSF, 4 edge of the brain,
  5 white matter with no way out (left out of the walk).
``*_model-mpat_param-overlength_dwimap.nii.gz``
  Fraction of walkers still walking after ``max_length``, per voxel.
``*_model-mpat_param-trapped_desc-*_dwimap.nii.gz``
  Written only when a solve stalls: where the walker mass it could not finish sits.

With ``viz: true``, the ``figures`` folder also holds a collage of maximum intensity projections
of every bundle (``*_model-mpat_dwimap.png``), a viewer page with all bundles
(``*_model-mpat_dwimap.html``), and a viewer page for each bundle with its visitation ODF
glyphs (``*_model-mpat_bundle-*_dwimap.html``).


.. _amico_noddi:

``amico_noddi``
===============

This workflow estimates the NODDI :footcite:p:`noddi` model using the implementation from
AMICO :footcite:p:`amico` and tissue fraction modulation described in :footcite:p:`parker2021not`.
Images with (modulated) intra-cellular volume fraction (ICVF), isotropic volume fraction (ISOVF),
(modulated) orientation dispersion (OD), root mean square error (RMSE) and normalized RMSE are written to outputs.
Additionally, a DSI Studio fib file is created using the peak directions and ICVF as a stand-in for QA to be
used for tractography.

Please see Parker 2021 :footcite:p:`parker2021not` for a detailed description of use and application of the
tissue fraction modulated outputs.

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Description"
   :file: recon_scalars/amico_noddi.csv
   :widths: 15, 10, 30

Other Outputs
-------------
.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/amico_noddi.csv
   :widths: 15, 30


.. _abcd_rsi:

``abcd_rsi``
============

This workflow fits the Restriction Spectrum Imaging (RSI) :footcite:p:`white2013` model
using a port of the ABCD Study implementation :footcite:p:`hagler2019`
(`RSIproc 1.0.8 <https://github.com/ABCD-STUDY/RSI>`_).
``abcd_rsi`` uses RSIproc's model settings, and QSIRecon's tests check that the port reproduces
the unmodified RSIproc script, so the maps match those from the ABCD Study's code.
The signal is normalized to the mean b=0 signal and modeled as the sum of three compartments:

  * restricted (parallel diffusivity 0.001 mm²/s, perpendicular diffusivity 1e-10 mm²/s),
  * hindered (parallel diffusivity 0.001 mm²/s, perpendicular diffusivity 0.0009 mm²/s),
  * free water (isotropic diffusivity 0.003 mm²/s).

The fiber orientation distributions of the restricted and hindered compartments are modeled with
spherical harmonics up to degree 4, and the model is fit with Tikhonov-regularized least squares
(lambda = 0.1).
For each compartment, the isotropic (``*iso``), directional (``*dir``) and total (``*total``)
signal components are the norms of the degree 0, degree > 0 and all spherical harmonic
coefficients, respectively.
These correspond to the N0, ND and NT measures written by RSIproc
(for example, ``param-restrictediso`` is RSIproc's ``n0s1``).
The free water compartment has no directional component.
These measures are not normalized by the L2 norm of all coefficients, which is written separately.
The model settings for each compartment are recorded under ``Model.Parameters.Compartments``
in each sidecar.
Volumes with b-values below 50 s/mm² are treated as b=0 images.

The model settings can be changed in a custom recon spec (see :ref:`building_workflows`).
For example, to fit RSI with different diffusivities and a higher spherical harmonic degree
for the restricted compartment:

.. code-block:: yaml

  name: custom_rsi
  space: T1w
  nodes:
  -   action: fit_rsi
      input: qsirecon
      name: fit_rsi
      qsirecon_suffix: customRSI
      software: RSI
      parameters:
          restricted_parallel_diffusivity: 0.0012
          restricted_perpendicular_diffusivity: 0.0
          restricted_sh_degree: 6
          hindered_parallel_diffusivity: 0.0012
          hindered_perpendicular_diffusivity: 0.0008
          hindered_sh_degree: 4
          free_diffusivity: 0.003
          regularization_lambda: 0.1
          b0_threshold: 50

Diffusivities are in mm²/s.
Spherical harmonic degrees must be even, from 2 to 12.
Any parameter left out keeps the ``abcd_rsi`` default shown above.
Maps fit with non-default settings are no longer comparable to ABCD Study RSI maps.

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Description"
   :file: recon_scalars/abcd_rsi.csv
   :widths: 15, 10, 30

Other Outputs
-------------

No other outputs are produced.


.. _dsi_studio_gqi:

``dsi_studio_gqi``
==================

Here the standard GQI plus deterministic tractography pipeline is used :footcite:p:`yeh2013`.
GQI works on
almost any imaginable sampling scheme because DSI Studio will internally interpolate the q-space
data so  symmetry requirements are met. GQI models the water diffusion ODF, so ODF peaks are much
smaller  than you see with CSD. This results in a rather conservative peak detection, which greatly
benefits from having more diffusion data than a typical DTI.

5 million streamlines are created with a maximum length of 250mm, minimum length of 30mm,
random seeding, a step size of 1mm and an automatically calculated QA threshold.

Additionally, a number of anisotropy scalar images are produced such as QA, GFA and ISO.

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Single Shell", "Multi Shell", "Description"
   :file: recon_scalars/dsi_studio_gqi.csv
   :widths: 15, 10, 10, 10, 30

Other Outputs
-------------
.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/dsi_studio_gqi.csv
   :widths: 15, 30


.. _dsi_studio_autotrack:

``dsi_studio_autotrack``
========================

This workflow implements DSI Studio's q-space diffeomorphic reconstruction (QSDR), the MNI space
(ICBM-152) version of GQI, followed by automatic fiber tracking (autotrack) :footcite:p:`autotrack,yeh2022population`
of 56 white matter pathways. Autotrack uses a population-averaged tractography atlas
(based on HCP-Young Adult data) to identify tracts of interest in individual subject's data.
The autotrack procedure seeds deterministic fiber tracking with randomized parameter saturation
within voxels that correspondto each tract in the tractography atlas and determines whether
generated streamlines belong to the target tract based on the Hausdorff distance between
subject and atlas streamlines.

Reconstructed subject-specific tracts are written out as .tck files that are aligned to the
*QSIRecon*-generated _dwiref.nii.gz and preproc_T1w.nii.gz volumes; .tck files can be visualized
overlaid on these volumes in mrview or MI-brain. Note, .tck files will not appear in alignment
with the dwiref/T1w volumes in DSI Studio due to how the .tck files are read in.

Diffusion metrics (e.g., dti_fa, gfa, iso,rdi, nrdi02) and shape statistics (e.g., mean_length,
span, curl, volume, endpoint_radius) are calculated for subject-specific tracts and written out in
an AutoTrackGQI.csv file.
The ``qsirecon-DSIStudio`` derivative dataset also includes a
:ref:`bundle shape TSV and JSON sidecar <bundle_shape>` for each DWI series. The table contains
the streamline count and whole-bundle shape measures from trx-shape
:footcite:p:`trxshape,autotrack,scilpy` for each reconstructed bundle.

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Single Shell", "Multi Shell", "Description"
   :file: recon_scalars/dsi_studio_gqi.csv
   :widths: 15, 10, 10, 10, 30

Other Outputs
-------------
.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/dsi_studio_autotrack.csv
   :widths: 15, 30


.. _ss3t_fod_autotrack:

``ss3t_fod_autotrack``
======================

This workflow is identical to :ref:`dsi_studio_autotrack`, except it substitutes
the GQI fit with the ``ss3t_csd_beta1`` algorithm :footcite:p:`dhollander2016novel`
to estimate FODs for white matter.

A GQI reconstruction is performed first based on the entire input data.
The QA and ISO images from GQI are used to register the ACPC data to DSI Studio's ICBM 152 template.
The GQI-based registration is used to transform the template bundles to subject ACPC space,
where the SS3T-based FODs are used for tractography.

This is a good workflow for doing tractometry on low-quality single shell data.
If more than one shell is present in the input data, only the highest b-value shell is used.

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Single Shell", "Multi Shell", "Description"
   :file: recon_scalars/dsi_studio_gqi.csv
   :widths: 15, 10, 10, 10, 30

Other Outputs
-------------
.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/ss3t_fod_autotrack.csv
   :widths: 15, 30


.. _tortoise:

``TORTOISE``
============

The TORTOISE v4 :footcite:p:`tortoisev4` workflow fits a diffusion tensor with
weighted linear least squares and uses it to initialize MAPMRI. It produces
scalar maps, the fitted tensor, a directionally encoded color map, eigenvectors,
and eigenvalues. See :ref:`tortoise_restore` for an opt-in robust tensor fit with a
QSIPrep noise standard deviation map.

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Description"
   :file: recon_scalars/tortoise.csv
   :widths: 15, 10, 30

Other Outputs
-------------
.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/tortoise.csv
   :widths: 15, 30


.. _dipy_mapmri:

``dipy_mapmri``
===============

The MAPMRI method is used to estimate EAPs from which ODFs are calculated analytically. This
method produces scalars like RTOP, RTAP, QIV, MSD, etc.

The ODFs are saved in DSI Studio format and tractography is run identically to that in
:ref:`dsi_studio_gqi`.

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Description"
   :file: recon_scalars/dipy_mapmri.csv
   :widths: 15, 10, 30

Other Outputs
-------------
.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/dipy_mapmri.csv
   :widths: 15, 30


.. _dipy_dki:

``dipy_dki``
===============

A DKI model is fit to the dMRI signal and multiple scalar maps are produced.

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Description"
   :file: recon_scalars/dipy_dki.csv
   :widths: 15, 10, 30

Other Outputs
-------------
.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/dipy_dki.csv
   :widths: 15, 30


.. _dipy_force:

``dipy_force``
==============

FORCE :footcite:p:`force` turns reconstruction around: instead of fitting an analytic
model to the measured signal, it simulates a large library of voxels with known
microstructure for this subject's exact gradient scheme, then matches each measured voxel
against the library by normalized inner product. The microstructure of the closest
simulation, or a posterior mean over the closest simulations, becomes the estimate.

Because the library is tied to the gradient scheme, it is generated at run time. By
default this happens once for each DWI series, and the library is written to that series'
node in the working directory as ``*_force_simulations.npz``.
While a library is being generated, its intermediate arrays are also kept in that node's
working directory, not in ``/tmp``. They take several hundred megabytes at the default
500,000 simulations and are removed once the library is built.

To keep libraries between runs, set the ``DIPY_HOME`` environment variable, which the
container image leaves unset, to a directory outside the image. Libraries are then stored in
``$DIPY_HOME/force_simulations`` and reused by any later run with exactly the same
gradient table and simulation parameters. With Apptainer, for example:

.. code-block:: bash

   apptainer run --containall --writable-tmpfs \
       -B /path/to/dipy_home:/dipy_home \
       --env DIPY_HOME=/dipy_home \
       ...

With Docker, use ``-v /path/to/dipy_home:/dipy_home -e DIPY_HOME=/dipy_home`` instead.

.. note::
   Setting ``DIPY_HOME`` does not affect the NODDI workflows in the container. AMICO
   normally reads its precomputed rotation matrices from ``DIPY_HOME``, but QSIRecon
   points it at the copy that ships in the container image instead.

Generation is seeded non-deterministically, so a run is only exactly reproducible if it
reuses a library, either from ``$DIPY_HOME`` or by passing a pre-generated one with the
``simulations_file`` parameter.

Two parameters are worth knowing about:

* ``compute_dki`` adds the kurtosis maps (``ak``, ``rk``, ``mk``, ``kfa``). It needs at
  least two non-zero shells; DIPY warns and disables it otherwise, in which case those
  maps are simply not written.
* ``uncertainty_maps`` adds a posterior uncertainty and ambiguity map for each of the 14
  microstructure parameters, on top of the 17 maps written by default. These are computed
  during the fit either way, so enabling this costs output size and report height rather
  than fit time. It requires DIPY 1.12.1 or later.

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Description"
   :file: recon_scalars/dipy_force.csv
   :widths: 15, 10, 30

Other Outputs
-------------
.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/dipy_force.csv
   :widths: 15, 30


.. _dipy_3dshore:

``dipy_3dshore``
================

This uses the BrainSuite 3dSHORE basis in a Dipy reconstruction. Much like :ref:`dipy_mapmri`,
a slew of anisotropy scalars are estimated. Here the :ref:`dsi_studio_gqi` fiber tracking is
again run on the 3dSHORE-estimated ODFs.

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Description"
   :file: recon_scalars/dipy_3dshore.csv
   :widths: 15, 10, 30


.. _reorient_fslstd:

``reorient_fslstd``
===================

Reorients the *QSIRecon* preprocessed DWI and bval/bvec to the standard FSL orientation.
This can be useful if FSL tools will be applied outside of *QSIRecon*.


.. _csdsi_3dshore:

``csdsi_3dshore``
=================

**[EXPERIMENTAL]** This pipeline is for DSI or compressed-sensing DSI. The first step is a
L2-regularized 3dSHORE reconstruction of the ensemble average propagator in each voxel. These EAPs
are then used for two purposes

 1. To calculate ODFs, which are then sent to DSI Studio for tractography
 2. To estimate signal for a multishell (specifically HCP) sampling scheme, which is run
    through the  pipeline

The tractography uses the hybrid surface volume segmentation (hsvs) :footcite:p:`smith2020hybrid`
for anatomical constraints, which requires ``--fs-subjects-dir``.

All outputs, including the imputed HCP sequence are saved in the outputs directory.

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Description"
   :file: recon_scalars/csdsi_3dshore.csv
   :widths: 15, 10, 30

Other Outputs
-------------
.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/csdsi_3dshore.csv
   :widths: 15, 30


.. _hbcd_scalar_maps:

``hbcd_scalar_maps``
====================

Designed to run on `HBCD <https://hbcdstudy.org/>`_ data, this is also a general-purpose
way to get many multishell-supported fitting methods, including

  * :ref:`dipy_dki`
  * :ref:`TORTOISE` (model-MAPMRI)
  * :ref:`TORTOISE` (model-tensor using only b<4000)
  * :ref:`dsi_studio_gqi`

Bundles are generated using :ref:`dsi_studio_autotrack`.
All the scalars generated by these models are then mapped

  1. Into template space
  2. On to the bundles from :ref:`dsi_studio_autotrack`

In total, the scalars estimated by this workflow are:

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Description"
   :file: recon_scalars/hbcd_scalar_maps.csv
   :widths: 15, 10, 30

Other Outputs
-------------
.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/hbcd_scalar_maps.csv
   :widths: 15, 30


.. _hbcd_scalar_maps_qc:

``hbcd_scalar_maps_qc``
=======================

:ref:`hbcd_scalar_maps` with a :ref:`qsiprep_qc_scalars` node added. The QC maps QSIPrep
wrote are mapped into template space and on to the bundles along with the model scalars,
and are written to ``qsirecon-QSIPrepQC``. ``hbcd_scalar_maps`` itself is unchanged, so its
outputs stay comparable with published results. ``abcd_recon_qc`` adds the same node to
``abcd_recon``.

Scalar Maps
-----------
The model scalars are those of :ref:`hbcd_scalar_maps`:

.. csv-table::
   :header: "Model", "Parameter", "Description"
   :file: recon_scalars/hbcd_scalar_maps.csv
   :widths: 15, 10, 30

The QC scalars are those of :ref:`qsiprep_qc_scalars`:

.. csv-table::
   :header: "File Name", "Label", "Description"
   :file: recon_scalars/qsiprep_qc.csv
   :widths: 15, 10, 30

Other Outputs
-------------
.. csv-table::
   :header: "File Name", "Description"
   :file: nonscalars/hbcd_scalar_maps.csv
   :widths: 15, 30


.. _qsiprep_qc_scalars:

QSIPrep QC maps as scalars
==========================

This is not a workflow of its own: the ``qsiprep_qc_scalars`` action can be added to any
workflow (see :ref:`qc_scalars_in_workflows`). It is part of :ref:`hbcd_scalar_maps_qc`
and ``abcd_recon_qc``, which are ``hbcd_scalar_maps`` and ``abcd_recon`` with the QC maps
added.

QSIPrep writes several voxelwise quality-control images on the grid of the preprocessed
DWI:

* the noise level its denoiser estimated
* b=0 tSNR
* contrast-to-noise ratio
* the Jacobian weights of distortion correction
* the susceptibility distortion correction displacement

``qsiprep_qc_scalars`` turns them into 3D scalar maps. They are not model parameters, so
like QSIPrep's own maps they are named with ``stat-`` and ``desc-`` rather than ``model-``
and ``param-``. They can then be summarized within bundles and parcels and mapped to
template space like any model's scalars, for example to check whether a group difference
in FA follows a difference in noise or distortion within a bundle.

Some maps are reduced to 3D first:

* A noise map with one volume per input series is pooled across series as
  :math:`\sqrt{\sum_i n_i \sigma_i^2 / \sum_i n_i}`, where :math:`n_i` is the number of
  volumes in series :math:`i`. This is the square root of the mean variance, not the mean
  standard deviation, so it is named ``stat-pooledstd``.
  The name is the same when there is only one series, so that every subject's
  tables have the same rows.
* The SNR is the b=0 reference divided by the noise standard deviation, inside the brain
  mask. It is not made from a Patch2Self residual map, which is not a noise standard
  deviation.
* The CNR maps eddy writes for each shell become one scalar per shell, with
  ``desc-b<bval>``. The CNR keeps the ``model-`` of QSIPrep's map, e.g.
  ``model-eddy_stat-cnr_desc-b1000``.
* A 4D Jacobian map, from ``--write-jacobian-4d``, is averaged over the DWI volumes,
  weighted by the number of volumes each describes. It is named ``stat-mean`` even when
  the map was 3D.
* The displacement field is summarized by its magnitude in mm. Like QSIPrep's map, it
  describes only the first series of the output.

Maps that QSIPrep did not write are skipped. If none of them exist, for example in
outputs from QSIPrep versions that wrote no QC maps, the node is removed, along with the
nodes that summarize its scalars.
The sidecar of each scalar keeps QSIPrep's metadata under ``QSIPrepMetadata`` and lists
the steps above that were applied under ``QSIReconProcessing``.

In the ``bundle_map`` and ``parcellate_scalars`` tables, each QC scalar's rows are
labeled with its ``stat`` and ``desc``, e.g. ``pooledstd_noise`` or ``cnr_b1000``.

Scalar Maps
-----------
.. csv-table::
   :header: "File Name", "Label", "Description"
   :file: recon_scalars/qsiprep_qc.csv
   :widths: 15, 10, 30


.. _multishell_scalarfest:

``multishell_scalarfest``
=========================

This is a general-purpose way to get scalar maps from many multishell-supported fitting methods,
including:

  * :ref:`dipy_dki`
  * :ref:`TORTOISE` (model-MAPMRI)
  * :ref:`TORTOISE` (model-tensor using only b<4000)
  * :ref:`dsi_studio_gqi`
  * :ref:`amico_noddi`

Scalar Maps
-----------
.. csv-table::
   :header: "Model", "Parameter", "Description"
   :file: recon_scalars/multishell_scalarfest.csv
   :widths: 15, 10, 30

Other Outputs
-------------

No other outputs are produced.

.. _appropriate_schemes:

***************************************************
Which workflows are appropriate for your dMRI data?
***************************************************

Most reconstruction workflows will fit a model to the dMRI data. Listed below are
the model-fitting workflows and which sampling schemes work with them.

+------------------------------------------------+-------------+------------+-----------------+
| Name                                           | MultiShell  | Cartesian  |   SingleShell   |
+================================================+=============+============+=================+
|:ref:`amico_noddi`                              |     Yes     |    No      |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`abcd_rsi`                                 |     Yes     |    No      |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`csdsi_3dshore`                            |     Yes     |    Yes     |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`dipy_3dshore`                             |     Yes     |    Yes     |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`dipy_dki`                                 |     Yes     |    No      |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`dipy_force`                               |     Yes     |    Yes     |      Yes\*\*    |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`dipy_mapmri`                              |     Yes     |    Yes     |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`dsi_studio_autotrack`                     |     Yes     |    Yes     |      Yes        |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`dsi_studio_gqi`                           |     Yes     |    Yes     |      Yes*       |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`hbcd_scalar_maps`                         |     Yes     |    No      |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`hbcd_scalar_maps_qc`                      |     Yes     |    No      |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`mpat_tractography`                        |     Yes     |    No      |      Yes        |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`mrtrix_multishell_msmt_ACT-hsvs`          |     Yes     |    No      |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`mrtrix_multishell_msmt_noACT`             |     Yes     |    No      |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`mrtrix_multishell_msmt_pyafq_tractometry` |     Yes     |    No      |      Yes        |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`mrtrix_multishell_msmt_tractseg`          |     Yes     |    No      |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`mrtrix_singleshell_ss3t_ACT-hsvs`         |     No      |    No      |      Yes        |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`mrtrix_singleshell_ss3t_noACT`            |     No      |    No      |      Yes        |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`multishell_scalarfest`                    |     Yes     |    No      |      No         |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`pyafq_tractometry`                        |     Yes     |    No      |      Yes        |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`reorient_fslstd`                          |     Yes     |    Yes     |      Yes        |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`ss3t_fod_autotrack`                       |     Yes     |    No      |      Yes        |
+------------------------------------------------+-------------+------------+-----------------+
|:ref:`TORTOISE`                                 |     Yes     |    No      |      No         |
+------------------------------------------------+-------------+------------+-----------------+

\* Not recommended

\*\* Works, but the packaged ``dipy_force`` spec sets ``compute_dki: true``, which needs
at least two non-zero shells. On single-shell data DIPY disables it and the kurtosis maps
are not written.

.. _connectivity_matrices:

*********************
Connectivity matrices
*********************

Instead of offering a bewildering number of options for constructing connectivity matrices,
*QSIRecon* will construct as many connectivity matrices as it can given the reconstruction
methods.
It is **highly** recommended that you pick a weighting scheme before you run
these pipelines and only look at those numbers.
If you look at more than one weighting method be sure to adjust your statistics for the
additional comparisons.

To skip this step in your workflow, you can modify an existing recon pipeline by removing the
``action: connectivity`` section from the yaml file.

.. _connectivity_atlases:

Atlases
=======

The following atlases are included in *QSIRecon*.
This means you do not need to add a ``--datasets`` argument to your command line,
and can instead select them just with ``--atlases``.

If you previously were using the default atlases in a "connectivity matrix" workflow,
you can match the previous behavior by adding

``--atlases 4S156Parcels 4S256Parcels 4S456Parcels Brainnetome246Ext AICHA384Ext Gordon333Ext AAL116``

If you use one of them please be sure to cite the relevant publication.

 * ``Brainnetome246Ext``: :footcite:t:`fan2016human`, extended with subcortical parcels.
 * ``AICHA384Ext``: :footcite:t:`joliot2015aicha`, extended with subcortical parcels.
 * ``Gordon333Ext``: :footcite:t:`gordon2016generation`, extended with subcortical parcels.
 * ``AAL116``: :footcite:t:`tzourio2002automated`

The *QSIRecon* atlas set can be downloaded directly from
`box <https://upenn.box.com/shared/static/5k1tvg6soelxdhi9nvrkry6w0z49ctne.xz>`_.

The 4S atlas combines the Schaefer 2018 cortical atlas (version v0143) :footcite:p:`Schaefer_2017`
at 10 different resolutions (100, 200, 300, 400, 500, 600, 700, 800, 900, and 1000 parcels) with
the CIT168 subcortical atlas :footcite:p:`pauli2018high`,
the Diedrichson cerebellar atlas :footcite:p:`king2019functional`,
the HCP thalamic atlas :footcite:p:`najdenovska2018vivo`,
and the amygdala and hippocampus parcels from the HCP CIFTI subcortical parcellation
:footcite:p:`glasser2013minimal`.
The 4S atlas is used in the same manner across three PennLINC BIDS Apps:
*QSIRecon*, *XCP-D*, and *ASLPrep*, to produce synchronized outputs across modalities.
For more information about the 4S atlas, please see https://github.com/PennLINC/AtlasPack.

Atlases are written out to the ``atlases`` subfolder, following
`BEP038 <https://docs.google.com/document/d/1RxW4cARr3-EiBEcXjLpSIVidvnUSHE7yJCUY91i5TfM/edit?usp=sharing>`_.

.. code-block::

   qsirecon/
      atlases/
         dataset_description.json
         atlas-<label>/
            atlas-<label>_space-<label>_res-<label>_dseg.nii.gz
            atlas-<label>_space-<label>_res-<label>_dseg.json
            atlas-<label>_dseg.tsv

Additionally, each atlas is warped to the subject's anatomical space and written out in the
associated reconstruction workflows dataset.

.. code-block::

   qsirecon/
      derivatives/
         qsirecon-<suffix>/
            sub-<label>/
               dwi/
                  sub-<label>_space-ACPC_seg-<label>_dseg.nii.gz
                  sub-<label>_space-ACPC_seg-<label>_dseg.mif.gz
                  sub-<label>_space-ACPC_seg-<label>_dseg.json
                  sub-<label>_space-ACPC_seg-<label>_dseg.tsv


.. _custom_atlases:

Using custom atlases
--------------------

It's possible to use your own atlases provided you organize the atlases into BIDS-Atlas datasets.
Users can control which atlases are used with the ``--atlases`` and ``--datasets`` parameters.
When an atlas is available in more than one template or resolution,
``--atlases`` can also name the copy to use (see :ref:`atlas_selectors`).

The nifti images should be registered to a TemplateFlow template, named by the ``tpl-``
entity of the atlas file (and ``cohort-``, for templates that have cohorts).
Atlases in ``MNI152NLin2009cAsym`` should be registered to the
`MNI152NLin2009cAsym <https://github.com/PennLINC/qsirecon/blob/main/qsirecon/data/mni_1mm_t1w_lps.nii.gz>`_
included in *QSIRecon*.
It is essential that your images are in the LPS+ orientation and have the sform zeroed-out in the header.
**Be sure to check for alignment and orientation** in your outputs.

.. _atlas_templates:

Which template an atlas is taken from
-------------------------------------

Atlases are warped into the space of the DWI, so the template an atlas comes from does not
show in the outputs, and ``--output-spaces`` plays no part in it.
*QSIRecon* does not estimate a normalization; it warps each atlas with transforms that
already exist:

- If the atlas is available in a template the data were normalized to in *QSIPrep*,
  that copy is used, with the transform from the input dataset.
  For example, data preprocessed with ``MNIInfant:cohort-2`` use the ``MNIInfant`` cohort 2
  copy of an atlas that has one.
- Otherwise the atlas is chained to the anatomical space through the template-to-template
  transforms that `TemplateFlow <https://www.templateflow.org>`_ distributes, and the copy
  with the shortest chain is used.
  For example, an atlas that only exists in ``MNI152NLin2009cAsym`` reaches data that
  were normalized to ``MNIInfant`` cohort 2 through ``MNI152NLin6Asym``.
  A warning in the log, and the methods boilerplate, name the templates the atlas goes
  through.
  Between equally long chains, a copy in another cohort of the template the data were
  normalized to is preferred.
- Between equally long chains, in either case, a copy in the space requested with
  ``--output-spaces`` wins.
  For example, *QSIPrep* run with ``--infant`` and its default output spaces writes
  transforms for both ``MNI152NLin2009cAsym`` and ``MNIInfant``, so both copies of an atlas
  are one transform away; ``--output-spaces MNIInfant:cohort-auto`` selects the
  ``MNIInfant`` copy.
- If no chain of transforms reaches any copy of the atlas, *QSIRecon* stops with an error.

Atlases requested together may come from different templates.

.. warning::
   Each transform in a chain adds registration error, and a transform between an adult
   and an infant template is the least reliable kind.
   Check the alignment of chained atlases in the outputs.
   The template-to-template transforms are downloaded when the workflow is built,
   so a chained atlas needs network access unless they are already in
   ``$TEMPLATEFLOW_HOME``.

.. _atlas_selectors:

Choosing a copy of an atlas
---------------------------

To use one particular copy of an atlas, follow its name in ``--atlases`` with selectors,
in the way a template is followed by a cohort and a resolution in ``--output-spaces``
(see :ref:`output_spaces`)::

    --atlases 4S156Parcels
    --atlases 4S156Parcels:tpl-MNI152NLin2009cAsym:res-01
    --atlases 4S156Parcels:tpl-MNIInfant:cohort-2 AAL116

An atlas name alone keeps the automatic choice described above.
An atlas with selectors is only taken from the copies they describe:

.. list-table::
   :header-rows: 1

   * - Selector
     - Matches
   * - ``tpl-<label>``
     - The template the atlas is in.
   * - ``cohort-<label>``
     - The cohort of that template. It needs a ``tpl-``.
       A template that has cohorts, such as ``MNIInfant``, needs a cohort;
       ``cohort-auto`` is not accepted here.
   * - ``res-<label>``
     - The ``res`` entity of the atlas file.
   * - ``desc-<label>``
     - The ``desc`` entity of the atlas file.
   * - ``seg-<label>``
     - The ``seg`` entity of the atlas file.

A few things to keep in mind:

- Selectors are per atlas, so one command can pin some atlases and leave others automatic.
- Labels are matched literally: ``res-01`` and ``res-1`` are different.
- ``res-`` only selects a file.
  Atlases are always resampled onto the grid of the preprocessed DWI, so a voxel size
  (``res-2mm``) is not accepted.
- Selectors that leave more than one template to choose from (``4S156Parcels:res-01``,
  for example) restrict the copies, and the one with the shortest chain of transforms is
  used.
- *QSIRecon* stops with an error if no copy of the atlas matches the selectors (the error
  lists the copies that were found), or if no chain of transforms brings the selected
  copy into the anatomical space.
  A pinned copy is never replaced by another one.
- Each atlas may be requested once.
  Outputs are named after the atlas alone (``seg-<atlas>``),
  so two copies of one atlas would be written to the same files.
- The atlas name alone is still what appears in the outputs.

When an atlas has several resolutions in the template that is used and no ``res-``
selector chooses between them, the one with the smallest voxels is used,
and a warning in the log lists the images that were available.

To restrict where every atlas may be taken from, add a ``template`` entry to the ``atlas``
section of a ``--bids-filter-file``.
The selectors of an atlas must agree with that section:
*QSIRecon* stops with an error if, for example, the filter file names one template and
a ``tpl-`` selector names another.


Connectivity Measures
=====================

Connectivity measures are bundled together in binary ``.mat`` files,
rather than as atlas- and measure-specific tabular files.

.. warning::

   We ultimately plan to organize the connectivity matrices according to the BIDS-Connectivity BEP,
   wherein each measure from each atlas is stored in a separate file.

   Therefore, this organization will change in the future.

.. code-block::

   qsirecon/
      derivatives/
         qsirecon-<suffix>/
            sub-<label>/[ses-<label>/]
               dwi/
                  <source_entities>_connectivity.mat

The ``.mat`` file contains a dictionary with all of the connectivity measures specified
by the recon spec for all of the different atlases specified by the user.

For example, in the case where a user has selected a single atlas (``<atlas>``) and
the recon spec specifies a single connectivity measure (``<measure>``),
the ``.mat`` file will contain the following keys:

.. code-block::

   command                                # The command that was run
   atlas_<atlas>_region_ids               # The region ids for the atlas (1 x n_parcels array)
   atlas_<atlas>_region_labels            # The region labels for the atlas (1 x n_parcels array)
   atlas_<atlas>_<measure>_connectivity   # The connectivity matrix for the atlas and measure (n_parcels x n_parcels array)


MRtrix3 Connectivity Measures
-----------------------------

MRtrix3 connectivity workflows produce 4 structural connectome outputs for each atlas.
The 4 connectivity matrix outputs are

   * *atlas_<atlas>_radius<N>.count.connectivity*: raw streamline count based matrix
   * *atlas_<atlas>_sift.radius<N>.count.connectivity*: sift-weighted streamline count based matrix
   * *atlas_<atlas>_radius<N>.meanlength.connectivity*: a matrix containing mean length of raw streamlines
   * *atlas_<atlas>_sift.radius<N>.meanlength.connectivity*: a matrix containing mean length of sifted output

The number ``N`` in ``radiusN`` indicates how many mm the algorithm would search up from a
given streamline's endpoint for a cortical region. E.g., a radius of 2 indicates that
if a streamline ended before hitting gray matter, the search for a cortical
termination region could be up to 2mm from the endpoint.


DSI Studio Connectivity Measures
--------------------------------

DSI Studio has two options for how to count streamlines as "connecting" a region pair.
``pass`` counts a connection if any part of a streamline intersects two regions.
``end`` requires that a streamline terminates in each region in order to be connected.
There are some practical considerations with each choice:
``pass`` could produce a connectivity matrix with *more* counts than the number of streamlines you requested.
``end`` will include many fewer counts than the streamlines you requested.
Due to the arbitrary nature of streamline tractography, the ``pass`` method is probably more realistic.

Once the streamlines connecting each region pair are found, they need to be used to quantify that connection somehow.
The streamlines connecting a region pair can by default are summarized by

  * *count*: the count of streamlines
  * *ncount*: the count of streamlines normalized by their length
  * *mean_length*: the mean length of streamlines in millimeters
  * *gfa*: the mean Generalized Fractional Anisotropy along the streamlines

A great walkthrough of connectivity analysis with DSI Studio can be found
`here <https://dsi-studio.labsolver.org/doc/gui_t3_whole_brain.html>`_.


**********
References
**********

.. footbibliography::
