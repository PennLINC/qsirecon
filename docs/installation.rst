.. include:: links.rst

.. _install_qsirecon:

############
Installation
############

The official source of *QSIRecon* is the
`Docker repository <https://hub.docker.com/pennlinc/qsirecon>`_.


*********************************
Running *QSIRecon* via containers
*********************************


.. _install_docker`:

Docker
======

In order to run *QSIRecon* in a Docker container, Docker must be `installed
<https://docs.docker.com/engine/installation/>`_.

.. note:: If running Docker Desktop on MacOS (or via Docker Desktop), be sure to set
    the memory to 6 or more GB. Too little memory assigned to Docker Desktop can result
    in a message like ``Killed.``

A Docker command line may look like:

.. code-block:: bash

    docker run -ti --rm \
        -v /filepath/to/data/dir \
        -v /filepath/to/output/dir \
        -v ${FREESURFER_HOME}/license.txt:/opt/freesurfer/license.txt \
        pennlinc/qsirecon:latest \
        /filepath/to/data/dir /filepath/to/output/dir participant \
        --fs-license-file /opt/freesurfer/license.txt \
        --recon-spec pyafq_tractometry

.. _install_apptainer:

Singularity/Apptainer
=====================

The easiest way to get a Singularity image is to run:

.. code-block:: bash

    apptainer build qsirecon-<version>.sif docker://pennlinc/qsirecon:<version>

Where ``<version>`` should be replaced with the desired version of *QSIRecon* that you want to download.
Do not use ``latest`` or ``unstable`` unless you are performing limited testing.

As with Docker, you will need to bind the Freesurfer license.txt when running Singularity :

.. code-block:: bash

    apptainer run \
        --containall \
        --writable-tmpfs \
        -B "${PWD}","${FREESURFER_HOME}"/license.txt:/opt/freesurfer/license.txt \
        qsirecon-<version>.sif \
        "${PWD}"/derivatives/qsiprep \
        "${PWD}"/derivatives/qsirecon \
        participant \
        --fs-license-file /opt/freesurfer/license.txt \
        --recon-spec ss3t_autotrack \
        -w "${PWD}/work" \
        -v -v


External Dependencies
---------------------

*QSIRecon* is written using Python 3.11, and is based on nipype_.
The `base image recipe <https://github.com/PennLINC/qsirecon/blob/main/Dockerfile.base>`_
in the QSIRecon repository installs the external executables.
The `main image recipe <https://github.com/PennLINC/qsirecon/blob/main/Dockerfile>`_
installs QSIRecon and its Python dependencies using Pixi.

The `qsirecon_build <https://github.com/PennLINC/qsirecon_build>`_ repository contains
the build recipes and dependency sources for earlier QSIRecon images.


.. _upgrading:

*****************************************
When should I upgrade to a newer version?
*****************************************

It is very likely that your version of *QSIRecon* will become outdated over the
course of your study.
If the study is ongoing, then we discourage changing versions.
In other words, **the whole dataset should be processed with the same version
(and the same container build) of** *QSIRecon*.

On the other hand, if the project is about to start,
then we strongly recommend using the latest version of the tool.

The exception is when a severe flaw is found in a release.
We keep a list of these *flagged* releases, along with the reason each one was flagged,
in `this file of our repository
<https://github.com/PennLINC/qsirecon/blob/main/.versions.json>`__.
Whenever *QSIRecon* runs with internet access, it checks that list
and prints a warning if the version you are running has been flagged.
It also lets you know when a newer release is available.
If your release is listed there, then please upgrade as soon as possible,
and check the :doc:`changelog <changes>` to determine whether the derivatives you
have already generated are affected.

.. note::
    These checks were introduced after *QSIRecon* 26.0.1.
    Releases up to and including 26.0.1 will not print a warning,
    even if they appear in the list.
