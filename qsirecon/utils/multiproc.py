# emacs: -*- mode: python; py-indent-offset: 4; indent-tabs-mode: nil -*-
# vi: set ft=python sts=4 ts=4 sw=4 et:
"""A version of Nipype's MultiProc plugin that does not hang when a task is lost."""

import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from traceback import format_exception

from nipype import logging
from nipype.pipeline.plugins.multiproc import MultiProcPlugin, process_initializer

LOGGER = logging.getLogger('nipype.workflow')
BROKEN_POOL_NOTE = (
    'A worker process died abruptly, so every node that was running or waiting in the same pool '
    'failed with it. This node may not be the one whose worker died. If several nodes failed at '
    'the same time, look for the one that may have run out of memory.\n\n'
)


class QSIReconMultiProcPlugin(MultiProcPlugin):
    """Run a workflow with multiprocessing, reporting the tasks that never return a result.

    Nipype stores the result of a task in a callback of its future. If the future holds an
    exception instead of a result, nothing is stored and Nipype waits for the task forever.
    This happens when the worker dies (e.g., it is killed for using too much memory) and when
    a node fails before it writes its result file (e.g., a mandatory input is missing).

    This class turns those exceptions into failed results, so that the node is handled like any
    other failed node: it gets a crash file, its dependents do not run, and the run raises an
    error.

    A worker that dies breaks the whole pool: Python stops the other workers too, and every task
    that was running or waiting in the pool fails with ``BrokenProcessPool``. Each of those nodes
    gets a crash file, although only one of them caused the failure, and none of them is rerun.
    Their crash files start with a note that says so. Tasks submitted after the pool broke run in
    a new pool, which only matters when ``stop_on_first_crash`` is off; QSIRecon always turns it
    on.

    It can be dropped once https://github.com/nipy/nipype/pull/3802, which this class follows,
    is in the pinned Nipype version.
    """

    def _async_callback(self, args):
        if args.cancelled() or args.exception() is not None:
            # An exception raised in a callback is only logged. _get_result reports the failure.
            return

        super()._async_callback(args)

    def _get_result(self, taskid):
        result = super()._get_result(taskid)
        if result is not None:
            return result

        future = self._task_obj[taskid]
        if not future.done():
            return None

        # A future is done just before its callback stores the result, so there may be neither
        # a result nor an exception yet.
        error = future.exception()
        if error is None:
            return None

        traceback = format_exception(error)
        if isinstance(error, BrokenProcessPool):
            traceback.insert(0, BROKEN_POOL_NOTE)

        return {
            'result': None,
            'traceback': traceback,
            'taskid': taskid,
        }

    def _submit_job(self, node, updatehash=False):
        try:
            return super()._submit_job(node, updatehash=updatehash)
        except BrokenProcessPool:
            # A dead worker breaks the pool for good. The tasks it took down are reported by
            # _get_result, and the tasks submitted from now on run in a new pool.
            LOGGER.warning('A worker process died abruptly. Starting a new pool of workers.')
            self.pool.shutdown(wait=False)
            self.pool = ProcessPoolExecutor(
                max_workers=self.processors,
                initializer=process_initializer,
                initargs=(self._cwd,),
                mp_context=mp.get_context(self.plugin_args.get('mp_context')),
            )
            return super()._submit_job(node, updatehash=updatehash)
