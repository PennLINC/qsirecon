"""Tests that failed nodes end the run with an error instead of success or a hang."""

import signal

import pytest
from nipype.interfaces import utility as niu
from nipype.interfaces.base import (
    BaseInterfaceInputSpec,
    SimpleInterface,
    TraitedSpec,
    traits,
)
from nipype.pipeline import engine as pe

from qsirecon import config
from qsirecon.cli import run as cli_run

TIMEOUT = 60


def _add_one(value):
    return value + 1


def _fail(value):
    raise ValueError('this node always fails')


def _kill_worker(value):
    import os
    import signal

    os.kill(os.getpid(), signal.SIGKILL)


def _kill_worker_after_start(value):
    """Kill the worker once the file ``value`` shows that the other node has started."""
    import os
    import signal
    import time

    for _ in range(200):
        if os.path.exists(value):
            break

        time.sleep(0.1)

    os.kill(os.getpid(), signal.SIGKILL)


def _start_and_sleep(value):
    """Create the file ``value``, then run long enough to be running when the pool breaks."""
    import time

    with open(value, 'w') as fobj:
        fobj.write('started')

    time.sleep(30)
    return value


class _MandatoryInputSpec(BaseInterfaceInputSpec):
    value = traits.Int(mandatory=True, desc='an input that the tests leave unset')


class _MandatoryOutputSpec(TraitedSpec):
    out = traits.Int(desc='the same value')


class _MandatoryInterface(SimpleInterface):
    input_spec = _MandatoryInputSpec
    output_spec = _MandatoryOutputSpec

    def _run_interface(self, runtime):
        self._results['out'] = self.inputs.value
        return runtime


def _function_node(function, name, **kwargs):
    node = pe.Node(
        niu.Function(function=function, input_names=['value'], output_names=['out']),
        name=name,
        **kwargs,
    )
    node.inputs.value = 1
    return node


@pytest.fixture
def fail_on_hang():
    """Turn a run that never ends into a test failure."""

    def _raise_timeout(signum, frame):
        raise TimeoutError(f'The workflow was still running after {TIMEOUT} seconds')

    previous = signal.signal(signal.SIGALRM, _raise_timeout)
    signal.alarm(TIMEOUT)
    yield
    signal.alarm(0)
    signal.signal(signal.SIGALRM, previous)


@pytest.fixture
def multiproc_config(tmp_path, monkeypatch):
    """Use the default plugin settings with a fixed amount of resources."""
    # A node that fails in the main process leaves it in the node's folder.
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(config.nipype, 'plugin', 'MultiProc')
    monkeypatch.setattr(config.nipype, 'plugin_args', {'raise_insufficient': False})
    monkeypatch.setattr(config.nipype, 'nprocs', 1)
    monkeypatch.setattr(config.nipype, 'memory_gb', 1)


def _init_test_wf(tmp_path, nodes, stop_on_first_crash=False):
    """Build a workflow that writes its crash files to ``tmp_path / 'crash'``."""
    workflow = pe.Workflow(name='test_wf', base_dir=str(tmp_path / 'work'))
    workflow.config['execution'] = {
        'crashdump_dir': str(tmp_path / 'crash'),
        'crashfile_format': 'txt',
        'stop_on_first_crash': stop_on_first_crash,
        'poll_sleep_duration': 0.1,
    }
    workflow.add_nodes(nodes)
    return workflow


def _get_crash_text(tmp_path, node_name):
    (crash_file,) = (tmp_path / 'crash').glob(f'crash-*-{node_name}-*.txt')
    return crash_file.read_text()


@pytest.mark.parametrize('stop_on_first_crash', [False, True])
def test_controller_node_failure_raises(
    tmp_path,
    multiproc_config,
    fail_on_hang,
    stop_on_first_crash,
):
    """A failing run_without_submitting node, like a derivative sink, fails the run."""
    sink = _function_node(_fail, 'sink', run_without_submitting=True)
    workflow = _init_test_wf(tmp_path, [sink], stop_on_first_crash)

    with pytest.raises(RuntimeError, match='this node always fails'):
        workflow.run(**config.nipype.get_plugin())

    assert 'this node always fails' in _get_crash_text(tmp_path, 'sink')


@pytest.mark.parametrize('stop_on_first_crash', [False, True])
def test_missing_mandatory_input_raises(
    tmp_path,
    multiproc_config,
    fail_on_hang,
    stop_on_first_crash,
):
    """A node that fails before it starts ends the run, with the cause in the crash file."""
    node = pe.Node(_MandatoryInterface(), name='incomplete')
    workflow = _init_test_wf(tmp_path, [node], stop_on_first_crash)

    with pytest.raises(RuntimeError, match='requires a value for input'):
        workflow.run(**config.nipype.get_plugin())

    assert 'requires a value for input' in _get_crash_text(tmp_path, 'incomplete')


@pytest.mark.parametrize('stop_on_first_crash', [False, True])
def test_killed_worker_raises(tmp_path, multiproc_config, fail_on_hang, stop_on_first_crash):
    """A worker that dies, e.g. for lack of memory, ends the run with a crash file."""
    node = _function_node(_kill_worker, 'killed')
    workflow = _init_test_wf(tmp_path, [node], stop_on_first_crash)

    with pytest.raises(RuntimeError, match='BrokenProcessPool'):
        workflow.run(**config.nipype.get_plugin())

    assert 'BrokenProcessPool' in _get_crash_text(tmp_path, 'killed')


def test_independent_nodes_run_after_killed_worker(tmp_path, multiproc_config, fail_on_hang):
    """The nodes that do not depend on the dead one still run, in a new pool."""
    # With this scheduler and one processor, the node with the lowest mem_gb runs first.
    config.nipype.plugin_args['scheduler'] = 'mem_thread'
    killed = _function_node(_kill_worker, 'killed', mem_gb=0.1)
    dependent = _function_node(_add_one, 'dependent', mem_gb=0.1)
    independent = _function_node(_add_one, 'independent', mem_gb=0.2)
    workflow = _init_test_wf(tmp_path, [killed, dependent, independent])
    workflow.connect(killed, 'out', dependent, 'value')

    with pytest.raises(RuntimeError, match='BrokenProcessPool'):
        workflow.run(**config.nipype.get_plugin())

    assert _get_crash_text(tmp_path, 'killed')
    work_dir = tmp_path / 'work' / 'test_wf'
    assert (work_dir / 'independent' / 'result_independent.pklz').exists()
    assert not (work_dir / 'dependent').exists()


def test_killed_worker_fails_concurrent_nodes(tmp_path, multiproc_config, fail_on_hang):
    """A dead worker also fails the nodes running beside it, and their crash files say so.

    Python stops the whole pool when one of its workers dies, so these nodes cannot be saved.
    """
    config.nipype.nprocs = 2
    # With forkserver, Python starts a worker for each task as it arrives, so the second task
    # can wait for the first worker if the second one is slow to start. Fork starts both at once.
    config.nipype.plugin_args['mp_context'] = 'fork'
    started = str(tmp_path / 'bystander_started')
    killed = _function_node(_kill_worker_after_start, 'killed')
    killed.inputs.value = started
    bystander = _function_node(_start_and_sleep, 'bystander')
    bystander.inputs.value = started
    workflow = _init_test_wf(tmp_path, [killed, bystander])

    # Nipype reports more than one failure without their messages
    with pytest.raises(RuntimeError):
        workflow.run(**config.nipype.get_plugin())

    for node_name in ('killed', 'bystander'):
        crash_text = _get_crash_text(tmp_path, node_name)
        assert 'This node may not be the one whose worker died' in crash_text
        assert 'BrokenProcessPool' in crash_text


def test_successful_workflow(tmp_path, multiproc_config, fail_on_hang):
    """A workflow without failures runs to the end and writes no crash files."""
    first = _function_node(_add_one, 'first')
    second = _function_node(_add_one, 'second', run_without_submitting=True)
    workflow = _init_test_wf(tmp_path, [first, second])
    workflow.connect(first, 'out', second, 'value')

    graph = workflow.run(**config.nipype.get_plugin())

    results = {node.name: node.result.outputs.out for node in graph.nodes()}
    assert results == {'first': 2, 'second': 3}
    assert not (tmp_path / 'crash').exists()


def test_get_plugin_keeps_other_plugins(monkeypatch):
    """Plugins other than MultiProc are still passed to nipype by name."""
    monkeypatch.setattr(config.nipype, 'plugin', 'Linear')
    monkeypatch.setattr(config.nipype, 'plugin_args', {})

    assert config.nipype.get_plugin() == {'plugin': 'Linear', 'plugin_args': {}}


@pytest.mark.parametrize('writes_crash_file', [False, True])
def test_main_exit_code_depends_on_crash_files(tmp_path, monkeypatch, writes_crash_file):
    """The CLI fails if the run left crash files, even if nipype raised no error."""
    output_dir = tmp_path / 'out'
    crash_dir = output_dir / 'sub-01' / 'log' / 'this_run'
    old_crash_dir = output_dir / 'sub-01' / 'log' / 'previous_run'

    for folder in (crash_dir, old_crash_dir, output_dir / 'logs'):
        folder.mkdir(parents=True)

    # Crash files of an earlier run must not matter.
    (old_crash_dir / 'crash-old.txt').write_text('old crash')

    class _Workflow:
        def run(self, **kwargs):
            if writes_crash_file:
                (crash_dir / 'crash-new.txt').write_text('new crash')

    class _SerialProcess:
        """Run the target in this process, so that the mocks apply to it."""

        exitcode = 0

        def __init__(self, target, args):
            self.target = target
            self.args = args

        def start(self):
            self.target(*self.args)

        def join(self):
            pass

    def _build_workflow(config_file, retval):
        retval.update({'return_code': 0, 'workflow': _Workflow()})

    class _Manager:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def dict(self):
            return {}

    settings = {
        'work_dir': tmp_path / 'work',
        'output_dir': output_dir,
        'bids_dir': tmp_path,
        'run_uuid': 'this_run',
        'participant_label': ['01'],
        'notrack': True,
        'debug': [],
        'reports_only': False,
        'boilerplate_only': False,
        'write_graph': False,
        'atlases': [],
        'dataset_links': {},
    }

    for name, value in settings.items():
        monkeypatch.setattr(config.execution, name, value)

    monkeypatch.setattr(config.workflow, 'qsirecon_suffixes', [])
    monkeypatch.setattr(config, 'load', lambda *args, **kwargs: None)
    monkeypatch.setattr(config.nipype, 'plugin', 'Linear')
    monkeypatch.setattr('multiprocessing.Process', _SerialProcess)
    monkeypatch.setattr('multiprocessing.Manager', _Manager)
    monkeypatch.setattr('qsirecon.cli.parser.parse_args', lambda: None)
    monkeypatch.setattr('qsirecon.cli.workflow.build_workflow', _build_workflow)
    monkeypatch.setattr('qsirecon.cli.workflow.build_boilerplate', lambda *args: None)
    monkeypatch.setattr('qsirecon.utils.bids.write_derivative_description', lambda *a, **k: None)

    with pytest.raises(SystemExit) as error:
        cli_run.main()

    assert int(error.value.code) == int(writes_crash_file)
