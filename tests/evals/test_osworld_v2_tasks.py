"""KAN-497: the free list of OSWorld 2.0 tasks we can run. Made-up tasks and checkout; no network."""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
import yaml

from evals import osworld_free
from evals import osworld_v2_tasks as tool

ROOT = Path(__file__).resolve().parents[2]
TOKEN = "hf_made_up_value_for_tests"
MARKER = "ZZMARKER"

CHECKOUT = {
    "desktop_env/__init__.py": "",
    "desktop_env/desktop_env.py": "from desktop_env.task_base import BaseTask\n",
    "desktop_env/evaluators/getters/drive.py": (
        "from pydrive.auth import GoogleAuth\ndef get_googledrive_file(env, spec):\n    return GoogleAuth()\n"
    ),
    "desktop_env/task_base.py": "class BaseTask(dict):\n    pass\nclass MultiPhaseTask(BaseTask):\n    pass\n",
    "desktop_env/file_source.py": "def asset(path):\n    return path\n",
    "desktop_env/controllers/website.py": "def prepare_urls():\n    pass\n",
    "desktop_env/controllers/gitlab.py": "def make_user():\n    pass\n",
    "desktop_env/controllers/moodle.py": "def call():\n    pass\n",
    "desktop_env/controllers/setup.py": (
        "import requests\n"
        "class SetupController:\n"
        "    def download(self, files):\n        pass\n"
        "    def open_site(self):\n        self._open_site_setup()\n"
        "    def _login_setup(self, **config):\n        pass\n"
        "    def _googledrive_setup(self, **config):\n        pass\n"
        "    def _open_site_setup(self):\n"
        "        from desktop_env.controllers.website import prepare_urls\n        prepare_urls()\n"
    ),
    "desktop_env/user_simulator.py": "def create_user_simulator(config):\n    pass\n",
    "desktop_env/evaluators/model_client.py": "def generate_text(prompt):\n    pass\n",
    "desktop_env/evaluators/backends/__init__.py": "def create_backend():\n    pass\n",
    "desktop_env/evaluators/metrics/__init__.py": (
        "from .plain import compare_files, shared_name\nfrom .judge import judge_answer, compare_pdf\n"
        "from .video import is_playing, check_watermark\n"
    ),
    "desktop_env/evaluators/metrics/plain.py": "def compare_files(a, b):\n    return 1\ndef shared_name():\n    pass\n",
    "desktop_env/evaluators/metrics/judge.py": (
        "from desktop_env.evaluators.model_client import generate_text\n"
        "def _ask(a):\n    return generate_text(a)\n"
        "def judge_answer(a):\n    return _ask(a)\n"
        "def compare_pdf(a):\n    return judge_answer(a)\n"
    ),
    "desktop_env/evaluators/metrics/video.py": (
        "from openai import OpenAI\n"
        "def is_playing(a):\n    return 1\n"
        "def check_watermark(a):\n    return OpenAI()\n"
    ),
    "desktop_env/evaluators/getters/__init__.py": "from .file import get_vm_file, get_judged_file\nfrom .drive import get_googledrive_file\n",
    "desktop_env/evaluators/getters/file.py": (
        "from desktop_env.evaluators.metrics.judge import judge_answer\n"
        "def get_vm_file(env, spec):\n    pass\n"
        "def get_judged_file(env, spec):\n    return judge_answer(spec)\n"
    ),
    "evaluation_examples/task_class/generated_task_utils.py": (
        "def run_postconfig(env, postconfig=None):\n    env.setup_controller.setup(list(postconfig or []))\n"
        "def evaluate_metric(env, *, metric_name, result_spec=None, expected_spec=None, postconfig=None):\n"
        "    from desktop_env.evaluators import metrics\n    return getattr(metrics, metric_name)\n"
        "def evaluate_metric_list(env, *, metric_names, result_specs, expected_specs=None):\n"
        "    return [evaluate_metric(env, metric_name=n) for n in metric_names]\n"
        "def get_evaluator_state(env, spec):\n"
        "    from desktop_env.evaluators import getters\n    return getattr(getters, spec['type'])\n"
        "def wraps_without_a_name(env, what):\n    return get_evaluator_state(env, what)\n"
    ),
}

HEAD = (
    "from __future__ import annotations\n"
    "from typing import TYPE_CHECKING\n"
    "from desktop_env.task_base import BaseTask\n"
    "from desktop_env.evaluators import getters, metrics\n"
    "from desktop_env.file_source import asset\n"
    "if TYPE_CHECKING:\n    from desktop_env.desktop_env import DesktopEnv\n"
)


def task(body: str = "", attrs: str = "", top: str = "", head: str = HEAD) -> str:
    return (
        f"{head}{top}\nclass Task001(BaseTask):\n    id = '001'\n    instruction = '{MARKER}'\n{attrs}"
        "    def setup(self, setup_controller, use_proxy=False):\n"
        "        setup_controller.download(files=[{'url': asset('a'), 'path': '/home/user/a'}])\n"
        "    def evaluate(self, env: 'DesktopEnv') -> float:\n"
        f"        {body or 'pass'}\n"
        "        return metrics.compare_files(getters.get_vm_file(env, {'path': 'x'}), 'y')\n"
        "TASK_CLASS = Task001\n"
    )


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    for name, text in CHECKOUT.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return tmp_path


@pytest.fixture()
def index(repo: Path) -> tool.Index:
    return tool.Index(repo)


def reasons(index: tool.Index, source: str) -> set[str]:
    found, why = tool.classify(source.encode(), index)
    assert ("unclear" in found) == bool(why) and why <= set(tool.UNCLEAR)
    return found


@pytest.mark.parametrize(
    "source",
    [
        task(),
        task("metrics.is_playing(1)"),  # its module imports openai, this function does not use it
        task("metrics.shared_name()"),
        task(attrs="    instance_type = 't3.large'\n    volume_size = 64\n    platform = 'linux'\n    user_simulator = None\n"),
        task("import os\n        os.environ.get('OSWORLD_FILE_BASE_URL')"),
        task("x = 3000"),  # a number with no reach into the machine
        task(top="from evaluation_examples.task_class.generated_task_utils import evaluate_metric\n",
             body="evaluate_metric(env, metric_name='compare_files')"),
    ],
)
def test_a_task_with_nothing_we_lack_can_run(index: tool.Index, source: str) -> None:
    assert reasons(index, source) == set()


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (task(top="from desktop_env.controllers.website import prepare_urls\n"), "website"),
        (task("u = 'https://a.hku.icu'"), "website"),
        (task("x = 'WEBSITE_HOST_SUFFIX'"), "website"),
        (task("env.setup_controller.open_site()"), "website"),
        (task("env.setup_controller._open_site_setup()"), "website"),
        (task("env.setup_controller.setup([{'type': 'open_site', 'parameters': {}}])"), "website"),
        (task(top="from desktop_env.controllers import gitlab\n"), "gitlab"),
        (task("from desktop_env.controllers.moodle import call\n        call()"), "moodle"),
        (task(attrs="    user_simulator = {'type': 'llm'}\n"), "ai_model"),
        (task(top="from desktop_env.evaluators.model_client import generate_text\n"), "ai_model"),
        (task(top="from desktop_env.evaluators.backends import create_backend\n"), "ai_model"),
        (task(top="import openai\n"), "ai_model"),
        (task("import google.generativeai as g"), "ai_model"),
        (task("from google import genai"), "ai_model"),
        (task("metrics.judge_answer(1)"), "ai_model"),
        (task("metrics.compare_pdf(1)"), "ai_model"),  # two calls away from the model
        (task("metrics.check_watermark(1)"), "ai_model"),
        (task("getters.get_judged_file(env, {})"), "ai_model"),
        (task("env.run({'func': 'judge_answer'})"), "ai_model"),
        (task("env.run({'result': {'type': 'judged_file'}})"), "ai_model"),
        (task(top="from evaluation_examples.task_class.generated_task_utils import evaluate_metric\n",
              body="evaluate_metric(env, metric_name='judge_answer')"), "ai_model"),
        (task(attrs="    platform = 'windows'\n"), "windows"),
        (task(head=HEAD + "from desktop_env.task_base import MultiPhaseTask\n",
              top="class P(MultiPhaseTask):\n    pass\n"), "phases"),
        (task(attrs="    def get_phases(self):\n        return []\n"), "phases"),
        (task(attrs="    image = 'ami-1'\n"), "machine"),
        (task(attrs="    instance_type = 'g4dn.xlarge'\n"), "machine"),
        (task(attrs="    volume_size = 100\n"), "machine"),
        (task("url = f'http://{env.vm_ip}:3000/x'"), "ports"),
        (task("url = (env.vm_ip, 8000)"), "ports"),
    ],
)
def test_each_reason(index: tool.Index, source: str, reason: str) -> None:
    assert reasons(index, source) == {reason}


UTILS = "from evaluation_examples.task_class import generated_task_utils as u\n"


def util(body: str, attrs: str = "", top: str = "") -> str:
    return task(body, attrs=attrs, top=UTILS + top)


def steps(value: str) -> str:
    return task(f"setup_controller = env.setup_controller\n        setup_controller.setup({value})")


@pytest.mark.parametrize(
    "source",
    [
        util("u.evaluate_metric(env, metric_name='compare_files', result_spec={'type': 'vm_file', 'path': env.x},"
             " expected_spec=None)"),
        util("want = {'type': 'vm_file'}\n        u.evaluate_metric(env, metric_name=self.METRIC, result_spec=want)",
             attrs="    METRIC = 'compare_files'\n"),
        util("u.evaluate_metric_list(env, metric_names=['compare_files', 'is_playing'], "
             "result_specs=[{'type': 'vm_file'}, None])"),
        util("u.get_evaluator_state(env, {'type': 'vm_file'})"),
        util("u.evaluate_metric(env, metric_name='compare_files', "
             "postconfig=[{'type': 'sleep', 'parameters': {'seconds': env.n}}])"),
        util("u.run_postconfig(env, self.after)", attrs="    after = [{'type': 'sleep'}]\n"),
        task(attrs="    config = [{'type': 'download', 'parameters': {}}]\n"),
        task(attrs="    evaluator = {'func': 'compare_files', 'result': {'type': 'vm_file'}}\n"),
        task(attrs="    def setup(self, controller, use_proxy=False):\n        super().setup(controller, use_proxy)\n"),
        task("env.setup_controller.setup(self.config, env.proxy)", attrs="    config = [{'type': 'sleep'}]\n"),
        steps("[{'type': 'sleep', 'parameters': {}}]"),
        task("u = f'http://{env.vm_ip}:{env.server_port}/x'"),
        task("u = f'http://{env.vm_ip}:{env.chromium_port}'"),
        task("u = f'http://{env.vm_ip}:8080/x'"),
        task("p = 9222\n        u = f'http://{env.vm_ip}:{p}/x'"),
        task("host = env.vm_ip\n        u = 'http://' + host + ':' + str(env.vlc_port)"),
        task("u = 'http://' + env.vm_ip + ':' + str(5000) + '/x'"),
        task("u = f'http://{env.vm_ip}:5000'"),
        task("P = 5000\n        u = f\"http://{env.vm_ip}:{P}/x\""),
        task("u = f'http://{env.vm_ip}:5000/x'\n        n = [1] + [env.n + 2]"),
        task("u = f'http://{env.vm_ip}:5000/' + env.path + '?a=' + str(env.n + 1)"),
        task("u = str('http://' + env.vm_ip) + ':5000/x'"),
        task("u = 'http://0.0.0.0:' + '5000' + '/x'"),
        task("host = '0.0.0.0'\n        s = (host, 5000)"),
        task("s = ('0.0.0.0', 5000)"),
        task("u = env.name.replace('a', 'b')"),
        task("s = (env.vm_ip, 5000)"),
        task("c = Controller(env.vm_ip, env.server_port)"),
        task("c = Controller(vm_ip=env.vm_ip, server_port=env.server_port)"),
        task("u = 'http://0.0.0.0:5000/x'"),
        task("when = '09:30'\n        u = f'http://{env.vm_ip}:5000/at/09:30'"),
        task("agent = 'Chrome/120.0.0.0 Safari'"),
        task("u = f'{log(f\"http://{env.vm_ip}:5000\")} done'"),
    ],
)
def test_what_is_written_out_can_still_run(index: tool.Index, source: str) -> None:
    assert reasons(index, source) == set()


@pytest.mark.parametrize(
    "source",
    [
        task("u = f'http://{env.vm_ip}:8765/x'"),
        task("p = 1234\n        u = f'{env.vm_ip}:{p}'"),
        task("u = f'http://{env.vm_ip}/x'"),
        task("u = 'https://' + env.vm_ip"),
        task("host = env.vm_ip\n        u = f'http://{host}:8765'"),
        task("s = (env.vm_ip, 8765)"),
        task("s = ('0.0.0.0', 3000)"),
        task("u = f'http://{env.vm_ip}/ and http://{env.vm_ip}:5000'"),
        task("connect('0.0.0.0', 3000)"),
        task("c = connect(env.vm_ip, port=22)"),
        task("u = 'http://0.0.0.0:8765/x'"),
        task("u = 'http://0.0.0.0/x'"),
        task("u = f'http://0.0.0.0:{8765}/x'"),
        task("p = 8765\n        u = 'x' + log(f'http://0.0.0.0:{p}')"),
    ],
)
def test_a_port_the_desktop_does_not_forward(index: tool.Index, source: str) -> None:
    assert reasons(index, source) == {"ports"}


def test_every_forwarded_port_and_no_other_is_allowed(index: tool.Index) -> None:
    for port in osworld_free.CONTAINER_PORTS:
        assert reasons(index, task(f"u = f'http://{{env.vm_ip}}:{port}'")) == set()
    assert tool.CONTAINER_PORTS is osworld_free.CONTAINER_PORTS


def test_an_open_helper_is_found_from_the_checkout_not_from_a_list(repo: Path) -> None:
    (repo / "evaluation_examples" / "task_class" / "other_utils.py").write_text(
        "from desktop_env.evaluators import metrics\n"
        "def _pick(n):\n    return getattr(metrics, n)\n"
        "def never_heard_of(env, metric_name):\n    return _pick(metric_name)\n"
        "def plain(env, metric_name):\n    return 1\n",
        encoding="utf-8",
    )
    found = tool.Index(repo)
    module = "evaluation_examples.task_class.other_utils"
    top = f"from {module} import never_heard_of, plain\n"
    assert (module, "never_heard_of") in found.open and (module, "plain") not in found.open
    assert reasons(found, task("never_heard_of(env, 'compare_files')", top=top)) == set()
    assert reasons(found, task("plain(env, env.name)", top=top)) == set()
    assert tool.classify(task("never_heard_of(env, env.name)", top=top).encode(), found)[1] == {"unknown metric"}


UNCLEAR_TASKS = [
    (util("u.evaluate_metric(env, metric_name=env.metric_name)"), "unknown metric"),
    (util("u.get_evaluator_state(env, **env.kw)"), "unknown metric"),
    (util("u.get_evaluator_state(*env.args)"), "unknown metric"),
    (util("u.evaluate_metric(env, metric_name='compare_files', result_spec=env.spec)"), "unknown metric"),
    (util("u.evaluate_metric(env, metric_name='compare_files', result_spec={'type': env.t})"), "unknown metric"),
    (util("u.evaluate_metric(env, metric_name='compare_files', result_spec={'type': 'vm_file', **env.more})"),
     "unknown metric"),
    (util("n = 'compare_files'\n        n = env.n\n        u.evaluate_metric(env, metric_name=n)"), "unknown metric"),
    (util("names = ['compare_files']\n        names.append(env.n)\n"
          "        u.evaluate_metric_list(env, metric_names=names, result_specs=[])"), "unknown metric"),
    (util("u.get_evaluator_state(env, env.spec)"), "unknown metric"),
    (util("f = u.evaluate_metric"), "unknown metric"),
    (util("getattr(u, 'evaluate_metric')"), "unknown metric"),
    (util("u.wraps_without_a_name(env, {'type': 'vm_file'})"), "unknown metric"),
    (task(attrs="    evaluator = {'func': pick()}\n"), "unknown metric"),
    (task("x = {'func': env.f, 'result': None}"), "unknown metric"),
    (task(attrs="    evaluator = {'func': 'compare_files', 'expected': {'type': KIND}}\n"), "unknown metric"),
    (steps("env.steps"), "unknown setup step"),
    (steps("[{'type': env.kind, 'parameters': {}}]"), "unknown setup step"),
    (steps("[{**env.step, 'type': 'sleep'}]"), "unknown setup step"),
    (steps("config=build()"), "unknown setup step"),
    (task(attrs="    config = build()\n"), "unknown setup step"),
    (task("self.config.append(env.step)", attrs="    config = []\n"), "unknown setup step"),
    (task("run = env.setup_controller.setup"), "unknown setup step"),
    (util("u.run_postconfig(env, env.after)"), "unknown setup step"),
    (util("u.evaluate_metric(env, metric_name='compare_files', postconfig=env.after)"), "unknown setup step"),
    (task("u = f'http://{env.vm_ip}:{env.port}'"), "unknown port"),
    (task("u = f'http://{env.vm_ip}:80{env.more}'"), "unknown port"),
    (task("u = 'http://{}:{}'.format(env.vm_ip, env.port)"), "unknown port"),
    (task("u = 'http://%s:8765' % env.vm_ip"), "unknown port"),
    (task("self.host = env.vm_ip"), "unknown port"),
    (task("s = (env.vm_ip, env.port)"), "unknown port"),
    (task("P = 5000\n        u = f'http://{env.vm_ip}:{5000+1}'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{env.vm_ip}:{P+1}'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{env.vm_ip}:{env.server_port+1}/x'"), "unknown port"),
    (task("P = 5000\n        u = 'http://' + env.vm_ip + ':' + str(8080+env.n)"), "unknown port"),
    (task("P = 5000\n        u = 'http://' + env.vm_ip + ':' + '5000' + env.more"), "unknown port"),
    (task("P = 5000\n        u = f'http://{env.vm_ip}:{5000}1/x'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{env.vm_ip}:{5000}' + '1'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{env.vm_ip}:5000' + '1'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{env.vm_ip}:{5000:05d}'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{env.vm_ip}:{5000!r}/x'"), "unknown port"),
    (task("P = 5000\n        u = f'http://0.0.0.0:{5000+1}'"), "unknown port"),
    (task("P = 5000\n        u = f'http://0.0.0.0:{P+1}'"), "unknown port"),
    (task("P = 5000\n        u = f'http://0.0.0.0:{env.server_port+1}/x'"), "unknown port"),
    (task("P = 5000\n        u = 'http://0.0.0.0:' + str(8080+env.n)"), "unknown port"),
    (task("P = 5000\n        u = 'http://0.0.0.0:' + '5000' + env.more"), "unknown port"),
    (task("P = 5000\n        u = f'http://0.0.0.0:{5000}1/x'"), "unknown port"),
    (task("P = 5000\n        u = f'http://0.0.0.0:{5000}' + '1'"), "unknown port"),
    (task("P = 5000\n        u = f'http://0.0.0.0:5000' + '1'"), "unknown port"),
    (task("P = 5000\n        u = f'http://0.0.0.0:{5000:05d}'"), "unknown port"),
    (task("P = 5000\n        u = f'http://0.0.0.0:{5000!r}/x'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{{vm_ip}}:{5000+1}'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{{vm_ip}}:{P+1}'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{{vm_ip}}:{env.server_port+1}/x'"), "unknown port"),
    (task("P = 5000\n        u = 'http://{vm_ip}:' + str(8080+env.n)"), "unknown port"),
    (task("P = 5000\n        u = 'http://{vm_ip}:' + '5000' + env.more"), "unknown port"),
    (task("P = 5000\n        u = f'http://{{vm_ip}}:{5000}1/x'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{{vm_ip}}:{5000}' + '1'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{{vm_ip}}:5000' + '1'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{{vm_ip}}:{5000:05d}'"), "unknown port"),
    (task("P = 5000\n        u = f'http://{{vm_ip}}:{5000!r}/x'"), "unknown port"),
    (task("P = 5000\n        u = 'http://0.0.0.0:5000' + env.more"), "unknown port"),
    (task("P = 5000\n        u = f'http://0.0.0.0:5000{env.more}'"), "unknown port"),
    (task("P = 5000\n        u = 'http://{vm_ip}:5000' + env.more"), "unknown port"),
    (task("P = 5000\n        u = f'http://{env.vm_ip}:5000' + env.more"), "unknown port"),
    (task("u = f'at {env.vm_ip} then http://{env.vm_ip}:5000' + env.more"), "unknown port"),
    (task("u = ('0.0.0.0', env.port)"), "unknown port"),
    (task("u = ':'.join(['0.0.0.0', '3000'])"), "unknown port"),
    (task("def go(h, p):\n            pass\n        go('0.0.0.0', 3000)"), "unknown port"),
    (task("u = f'http://{env.vm_ip}:5000'.replace('5000', '8765')"), "unknown port"),
    (task("base = 'http://0.0.0.0:5000'\n        u = base.replace('5000', '8765')"), "unknown port"),
    (task("u = 'http://{vm_ip}:5000'.replace('5000', env.p)"), "unknown port"),
    ("def (:", "syntax"),
    ("", "empty"),
    (task("exec('x')"), "dynamic code"),
    (task("eval('x')"), "dynamic code"),
    (task("__import__('os')"), "dynamic code"),
    (task("import importlib"), "dynamic code"),
    (task("getattr(metrics, env.name)(1)"), "dynamic getattr"),
    (task("m = metrics"), "passes a module"),
    (task(top="from desktop_env.evaluators.metrics import not_there\n"), "unknown import"),
    (task(top="from desktop_env.nothing import x\n"), "unknown import"),
    (task(top="import desktop_env.nothing\n"), "unknown import"),
    (task(top="from evaluation_examples.task_class.task_002 import x\n"), "unknown import"),
    (task("metrics.not_there(1)"), "unknown name"),
    (task("getattr(metrics, 'not_there')"), "unknown name"),
    (task("import os\n        os.environ['SOME_KEY']"), "environment read"),
    (task("import os\n        os.getenv(env.name)"), "environment read"),
    (task("from os import environ\n        dict(environ)"), "environment read"),
    (task(attrs="    image = IMAGE\n", top="IMAGE = None\n"), "unusual setting"),
    (task(attrs="    platform = pick()\n"), "unusual setting"),
    (task(attrs="    volume_size = '30'\n"), "unusual setting"),
    (task(f"x = a{'.b' * 300}"), "could not be read"),
]


@pytest.mark.parametrize(("source", "word"), UNCLEAR_TASKS)
def test_what_cannot_be_read_surely_is_unclear_and_says_why(index: tool.Index, source: str, word: str) -> None:
    assert tool.classify(source.encode(), index) == ({"unclear"}, {word})


def test_a_setup_step_picked_by_a_computed_name(index: tool.Index) -> None:
    found = tool.classify(task("getattr(env.setup_controller, env.name)()").encode(), index)
    assert found == ({"unclear"}, {"unknown setup step", "dynamic getattr"})


def test_every_unclear_word_has_a_task() -> None:
    assert {word for _source, word in UNCLEAR_TASKS + UNSURE} == set(tool.UNCLEAR)


def test_a_task_can_be_unclear_for_several_reasons(index: tool.Index) -> None:
    found, why = tool.classify(task("exec('x')\n        m = metrics").encode(), index)
    assert found == {"unclear"} and why == {"dynamic code", "passes a module"}


def test_the_pick_rule(index: tool.Index) -> None:
    numbers = [f"{n:03d}" for n in range(1, 21)]
    expected = sorted(numbers, key=lambda n: hashlib.sha256(f"osworld-v2.1:{n}".encode()).hexdigest())[:5]
    assert tool.pick(numbers) == expected == tool.pick(list(reversed(numbers)))
    assert tool.pick(["002", "001"]) == tool.pick(["001", "002"])



# --- the general rules that keep a task out when a static read cannot be sure ---------------------------


def plain(body: str = "pass", head: str = HEAD, bases: str = "BaseTask", top: str = "", attrs: str = "",
          end: str = "TASK_CLASS = Task001\n") -> str:
    return (
        f"{head}{top}\nclass Task001({bases}):\n    instruction = '{MARKER}'\n{attrs}"
        f"    def evaluate(self, env):\n        {body}\n        return 1.0\n{end}"
    )


REQUESTS = "import requests\n"
UNSURE = [
    # the task class does not plainly rest on OSWorld's BaseTask
    (plain(head="from elsewhere import Mystery\n", bases="Mystery"), "unusual task class"),
    (plain(head="from elsewhere import BaseTask\n"), "unusual task class"),
    (plain(top="from elsewhere import Extra\n", bases="Extra, BaseTask"), "unusual task class"),
    (plain(top="from desktop_env.controllers.setup import SetupController\n", bases="SetupController, BaseTask"),
     "unusual task class"),
    (plain(top="BaseTask = object\n"), "unusual task class"),
    (plain(top="import elsewhere\n@elsewhere.change\n"), "unusual task class"),
    (plain(end="TASK_CLASS = build()\n"), "unusual task class"),
    (plain(top="from elsewhere import Other\n", end="TASK_CLASS = Other\n"), "unusual task class"),
    (plain(end="from elsewhere import get_task\n"), "unusual task class"),
    (plain(end="class Plain:\n    pass\ndef get_task():\n    return Plain()\n"), "unusual task class"),
    (f"x = '{MARKER}'\n", "unusual task class"),
    (plain(head="from desktop_env.task_base import BaseTask as B\nB = pick()\n", bases="B"), "unusual task class"),
    (plain(end="TASK_CLASS, other = Task001, 1\n"), "unusual task class"),
    # a machine field is set in a way that was not judged
    (plain(top="class M:\n    image = 'ami-1'\n", bases="M, BaseTask"), "unusual setting"),
    (plain(attrs="    class Config:\n        image = 'ami-1'\n"), "unusual setting"),
    (plain(attrs="    if True:\n        instance_type = 'g5.xlarge'\n"), "unusual setting"),
    (plain(attrs="    volume_size, other = 500, 1\n"), "unusual setting"),
    (plain(attrs="    @property\n    def image(self):\n        return 'ami-1'\n"), "unusual setting"),
    (plain(end="Task001.image = 'ami-1'\nTASK_CLASS = Task001\n"), "unusual setting"),
    (plain("env.platform = 'windows'"), "unusual setting"),
    (plain("setattr(self, 'image', 'ami-1')"), "unusual setting"),
    (plain("self.__setattr__('image', 'ami-1')"), "unusual setting"),
    (plain("self.update(image='ami-1')"), "unusual setting"),
    (plain("self.update({'image': 'ami-1'})"), "unusual setting"),
    (plain("self.update([('image', 'ami-1')])"), "unusual setting"),
    (plain("self.setdefault('image', 'ami-1')"), "unusual setting"),
    (plain("extra = dict(user_simulator=env.sim)"), "unusual setting"),
    (plain("self.__class__(platform='windows')"), "unusual setting"),
    (plain(end="TASK_CLASS = lambda: Task001(**load())\n"), "unusual setting"),
    (plain("self.update(env.more)"), "unusual setting"),
    # environment reads under another name
    (plain("len(e)", top="from os import environ as e\n"), "environment read"),
    (plain("g('SOME_KEY')", top="from os import getenv as g\n"), "environment read"),
    (plain("x.environ['SOME_KEY']", top="import os as x\n"), "environment read"),
    # a network call whose address is not the task's own machine
    (plain("requests.get('https://example.com/a')", top=REQUESTS), "network call"),
    (plain("requests.post(env.url, json={})", top=REQUESTS), "network call"),
    (plain("requests.request('GET', env.url)", top=REQUESTS), "network call"),
    (plain("requests.get(**env.kw)", top=REQUESTS), "network call"),
    (plain("requests.Session()", top=REQUESTS), "network call"),
    (plain("f = requests.get", top=REQUESTS), "network call"),
    (plain("r.get('http://example.com')", top="import requests as r\n"), "network call"),
    (plain("fetch('http://example.com')", top="from requests import get as fetch\n"), "network call"),
    (plain("get('http://example.com')", top="from requests import *\n"), "network call"),
    (plain("s.requests.get('http://example.com')", top="from desktop_env.controllers import setup as s\n"),
     "network call"),
    (plain("httpx.Client()", top="import httpx\n"), "network call"),
    (plain("aiohttp.ClientSession()", top="import aiohttp\n"), "network call"),
    (plain("urllib.request.urlopen('http://example.com')", top="import urllib.request\n"), "network call"),
    (plain("urllib3.PoolManager()", top="import urllib3\n"), "network call"),
    (plain("socket.create_connection(('example.com', 80))", top="import socket\n"), "network call"),
    (plain("http.client.HTTPConnection('example.com')", top="import http.client\n"), "network call"),
    (plain("websockets.connect('ws://example.com')", top="import websockets\n"), "network call"),
    (plain("requests.get('http://0.0.0.0:5000@example.com/')", top=REQUESTS), "network call"),
    (plain("u = urllib", top="import urllib.request\n"), "network call"),
    (plain("requests.get('http://example.com', host='http://{vm_ip}:5000')", top=REQUESTS), "network call"),
    (plain("asyncio.open_connection('example.com', 80)", top="import asyncio\n"), "network call"),
    # the machine's address, reached without vm_ip or filled with something else
    (plain("env.provider.name"), "unknown port"),
    (plain("env.thing.get_ip_address('x')"), "unknown port"),
    (plain("env.manager.list()"), "unknown port"),
    (plain("u = env.controller.http_server.replace('5000', '8765')"), "unknown port"),
    (plain("u = env.setup_controller.http_server"), "unknown port"),
    (plain("getattr(env, 'provider')"), "unknown port"),
    (plain("vm_ip = env.other\n        u = f'http://{vm_ip}:5000/'"), "unknown port"),
    (plain("check(vm_ip='example.com')"), "unknown port"),
    # code that picks what to run while it runs
    (plain("self.__dict__.clear()"), "dynamic code"),
    (plain("vars(env)"), "dynamic code"),
    (plain("globals()"), "dynamic code"),
    (plain("locals()"), "dynamic code"),
    (plain("sys.modules.clear()", top="import sys\n"), "dynamic code"),
    (plain("m.clear()", top="from sys import modules as m\n"), "dynamic code"),
    (plain(top="import runpy\n"), "dynamic code"),
    (plain(top="import pkgutil\n"), "dynamic code"),
    (plain("operator.attrgetter('a')(env)", top="import operator\n"), "dynamic code"),
    (plain("m('a')(env)", top="from operator import methodcaller as m\n"), "dynamic code"),
    (plain("getattr(env, env.name)"), "dynamic getattr"),
    (plain("setattr(env, env.name, 1)"), "dynamic getattr"),
    (plain("g = getattr"), "dynamic getattr"),
    # a program or a browser started on the host itself
    (plain("subprocess.run(['ls'])", top="import subprocess\n"), "starts a program"),
    (plain("s.Popen(env.cmd)", top="import subprocess as s\n"), "starts a program"),
    (plain("go(['ls'])", top="from subprocess import check_output as go\n"), "starts a program"),
    (plain("x.os.system('ls')", top="import shutil\nimport os\nimport os as x\n"), "starts a program"),
    (plain("os.path.os.system('ls')", top="import shutil\nimport os\nimport os as x\n"), "starts a program"),
    (plain("shutil.os.popen('ls')", top="import shutil\nimport os\nimport os as x\n"), "starts a program"),
    (plain("os.system('ls')", top="import os\n"), "starts a program"),
    (plain("o.popen('ls')", top="import os as o\n"), "starts a program"),
    (plain("run('ls')", top="from os import system as run\n"), "starts a program"),
    (plain("o = os\n        o.system('ls')", top="import os\n"), "starts a program"),
    (plain("getattr(os, 'system')('ls')", top="import os\n"), "starts a program"),
    (plain("os.execvp('ls', [])", top="import os\n"), "starts a program"),
    (plain("os.spawnl(0, 'ls')", top="import os\n"), "starts a program"),
    (plain("os.posix_spawn('ls', [], {})", top="import os\n"), "starts a program"),
    (plain("system('ls')", top="from os import *\n"), "starts a program"),
    (plain("asyncio.create_subprocess_exec('ls')", top="import asyncio\n"), "starts a program"),
    (plain("asyncio.create_subprocess_shell('ls')", top="import asyncio\n"), "starts a program"),
    (plain("env.loop.subprocess_exec(None, 'ls')"), "starts a program"),
    (plain("pty.spawn('sh')", top="import pty\n"), "starts a program"),
    (plain(top="import multiprocessing as mp\n"), "starts a program"),
    (plain(top="from concurrent.futures import ProcessPoolExecutor\n"), "starts a program"),
    (plain("import playwright"), "starts a program"),
    (plain(top="from playwright.sync_api import sync_playwright as sp\n"), "starts a program"),
    (plain(top="import selenium.webdriver as browser\n"), "starts a program"),
    (plain(top="from selenium import webdriver\n"), "starts a program"),
    (plain("webbrowser.open(env.url)", top="import webbrowser\n"), "starts a program"),
    # sys.modules reached another way
    (plain("getattr(sys, 'modules')", top="import sys\n"), "dynamic code"),
    (plain("getattr(s, 'modules')", top="import sys as s\n"), "dynamic code"),
    (plain("s.modules.clear()", top="import sys as s\n"), "dynamic code"),
    (plain("s = sys\n        s.modules.clear()", top="import sys\n"), "dynamic code"),
    (plain("a, b = sys, 1\n        c = a\n        getattr(c, 'modules')", top="import sys\n"), "dynamic code"),
    # a field whose name is worked out while the task runs
    (plain("self[env.key] = 'ami-1'"), "unusual setting"),
    (plain("for k, v in env.more:\n            self[k] = v"), "unusual setting"),
    (plain("self.setdefault(env.key, 1)"), "unusual setting"),
    (plain("self.__setitem__(env.key, 1)"), "unusual setting"),
    (plain(end="task = Task001()\ntask[KEY] = 1\nTASK_CLASS = Task001\n"), "unusual setting"),
    (plain(end="made = Task001()\nmade[KEY] = 1\nTASK_CLASS = Task001\n"), "unusual setting"),
]


@pytest.mark.parametrize(("source", "word"), UNSURE)
def test_a_task_we_cannot_be_sure_of_is_left_out(index: tool.Index, source: str, word: str) -> None:
    assert tool.classify(source.encode(), index) == ({"unclear"}, {word})


@pytest.mark.parametrize(
    "source",
    [
        plain("requests.get(f'http://{env.vm_ip}:5000/state', timeout=3000)", top=REQUESTS),
        plain("requests.get(f'http://{env.vm_ip}:5000/state', timeout=8000)", top=REQUESTS),
        task("u = f'http://{env.vm_ip}:5000/x'\n        n = 8000"),
        task("u = f'http://{env.vm_ip}:5000/x'\n        s = 'wait :3000'"),
        task("u = 'http://{vm_ip}:5000/x'\n        n = 3000"),
    ],
)
def test_a_number_that_is_not_the_machines_port(index: tool.Index, source: str) -> None:
    assert reasons(index, source) == set()


GO = "def go(host, p=0):\n    return f'http://{host}:3000'\n"


@pytest.mark.parametrize(
    "source",
    [
        task("u = 'http://' + env.vm_ip + ':3000'"),
        task("u = 'http://' + env.vm_ip + ':' + '8000'"),
        task("p = 3000\n        u = 'http://' + env.vm_ip + ':' + str(p)"),
        task("u = '%s:3000' % env.vm_ip"),
        task("u = '%s:3000/%d' % (env.vm_ip, 5000)"),
        task("u = 'http://{}:3000'.format(env.vm_ip)"),
        task("u = 'http://{}:3000/{}'.format(env.vm_ip, 5000)"),
        task("u = ':'.join([env.vm_ip, '3000'])"),
        task("u = ''.join([env.vm_ip, ':3000'])"),
        task("u = '{vm_ip}' + ':3000'"),
        task("u = '{vm_ip}:{p}'.format(p=3000)"),
        task("u = '{vm_ip}:%d' % 3000"),
        task("u = 'http://0.0.0.0:{}/x'.format(8765)"),
        task("u = 'http://0.0.0.0:%d/x' % 8765"),
        task("u = ''.join(['http://0.0.0.0:', '8765'])"),
        task("u = 'http://0.0.0.0:'\n        v = u + '8765'"),
        task("s = (env.vm_ip, 3000)"),
        task("go(env.vm_ip)", top=GO),
        task("go(env.vm_ip, 5000)", top=GO),
        task("from functools import partial\n        partial(go, env.vm_ip, 5000)", top=GO),
        task("connect(env.vm_ip, 8000)"),
        task("Thread(target=go, args=(env.vm_ip, 5000))", top=GO),
        task("pool.submit(go, env.vm_ip, 5000)", top=GO),
    ],
)
def test_an_odd_address_shape_is_still_left_out(index: tool.Index, source: str) -> None:
    found, why = tool.classify(source.encode(), index)
    assert "ports" in found or "unknown port" in why


@pytest.mark.parametrize("host", ["0.0.0.0", "{vm_ip}"])
def test_a_port_with_something_joined_on_is_not_taken_as_written(index: tool.Index, host: str) -> None:
    found = tool.classify(task(f"u = 'http://{host}:80' + env.more").encode(), index)
    assert found == ({"ports", "unclear"}, {"unknown port"})


class OddError(Exception):
    pass


@pytest.mark.parametrize(
    ("error", "name"),
    [
        (RecursionError(), "RecursionError"),
        (urllib.error.URLError(MARKER), "URLError"),
        (OddError(MARKER), "other"),
        (type("Marked", (Exception,), {"__module__": "json"})(), "other"),
    ],
)
def test_only_pythons_own_errors_are_named(error: Exception, name: str) -> None:
    assert tool._error_name(error) == name


@pytest.mark.parametrize(("error", "name"), [(KeyError, "KeyError"), (OddError, "other")])
def test_not_one_task_read_fails_and_names_only_built_in_errors(
    repo: Path, monkeypatch: pytest.MonkeyPatch, run: Any, error: type[Exception], name: str
) -> None:
    def broken(source: bytes, index: tool.Index) -> tuple[set[str], set[str]]:
        raise error(MARKER)

    monkeypatch.setattr(tool, "classify", broken)
    code, out = run(Opener(release(repo, monkeypatch, {"001": task(), "002": task()})))
    assert code == 1 and f"    could not be read: 2\n      {name}: 2\n" in out
    assert "stopped: not one task file could be read" in out and "Can run first" not in out
    assert MARKER not in out and "OddError" not in out


@pytest.mark.parametrize(
    "top",
    [
        "from desktop_env.task_base import MultiPhaseTask as Base\n",
        "from desktop_env import task_base as tb\nBase = None\nfrom desktop_env.task_base import MultiPhaseTask as P\n",
    ],
)
def test_phases_under_any_name(index: tool.Index, top: str) -> None:
    base = "P" if " as P" in top else "Base"
    assert reasons(index, plain(top=top, bases=base)) >= {"phases"}


@pytest.mark.parametrize(
    "source",
    [
        *(plain(top=f"import {name}\n") for name in (
            "boto3", "botocore.client", "bedrock", "langchain", "langchain_openai", "vertexai", "ollama",
            "huggingface_hub", "transformers",
        )),
        *(plain(f"u = 'https://{host}/v1'") for host in (
            "openrouter.ai", "x.openai.azure.com", "bedrock-runtime.us.amazonaws.com", "api.groq.com",
            "api.mistral.ai", "api.deepseek.com", "api.together.xyz", "dashscope.aliyuncs.com",
        )),
    ],
)
def test_more_ai_services(index: tool.Index, source: str) -> None:
    assert reasons(index, source) == {"ai_model"}


@pytest.mark.parametrize(
    "source",
    [
        plain("getters.get_googledrive_file(env, {})"),
        plain("env.setup_controller._googledrive_setup()"),
        plain("env.setup_controller._login_setup()"),
        plain("env.setup_controller.setup([{'type': 'login', 'parameters': {}}])"),
        plain("env.setup_controller.setup([{'type': KIND, 'parameters': {}}])", top="KIND = 'login'\n"),
        plain("env.setup_controller.setup([{'type': 'googledrive', 'parameters': {}}])"),
        plain(top="from pydrive.auth import GoogleAuth\n", body="GoogleAuth()"),
        plain(top="from googleapiclient.discovery import build\n"),
        plain(top="import gspread\n"),
    ],
)
def test_a_google_account_is_needed(index: tool.Index, source: str) -> None:
    assert reasons(index, source) == {"google"}


URL = "f'http://{env.vm_ip}:5000/x'"


@pytest.mark.parametrize(
    "source",
    [
        # ordinary shapes of a task
        plain(bases="B", head="from desktop_env.task_base import BaseTask as B\n"),
        plain(head="from desktop_env.desktop_env import BaseTask\n"),
        plain(head="from desktop_env import task_base as tb\n", bases="tb.BaseTask"),
        plain(top="class Words:\n    def word(self):\n        return 'a'\n", bases="Words, BaseTask"),
        plain(top="from enum import Enum\nclass Kind(Enum):\n    A = 1\n"),
        plain(end="def get_task():\n    return Task001()\n"),
        plain(end="def get_task():\n    task = Task001()\n    return task\n"),
        plain(end="TASK_CLASS = lambda: Task001()\n"),
        plain(end="TASK_CLASS = Task001\nif __name__ == '__main__':\n    print(TASK_CLASS().id)\n"),
        f"TASK_DATA = {{'id': '001', 'instruction': '{MARKER}', 'config': [], 'platform': 'linux'}}\n",
        HEAD + f"TASK_DATA = {{'instruction': '{MARKER}'}}\ndef get_task():\n    return BaseTask(**TASK_DATA)\n",
        # words that are also machine fields, used for something else
        plain(attrs="    def __init__(self, **kwargs):\n        super().__init__(**kwargs)\n"),
        plain("image = env.shot\n        platform = 'windows'"),
        plain("helper(image=env.shot)"),
        plain("self.check(platform=env.p)"),
        plain("sys.platform.startswith('win')", top="import sys\n"),
        plain("u = {'image': None, 'platform': 'linux'}"),
        plain("g('HOME')", top="from os import getenv as g\n"),
        plain("getattr(env, 'action_history', [])"),
        # calls to the task's own machine
        plain(f"requests.get({URL}, timeout=5)", top=REQUESTS),
        plain(f"u = {URL}\n        requests.post(url=u, json={{}})", top=REQUESTS),
        plain("base = f'http://{env.vm_ip}:5000'\n        requests.get(base + '/x')", top=REQUESTS),
        plain("requests.request('GET', 'http://' + env.vm_ip + ':' + str(env.server_port))", top=REQUESTS),
        plain("requests.get(env.controller.http_server + '/screenshot')", top=REQUESTS),
        plain("requests.get(f'{env.setup_controller.http_server}/terminal')", top=REQUESTS),
        plain(f"try:\n            requests.get({URL})\n        except requests.exceptions.RequestException:\n"
              "            pass", top=REQUESTS),
        plain(f"urllib.request.urlopen(urllib.request.Request({URL}))", top="import urllib.request\n"),
        plain("socket.create_connection((env.vm_ip, 5000))", top="import socket\n"),
        plain("u = 'https://example.com/only-mentioned'", top=REQUESTS),
        # commands sent to the VM
        plain("env.controller.execute_python_command('import subprocess; subprocess.Popen([1])')"),
        plain("env.controller.run_bash_script('google-chrome &')"),
        plain("env.setup_controller.setup([{'type': 'execute', 'parameters': "
              "{'command': ['python', '-c', 'import os; os.system(1)']}}])"),
        # reading sys and os, and a field of the task's own dicts
        plain("sys.path.append('x')\n        sys.platform.startswith('linux')", top="import sys\n"),
        plain("s = sys\n        s.path.append('x')", top="import sys\n"),
        plain("os.path.join('a', 'b')", top="import os\n"),
        plain("self.cache[env.key] = 1\n        self['note'] = 2"),
        # "login" used as an everyday word
        plain("env.page.locator('login')"),
        plain("creds = {'login': 'a', 'field': 'login'}"),
        plain("x = 'login'"),
    ],
)
def test_an_ordinary_shape_is_not_left_out(index: tool.Index, source: str) -> None:
    assert reasons(index, source) == set()


PANDAS = "import pandas as pd\n"


@pytest.mark.parametrize(
    ("source", "word"),
    [
        *((plain(f"pd.{name}('https://example.com/a')", top=PANDAS), "network call") for name in (
            "read_csv", "read_json", "read_html", "read_excel", "read_parquet", "read_table", "read_xml",
        )),
        (plain("read_csv(filepath_or_buffer='http://example.com/a')", top="from pandas import read_csv\n"),
         "network call"),
        (plain("go('http://example.com/a')", top="from pandas import read_csv as go\n"), "network call"),
        (plain("u = 'https://example.com'\n        pd.read_csv(u + '/a')", top=PANDAS), "network call"),
        (plain("pd.read_csv(f'https://{env.host}/a')", top=PANDAS), "network call"),
        (plain("gdown.download(env.url)", top="import gdown\n"), "network call"),
        (plain("yt_dlp.YoutubeDL()", top="import yt_dlp\n"), "network call"),
        (plain("wget.download(env.url)", top="import wget\n"), "network call"),
        (plain("ftplib.FTP(env.host)", top="import ftplib\n"), "network call"),
        (plain("paramiko.SSHClient()", top="import paramiko\n"), "network call"),
        (plain("docker.from_env()", top="import docker\n"), "starts a program"),
        (plain(top="from docker import from_env\n"), "starts a program"),
    ],
)
def test_more_ways_out(index: tool.Index, source: str, word: str) -> None:
    assert tool.classify(source.encode(), index) == ({"unclear"}, {word})


@pytest.mark.parametrize(
    "source",
    [
        plain("pd.read_csv('/home/user/a.csv')", top=PANDAS),
        plain("pd.read_csv(env.path)", top=PANDAS),
        plain(f"pd.read_json({URL})", top=PANDAS),
    ],
)
def test_a_reader_of_a_file_or_of_the_own_machine(index: tool.Index, source: str) -> None:
    assert reasons(index, source) == set()


@pytest.mark.parametrize(
    ("source", "reason"),
    [
        (plain(top="from google.cloud import storage\n"), "google"),
        (plain(top="import google.cloud.storage\n"), "google"),
        (plain(top="import perplexity\n"), "ai_model"),
        (plain(top="from azure.ai.inference import ChatCompletionsClient\n"), "ai_model"),
        (plain(top="from azure import cognitiveservices\n"), "ai_model"),
    ],
)
def test_more_services(index: tool.Index, source: str, reason: str) -> None:
    assert reasons(index, source) == {reason}


DATA_CLASS = "from dataclasses import dataclass\n@dataclass\nclass Row:\n    platform: str = 'windows'\n    image: str = 'a'\n"


@pytest.mark.parametrize(
    "source",
    [
        plain("return {'score': 1.0, 'details': {'image': True}}"),
        plain("result = {'score': 1.0, 'details': {'image': True}}\n        return result"),
        plain(top="ROWS = [{'platform': 'windows'}, {'platform': 'mac'}]\n", body="len(ROWS)"),
        plain("check({'platform': env.p})"),
        plain("register(self)\n        self.log({'image': True})",
              attrs="    def log(self, row):\n        pass\n"),
        plain(top=DATA_CLASS),
        plain(top="class Row:\n    volume_size = 500\n    def image(self):\n        return 1\n"),
    ],
)
def test_plain_data_is_not_a_setting(index: tool.Index, source: str) -> None:
    assert reasons(index, source) == set()


@pytest.mark.parametrize(
    "source",
    [
        plain("d = {'image': 'ami-1'}\n        self.update(d)"),
        plain("d = {}\n        d.update({'image': 'ami-1'})\n        self.update(d)"),
        plain(end="EXTRA = {'image': 'ami-1'}\nmade = Task001(EXTRA)\nTASK_CLASS = Task001\n"),
        plain(attrs="    def extra(self):\n        return {'image': 'ami-1'}\n",
              body="self.update(self.extra())"),
        plain(attrs="    def apply(self, more):\n        self.update(more)\n",
              body="self.apply({'image': 'ami-1'})"),
        plain("self |= {'image': 'ami-1'}"),
        plain("helper(self, {'image': 'ami-1'})"),
        plain("dict.update(self, {'image': 'ami-1'})"),
        plain(top=DATA_CLASS, bases="Row, BaseTask"),
    ],
)
def test_a_dict_or_class_that_can_set_the_task_is_still_judged(index: tool.Index, source: str) -> None:
    found, why = tool.classify(source.encode(), index)
    assert "unclear" in found and "unusual setting" in why


def loop(steps_list: str, body: str = "env.setup_controller.setup([s])") -> str:
    return plain(f"for s in STEPS:\n            {body}", top=f"STEPS = {steps_list}\n")


def test_a_loop_over_written_out_steps_is_read(index: tool.Index) -> None:
    assert reasons(index, loop("[{'type': 'sleep'}, {'type': 'execute'}]")) == set()


@pytest.mark.parametrize(
    "source",
    [
        loop("[{'type': 'sleep'}, make()]"),
        loop("[{'type': 'sleep'}]", "s['type'] = env.kind\n            env.setup_controller.setup([s])"),
        loop("[{'type': 'sleep'}]", "s = env.step\n            env.setup_controller.setup([s])"),
        loop("env.steps"),
    ],
)
def test_a_loop_over_other_steps_is_not(index: tool.Index, source: str) -> None:
    assert "unknown setup step" in tool.classify(source.encode(), index)[1]


@pytest.mark.parametrize(
    "source",
    [task(f"x = a{'.b' * 20_000}"), task(attrs="    note = '" + "a" * 1_100_000 + "'\n")],
    ids=["deep", "big"],
)
def test_a_file_too_deep_or_big_is_left_out_quickly(index: tool.Index, source: str) -> None:
    started = time.process_time()
    assert tool.classify(source.encode(), index) == ({"unclear"}, {"could not be read"})
    assert time.process_time() - started < 3


@pytest.mark.parametrize("error", [RecursionError, ValueError, KeyError, MemoryError])
def test_one_file_the_check_fails_on_does_not_stop_the_run(
    repo: Path, monkeypatch: pytest.MonkeyPatch, run: Any, error: type[Exception]
) -> None:
    routes = release(repo, monkeypatch, {"001": task(), "002": task(f"x = '{MARKER}'"), "003": task()})
    real = tool.classify

    def odd(source: bytes, index: tool.Index) -> tuple[set[str], set[str]]:
        if MARKER.encode() + b"'\n        return" in source:
            raise error(MARKER)
        return real(source, index)

    monkeypatch.setattr(tool, "classify", odd)
    code, out = run(Opener(routes))
    assert code == 0 and "    could not be read: 1\n" in out and "Can run first: 2 tasks: 001 003\n" in out
    assert f"      {error.__name__}: 1\n" in out


@pytest.mark.parametrize("error", [KeyboardInterrupt, SystemExit])
def test_a_stop_is_not_taken_for_an_odd_file(
    repo: Path, monkeypatch: pytest.MonkeyPatch, run: Any, error: type[BaseException]
) -> None:
    routes = release(repo, monkeypatch, {"001": task()})

    def stop(*_: object) -> None:
        raise error

    monkeypatch.setattr(tool, "classify", stop)
    with pytest.raises(error):
        run(Opener(routes))


def test_the_address_put_in_by_format_cannot_be_read(index: tool.Index) -> None:
    source = plain("requests.get('http://{vm_ip}:5000'.format(vm_ip=env.host))", top=REQUESTS)
    assert tool.classify(source.encode(), index) == ({"unclear"}, {"network call", "unknown port"})


def test_no_parser_warning_about_a_task_is_shown(tmp_path: Path) -> None:
    """In a child process: under pytest a warning is captured, so the guard could be removed unseen."""
    child = tmp_path / "child.py"
    child.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "import pytest\n"
        "from evals import osworld_v2_tasks as tool\n"
        "from tests.evals import test_osworld_v2_tasks as t\n"
        "repo = Path(sys.argv[1])\n"
        "for name, text in t.CHECKOUT.items():\n"
        "    (repo / name).parent.mkdir(parents=True, exist_ok=True)\n"
        "    (repo / name).write_text(text, encoding='utf-8')\n"
        "with pytest.MonkeyPatch.context() as patch:\n"
        "    patch.setenv('HF_TOKEN', t.TOKEN)\n"
        "    patch.delenv('GITHUB_STEP_SUMMARY', raising=False)\n"
        "    routes = t.release(repo, patch, {'001': t.task(\"x = '\\\\d'\")})\n"
        "    sys.exit(tool.main(['--osworld-repo', str(repo)], opener=t.Opener(routes)))\n",
        encoding="utf-8",
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT)]), "PYTHONWARNINGS": "default"}
    done = subprocess.run(
        [sys.executable, str(child), str(tmp_path / "repo")], capture_output=True, text=True, env=env, cwd=ROOT
    )
    assert done.returncode == 0 and "Can run first: 1 tasks: 001" in done.stdout
    assert "Warning" not in done.stderr and "escape" not in done.stderr


# --- the run -----------------------------------------------------------------------------------------


class Reply:
    def __init__(self, body: bytes, link: str = "") -> None:
        self.status, self._body, self.headers = 200, body, {"Link": link}

    def read(self, limit: int) -> bytes:
        return self._body[:limit]

    def __enter__(self) -> Reply:
        return self

    def __exit__(self, *_: object) -> None:
        pass


class Opener:
    """Answers by URL part; the first matching route wins. A route is bytes, a status, a Reply or an exception."""

    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.requests: list[urllib.request.Request] = []

    def open(self, request: urllib.request.Request, timeout: float) -> Reply:
        self.requests.append(request)
        assert request.get_header("Authorization") == f"Bearer {TOKEN}" and timeout > 0
        for part, answer in self.routes.items():
            if part in request.full_url:
                if isinstance(answer, list):
                    answer = answer.pop(0) if len(answer) > 1 else answer[0]
                if isinstance(answer, int):
                    raise urllib.error.HTTPError(request.full_url, answer, MARKER, Message(), io.BytesIO())
                if isinstance(answer, BaseException):
                    raise answer
                return answer if isinstance(answer, Reply) else Reply(answer)
        raise urllib.error.HTTPError(request.full_url, 404, MARKER, Message(), io.BytesIO())


def release(repo: Path, monkeypatch: pytest.MonkeyPatch, tasks: dict[str, str]) -> dict[str, Any]:
    """Write the hash list and offline list for these tasks; return the routes that serve them."""
    files = {
        f"task_{n}.py": {"sha256": hashlib.sha256(text.encode()).hexdigest(), "size": len(text.encode())}
        for n, text in tasks.items()
    }
    raw = json.dumps({"files": files}).encode()
    (repo / "benchmark_releases").mkdir(exist_ok=True)
    (repo / "benchmark_releases" / "osworld-v2.1.task_hashes.json").write_bytes(raw)
    (repo / "evaluation_examples" / "test_v2_offline_no_internet.json").write_text(
        json.dumps({"tasks": list(tasks)}), encoding="utf-8"
    )
    monkeypatch.setattr(tool, "HASHES_SHA256", hashlib.sha256(raw).hexdigest())
    routes: dict[str, Any] = {".gitattributes": b"x"}
    routes.update({f"task_{n}.py": text.encode() for n, text in tasks.items()})
    routes["/tree/"] = json.dumps(
        [{"type": "file", "size": 200_000_000, "path": f"{MARKER}.bin"}, {"type": "directory", "size": 0}]
    ).encode()
    return routes


@pytest.fixture()
def run(repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("HF_TOKEN", TOKEN)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    def _run(opener: Opener) -> tuple[int, str]:
        code = tool.main(["--osworld-repo", str(repo)], opener=opener, sleep=lambda _s: None)
        out, err = capfd.readouterr()
        everything = out + err + (summary.read_text(encoding="utf-8") if summary.exists() else "")
        assert TOKEN not in everything and MARKER not in everything
        return code, out

    return _run


def test_the_report(repo: Path, monkeypatch: pytest.MonkeyPatch, run: Any) -> None:
    tasks = {f"{n:03d}": task() for n in range(1, 8)}
    tasks["008"] = task(attrs="    platform = 'windows'\n")
    # A syntax error and a bad escape: both would quote the source line if anything printed a warning or error.
    tasks["009"] = f"def {MARKER} (:"
    tasks["010"] = task(f"x = '{MARKER} \\d'")
    routes = release(repo, monkeypatch, tasks)
    code, out = run(Opener(routes))
    assert code == 0
    assert "  windows: 1\n" in out and "  website: 0\n" in out
    below = "".join(f"    {word}: {int(word == 'syntax')}\n" for word in tool.UNCLEAR)
    assert f"  unclear: 1\n{below}Can run first" in out
    can = ["001", "002", "003", "004", "005", "006", "007", "010"]
    assert f"Can run first: 8 tasks: {' '.join(can)}\n" in out
    assert f"Picked by the written rule: {' '.join(tool.pick(can))}\n" in out
    assert "Assets of the picked tasks: 1.00 GB\n" in out
    assert "fewer than" not in out


def test_fewer_than_five_and_an_unknown_size(repo: Path, monkeypatch: pytest.MonkeyPatch, run: Any) -> None:
    routes = release(repo, monkeypatch, {"001": task(), "002": task(attrs="    platform = 'windows'\n")})
    routes["/tree/"] = 404
    code, out = run(Opener(routes))
    assert code == 0
    assert "Only 1 task can run, fewer than 5.\n" in out and "size not known" in out


def test_tree_pages_are_followed_on_the_same_host_only(repo: Path, monkeypatch: pytest.MonkeyPatch, run: Any) -> None:
    routes = release(repo, monkeypatch, {"001": task()})
    page = json.dumps([{"type": "file", "size": 1_000_000_000}]).encode()
    del routes["/tree/"]
    routes.update({"cursor=2": page, "/tree/": Reply(page, f'<{tool.HUB}/api/tree/x?cursor=2>; rel="next"')})
    assert "2.00 GB" in run(Opener(routes))[1]
    elsewhere = Opener({**routes, "/tree/": Reply(page, '<https://example.org/next>; rel="next"')})
    assert "size not known" in run(elsewhere)[1]
    assert {urllib.parse.urlsplit(r.full_url).hostname for r in elsewhere.requests} == {"huggingface.co"}


def test_no_token_touches_no_network(monkeypatch: pytest.MonkeyPatch, run: Any) -> None:
    monkeypatch.setenv("HF_TOKEN", "")
    opener = Opener({})
    code, out = run(opener)
    assert code == 1 and "HF_TOKEN is missing from the paid-runs environment" in out and not opener.requests


@pytest.mark.parametrize("repo_name", [tool.TASKS_REPO, tool.ASSETS_REPO])
@pytest.mark.parametrize(("status", "words"), [(401, "token was refused"), (403, "read public gated repositories"), (404, "status 404")])
def test_a_refused_dataset_is_named(
    repo: Path, monkeypatch: pytest.MonkeyPatch, run: Any, repo_name: str, status: int, words: str
) -> None:
    routes = {f"{repo_name}/resolve": status, **release(repo, monkeypatch, {"001": task()})}
    opener = Opener(routes)
    code, out = run(opener)
    assert code == 1
    [line] = [x for x in out.splitlines() if "is not readable" in x]
    assert line.startswith(f"https://huggingface.co/datasets/{repo_name} is not readable") and words in line
    assert "can be read" in out and len(opener.requests) == 2  # both asked, no task downloaded


@pytest.mark.parametrize("answer", [b"other bytes", 404, 500])
def test_a_bad_download_names_only_the_task(repo: Path, monkeypatch: pytest.MonkeyPatch, run: Any, answer: Any) -> None:
    routes = release(repo, monkeypatch, {"001": task(), "002": task()})
    routes["task_002.py"] = answer
    opener = Opener(routes)
    code, out = run(opener)
    assert code == 1 and "stopped: task 002 " in out
    assert sum("task_002.py" in r.full_url for r in opener.requests) == (tool.TRIES if answer == 500 else 1)


def test_a_busy_server_is_tried_again(repo: Path, monkeypatch: pytest.MonkeyPatch, run: Any) -> None:
    routes = release(repo, monkeypatch, {"001": task()})
    routes["task_001.py"] = [429, TimeoutError(), Reply(task().encode())]
    assert run(Opener(routes))[0] == 0


def test_an_unexpected_error_prints_no_message(repo: Path, monkeypatch: pytest.MonkeyPatch, run: Any) -> None:
    routes = release(repo, monkeypatch, {"001": task()})
    monkeypatch.setattr(tool, "pick", lambda *_: (_ for _ in ()).throw(RecursionError(MARKER)))
    code, out = run(Opener(routes))
    assert code == 1 and "stopped: RecursionError (stage report)\n" in out


def test_a_changed_hash_list_stops_the_run(repo: Path, monkeypatch: pytest.MonkeyPatch, run: Any) -> None:
    routes = release(repo, monkeypatch, {"001": task()})
    monkeypatch.setattr(tool, "HASHES_SHA256", "0" * 64)
    assert "not the released one" in run(Opener(routes))[1]


def test_a_redirect_to_another_host_drops_the_token() -> None:
    def follow(url: str) -> urllib.request.Request:
        first = urllib.request.Request(f"{tool.HUB}/a", headers={"Authorization": f"Bearer {TOKEN}"})
        new = tool.Redirects().redirect_request(first, io.BytesIO(), 307, "moved", Message(), url)
        assert new is not None
        return new

    assert follow(f"{tool.HUB}/b").has_header("Authorization")
    assert not follow("https://cdn.example.org/b").has_header("Authorization")
    with pytest.raises(tool.Stopped):
        follow("http://huggingface.co/b")


def test_the_workflow() -> None:
    text = (ROOT / ".github" / "workflows" / "osworld-v2-tasks.yml").read_text(encoding="utf-8")
    wf = yaml.safe_load(text)
    assert list(wf[True]) == ["workflow_dispatch"] and not wf[True]["workflow_dispatch"]
    assert wf["permissions"] == {}
    [job] = wf["jobs"].values()
    assert job["environment"] == "paid-runs" and job["runs-on"] == "ubuntu-latest"
    assert job["permissions"] == {"contents": "read"} and "default_branch" in job["if"]
    assert job["env"]["OSWORLD_COMMIT"] == tool.CODE_COMMIT
    [with_token] = [s for s in job["steps"] if "HF_TOKEN" in json.dumps(s)]
    assert with_token["env"] == {"HF_TOKEN": "${{ secrets.HF_TOKEN }}"} and "secrets." not in with_token["run"]
    assert text.count("secrets.") == 1
    [checkout] = [s for s in job["steps"] if "actions/checkout" in s.get("uses", "")]
    assert checkout["with"] == {"ref": "${{ github.event.repository.default_branch }}", "persist-credentials": False}
    assert [s["uses"].split("@")[0] for s in job["steps"] if "uses" in s] == ["actions/checkout"]
    assert "API_KEY" not in text and "pip install" not in text
