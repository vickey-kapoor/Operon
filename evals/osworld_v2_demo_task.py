"""A made-up task of ours in OSWorld 2.0's Python format, for ``python -m evals.osworld_v2 --demo`` (KAN-497).

It is not part of any benchmark: its only job is to take the free run through the same loader, ``DesktopEnv``,
setup and evaluator as a real task. ``desktop_env`` comes from the OSWorld-V2 checkout the runner is given.
"""

from desktop_env.task_base import BaseTask

SETUP_FILE = "/home/user/Desktop/operon-demo-setup.txt"
DONE_FILE = "/home/user/Desktop/operon-demo-done.txt"


class DemoTask(BaseTask):
    id = "000"
    instruction = "In the open terminal, create an empty file named operon-demo-done.txt on the Desktop."

    def setup(self, setup_controller, use_proxy=False):
        setup_controller.execute(["bash", "-c", f"mkdir -p /home/user/Desktop && echo demo > {SETUP_FILE}"])
        # The setup opens the terminal, so the recorded model does not rest on a keyboard shortcut of the image.
        setup_controller.launch(["gnome-terminal", "--maximize"])

    def evaluate(self, env):
        # Half for the setup having run, half for the file the agent was asked to make.
        made = [env.controller.get_file(path) is not None for path in (SETUP_FILE, DONE_FILE)]
        return sum(made) / 2


TASK_CLASS = DemoTask
