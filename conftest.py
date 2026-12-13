"""Fork-owned pytest bootstrap (upstream has no root conftest).

Upstream's suite builds apps through ``create_app``; switch the fork's request
extensions off there so those tests exercise upstream behaviour unchanged.
Fork tests under ``tests/fork/`` pass explicit ``ForkSettings`` instead.
"""

import os

os.environ["FCC_FORK_EXTENSIONS"] = "0"
