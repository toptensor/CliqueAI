import os
import sys
import time
import traceback
from typing import Callable

LOG_FLUSH_SECONDS = 1.0


def run_and_exit(main: Callable[[], None]) -> None:
    """
    Run main, then exit even if a leftover thread would block normal shutdown.
    """
    exit_code = 1
    try:
        main()
        exit_code = 0
    except SystemExit as error:
        if error.code is None:
            exit_code = 0
        elif isinstance(error.code, int):
            exit_code = error.code
        else:
            print(error.code, file=sys.stderr)
    except BaseException:
        traceback.print_exc()
    finally:
        try:
            # Let bittensor's logging thread finish.
            time.sleep(LOG_FLUSH_SECONDS)
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(exit_code)
