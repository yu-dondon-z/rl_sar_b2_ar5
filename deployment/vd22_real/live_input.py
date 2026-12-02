"""Foreground terminal events. No shell execution or motor access."""
import os
import select
import sys
import termios
import tty


class Keys:
    def __init__(self):
        self.fd = sys.stdin.fileno()
        if not os.isatty(self.fd) or os.tcgetpgrp(self.fd) != os.getpgrp():
            raise RuntimeError('run needs a foreground terminal; use ssh -t for remote input')
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)

    def poll(self):
        if not select.select([self.fd], [], [], 0)[0]:
            return None
        value = os.read(self.fd, 1024)
        if not value:
            raise EOFError('operator terminal disconnected')
        # Stop wins over every other key from the same terminal read.
        if b'9' in value or b'\x1b' in value:
            return '9'
        found = [chr(c) for c in value if chr(c) in '012P']
        return found[-1] if found else None

    def close(self):
        termios.tcsetattr(self.fd, termios.TCSAFLUSH, self.saved)
