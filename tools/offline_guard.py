"""Install before importing code under autonomous verification."""
import os
import sys


def assert_offline():
    denied = {'socket.connect', 'socket.bind', 'socket.getaddrinfo', 'socket.sendto',
              'socket.gethostbyname', 'socket.gethostbyaddr'}

    def audit(event, args):
        if event in denied:
            raise PermissionError(f'offline run prohibits {event}')
        if event == 'subprocess.Popen' and not os.path.samefile(args[0], sys.executable):
            raise PermissionError('offline tests permit only Python children')

    sys.addaudithook(audit)
