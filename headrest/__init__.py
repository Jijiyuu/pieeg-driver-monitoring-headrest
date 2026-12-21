"""PiEEG Headrest: EEG driver-state monitoring from dry electrodes in a car headrest.

Everything runs locally. No module in this package opens a network connection
other than to 127.0.0.1 (the local dashboard) and BLE (the headrest boards).

Not a medical device. Not a certified safety system. See docs/RESULTS.md for
what has been validated, on what data (simulated / public / bench), and what
is still open.
"""

__version__ = "0.2.0"
FS = 250.0  # board sample rate (Hz), Octopus 16 and IronBCI-16
