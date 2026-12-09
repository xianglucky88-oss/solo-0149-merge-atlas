"""Fragment-preference model alias module."""

from .annotation import Calibration, PreferenceModel, calibrate

Preference = Calibration
PreferenceTable = Calibration

__all__ = ['Calibration', 'PreferenceModel', 'Preference', 'PreferenceTable',
           'calibrate']
