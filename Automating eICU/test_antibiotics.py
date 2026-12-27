import os
import tempfile
import unittest

import pandas as pd

from antibiotics import tsuspicion


class SuspicionWindowTest(unittest.TestCase):
    def get_suspicion(self, orders, cultures, treatments=()):
        medication = pd.DataFrame(orders, columns=['patientunitstayid', 'drugorderoffset'])
        medication['drugname'] = 'ampicillin'
        for field in ['drugstartoffset', 'dosage', 'routeadmin', 'drugstopoffset']:
            medication[field] = None
        treatment = pd.DataFrame(treatments, columns=['patientunitstayid', 'treatmentoffset'])
        treatment['treatmentstring'] = 'cardiovascular'
        microlab = pd.DataFrame(cultures, columns=['patientunitstayid', 'culturetakenoffset'])

        # The extractor writes and reads intermediate CSVs in the working directory.
        with tempfile.TemporaryDirectory() as directory:
            previous = os.getcwd()
            try:
                os.chdir(directory)
                result = tsuspicion().get_antibiotics(medication, treatment, microlab)
            finally:
                os.chdir(previous)
        return result['max'].to_dict()

    def test_minute_boundaries_in_both_orders(self):
        orders = [(1, -10), (2, -10), (3, 4320), (4, 4321), (5, 20)]
        cultures = [(1, 1430), (2, 1431), (3, 0), (4, 0), (5, 20)]
        self.assertEqual(self.get_suspicion(orders, cultures), {1: -10, 3: 0})

    def test_treatment_offsets_are_also_in_minutes(self):
        orders = [(1, 0), (2, 0)]
        treatments = [(1, 1440), (2, 1441)]
        self.assertEqual(self.get_suspicion(orders, [], treatments), {1: 0})

    def test_no_pairs_inside_the_window(self):
        self.assertEqual(self.get_suspicion([(1, 0)], [(1, 1441)]), {})


if __name__ == '__main__':
    unittest.main()
