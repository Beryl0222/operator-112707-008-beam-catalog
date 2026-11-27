"""核对演练输入的交换格式、张量关系和访问方式。"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from inspect_materials import read_materials


class MaterialTests(unittest.TestCase):
    def setUp(self):
        self.data, self.arrays = read_materials()

    def test_arrays_are_read_only_mapped(self):
        self.assertTrue(self.arrays)
        self.assertTrue(all(isinstance(array, np.memmap) and not array.flags.writeable
                            for array in self.arrays.values()))

    def test_related_observations_are_present(self):
        a,b = self.data['candidates'][:2]
        self.assertEqual(a[1],b[1])
        self.assertNotEqual(a[3],b[3])
        self.assertTrue(np.isnan(self.arrays['score'][10]))
        self.assertEqual(self.data['events'][6]['slot'],'t3')
        self.assertGreater(self.arrays['long_score'].nbytes*2,self.data['scale']['budget'])

