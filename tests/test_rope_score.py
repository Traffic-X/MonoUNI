import json
import unittest

from lib.eval_tools.rope_score import summarize_class


class RopeScoreTest(unittest.TestCase):
    def test_similarity_weight_and_difficulty_order(self):
        # ACS = 1, AOS = 0.5, AAS = 0.75, AGS = 0.25, mean = 0.625.
        match = dict(relative_groundcenter=0, cos_orientation=0, relative_LW=0.25,
                     delta_bottom4=3, relative_bottom4=0.75)
        result = summarize_class([90, 80, 70], [match])
        self.assertEqual(result['matches'], 1)
        self.assertEqual(result['RopeScore'], [84.5, 76.5, 68.5])

    def test_no_matches(self):
        result = summarize_class([0, 0, 0], [])
        self.assertEqual(result['RopeScore'], [None, None, None])
        self.assertEqual(result['matches'], 0)
        json.dumps(result, allow_nan=False)
