import unittest
import pandas as pd
from recommender import build_model, recommend


class RecommenderTests(unittest.TestCase):
    def test_build_and_recommend_unique_titles(self):
        df = pd.DataFrame({
            "title": ["Alpha", "ALPHA", "Beta", "Gamma"],
            "genre": ["Action", "Action", "Action", "Romance"],
            "summary": ["space adventure", "space adventure", "space journey", "wedding"],
        })
        matrix = build_model(tuple(df["genre"]), tuple(df["summary"]))
        results = recommend("Alpha", df, matrix)
        self.assertEqual([name for name, _ in results], ["Beta"])
        self.assertTrue(0 < results[0][1] <= 1)

    def test_missing_text(self):
        self.assertIsNone(build_model(("", None), (None, "")))

    def test_only_stop_words(self):
        self.assertIsNone(build_model(("",), ("the and or",)))

    def test_missing_title(self):
        df = pd.DataFrame({"title": ["A", "B"], "genre": ["space", "space"], "summary": ["ship", "ship"]})
        matrix = build_model(tuple(df["genre"]), tuple(df["summary"]))
        self.assertEqual(recommend("Not here", df, matrix), [])
        self.assertEqual(recommend("A", df, matrix, top_n=0), [])

    def test_no_positive_similarity(self):
        df = pd.DataFrame({"title": ["A", "B"], "genre": ["space", "romance"], "summary": ["rocket", "wedding"]})
        matrix = build_model(tuple(df["genre"]), tuple(df["summary"]))
        self.assertEqual(recommend("A", df, matrix), [])


if __name__ == "__main__":
    unittest.main()
