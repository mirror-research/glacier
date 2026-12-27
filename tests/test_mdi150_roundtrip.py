import json, tempfile, unittest
from pathlib import Path
from glacier.eval import mdi150
from glacier.eval.predict_mdi150 import write_predictions


def manifest_rows():
    rows = []
    for i in range(150):
        op = "CLICK" if i < 70 else ("TYPE" if i < 110 else "OPEN_APP")
        row = {"id": f"MDI150-{i + 1:03}", "goal": "g", "history": [], "image": "x.png", "operation": op}
        if op == "CLICK":
            row.update(gold="CLICK <point>[[500,500]]</point>", coordinate=[500, 500])
        elif op == "TYPE":
            row.update(gold="TYPE [hello]")
        else:
            row.update(gold="OPEN_APP [Settings]")
        rows.append(row)
    return rows


ANSWERS = {"CLICK": "actions: CLICK [[500, 500]]", "TYPE": "actions: TYPE [hello]", "OPEN_APP": "actions: OPEN_APP [Settings]"}


class TestRoundTrip(unittest.TestCase):
    def test_predictions_are_scorable(self):
        rows = manifest_rows()
        by_goal_index = iter(rows)
        with tempfile.TemporaryDirectory() as d:
            manifest = Path(d) / "manifest.json"
            manifest.write_text(json.dumps(rows))
            n = write_predictions(manifest, Path(d) / "pred", lambda goal, image, history: ANSWERS[next(by_goal_index)["operation"]])
            self.assertEqual(n, 150)
            result = mdi150.score_saved(manifest, Path(d) / "pred")
        self.assertEqual(result["n"], 150)
        self.assertEqual(result["operation_correct"], 150)
        self.assertEqual(result["ground_n"], 70)


if __name__ == "__main__":
    unittest.main()
