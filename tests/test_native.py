import unittest
from types import SimpleNamespace
import numpy as np

try:
    from hrc.preprocess.native import centres, supervision
    from hrc.preprocess.split import validation_people
except ModuleNotFoundError as e:
    if e.name not in {"cv2", "projectaria_tools", "pandas", "scipy"}:
        raise
    raise unittest.SkipTest("Aria requirements needed") from e


class NativeTests(unittest.TestCase):
    def test_commands_use_mic_origin_and_overrides(self):
        row = dict(
            manual_start_s="0",
            manual_second_s="2",
            manual_done_s="",
            auto_done_s="3",
            manual_third_s="5",
            annotation_confidence="certain",
            target_object_id="8",
            receiving_hand="left",
        )
        clock = np.arange(6) * 10**9 + 1000
        y, t, h = supervision(row, 1000, clock)
        self.assertEqual((t, h), (2, 0))
        np.testing.assert_array_equal(y, [0, 0, 1, 1, -1, 2])
        row["annotation_confidence"] = "uncertain"
        self.assertTrue((supervision(row, 1000, clock)[0] == -1).all())
        row["manual_done_s"] = "6"
        with self.assertRaises(ValueError):
            supervision(row, 1000, clock)

    def test_duplicate_markers_are_ambiguous(self):
        quad = np.array([[10, 10], [30, 10], [30, 30], [10, 30]])
        det = SimpleNamespace(detectMarkers=lambda _: ([quad] * 3, np.array([[6], [7], [7]]), []))
        c = centres(det, np.zeros((100, 200, 3), np.uint8))
        np.testing.assert_allclose(c[0], [0.1, 0.2, 1])
        self.assertFalse(c[1:].any())

    def test_split_does_not_consult_test_annotations(self):
        rows = [(str(i), str(i), "train") for i in range(22)]
        labels = {k: dict(receiving_hand="left" if int(k) < 7 else "right") for k, _, _ in rows}
        people = validation_people(rows + [("held", "other", "test")], labels)
        self.assertEqual(people, validation_people(rows[::-1], labels))
        self.assertEqual(len(people), 3)
        self.assertEqual({labels[p]["receiving_hand"] for p in people}, {"left", "right"})
