import unittest
from retrieval import drive_link, rank


class SearchTests(unittest.TestCase):
    def test_exact_outside_candidates(self):
        chunks = [{"text": "noise"}]*20 + [{"text": "ESP32 sensor"}]
        self.assertEqual(rank("esp32", chunks, {0: .1}, 1)[0]["chunk"], chunks[-1])

    def test_local(self):
        self.assertFalse(rank("absent", [{"text": "test"}], {}, 5))
        self.assertTrue(rank("egyetem", [{"text": "Egyetem"}], {}, 5))

    def test_links(self):
        self.assertTrue(drive_link("https://drive.google.com/file/d/example/view"))
        self.assertFalse(drive_link("https://drive.google.com.example.org/file/d/test"))
