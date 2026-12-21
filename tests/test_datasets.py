# Copyright © 2021 United States Government as represented by the Administrator of the National Aeronautics and Space Administration.  All Rights Reserved.

from io import BytesIO, StringIO
import sys
import unittest
from unittest.mock import patch
from zipfile import ZipFile


class TestDatasets(unittest.TestCase):
    def setUp(self):
        # set stdout (so it won't print)
        sys.stdout = StringIO()

    def tearDown(self):
        sys.stdout = sys.__stdout__

    # Bad URL tests
    def test_nasa_battery_bad_url_download(self):
        from progpy.datasets import nasa_battery

        nasa_battery.urls = {"RW1": "https://BADURLTEST"}
        with self.assertRaises(ConnectionError):
            (desc, data) = nasa_battery.load_data(1)
        # Legit website, but it's not the repos
        nasa_battery.urls = {"RW1": "https://github.com/nasa/progpy"}
        with self.assertRaises(ConnectionError):
            (desc, data) = nasa_battery.load_data(1)

    def test_nasa_cmapss_bad_url_download(self):
        from progpy.datasets import nasa_cmapss

        for url in ("https://BADURLTEST", "https://github.com/nasa/progpy"):
            with patch.multiple(nasa_cmapss, URL=url, cache=None):
                with self.assertRaises(ConnectionError, msg=url):
                    nasa_cmapss.load_data(1)

    def test_nasa_cmapss_return_order(self):
        from progpy.datasets import nasa_cmapss

        def trajectory(unit, length):
            return "".join(
                f"{unit} {cycle}" + " 0" * 24 + "\n" for cycle in range(1, length + 1)
            )

        data = BytesIO()
        with ZipFile(data, "w") as archive:
            archive.writestr("test_FD004.txt", trajectory(1, 2) + trajectory(2, 1))
            archive.writestr("train_FD004.txt", trajectory(1, 4))
            archive.writestr("RUL_FD004.txt", "12\n7\n")

        with ZipFile(data) as archive, patch.object(nasa_cmapss, "cache", archive):
            test, train, rul = nasa_cmapss.load_data(4)
        self.assertEqual(test.groupby("unit")["cycle"].max().tolist(), [2, 1])
        self.assertEqual(train["cycle"].tolist(), [1, 2, 3, 4])
        self.assertEqual(rul.tolist(), [12, 7])

    # Testing for successful download located in manual testing files; test_manual.py


# This allows the module to be executed directly
def main():
    load_test = unittest.TestLoader()
    runner = unittest.TextTestRunner()
    print("\n\nTesting Datasets")
    result = runner.run(load_test.loadTestsFromTestCase(TestDatasets)).wasSuccessful()

    if not result:
        raise Exception("Failed test")


if __name__ == "__main__":
    main()
