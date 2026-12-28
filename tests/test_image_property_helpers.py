import numpy as np
import pandas as pd
import pytest
from PIL import Image
from pytest import approx

import cleanvision
from cleanvision.issue_managers import IssueType
from cleanvision.issue_managers.image_property import (
    BrightnessProperty,
    SizeProperty,
    calc_aspect_ratio,
    calc_blurriness,
    calc_entropy,
    calc_image_area_sqrt,
    calculate_brightness,
    get_image_mode,
)
from cleanvision.utils.utils import get_is_issue_colname, get_score_colname


@pytest.mark.parametrize(
    "rgb,expected_brightness",
    [
        [(0, 0, 0), 0],
        [(255, 255, 255), 1],
        [(255, 0, 0), 0.49092],
        [(0, 255, 0), 0.83126],
        [(0, 0, 255), 0.26077],
    ],
    ids=["min", "max", "red", "green", "blue"],
)
def test_calculate_brightness(rgb, expected_brightness):
    brightness = calculate_brightness(*rgb)
    assert brightness == pytest.approx(expected=expected_brightness, abs=1e-5)


def test_calc_aspect_ratio():
    img = Image.new("RGB", (200, 200), (255, 0, 0))
    size_score = calc_aspect_ratio(img)  # min(width/height,height/width)
    assert size_score == 1


def test_calc_entropy():
    img = Image.new("RGB", (200, 200), (255, 0, 0))
    entropy_score = calc_entropy(img)  # min(width/height,height/width)
    assert entropy_score == img.entropy()


def test_calc_bluriness():
    gray_img = Image.new("RGB", (200, 200), (0, 0, 0)).convert("L")
    blurriness = calc_blurriness(gray_img)
    assert blurriness == 0


def test_calc_area():
    img = Image.new("RGB", (200, 200), (255, 0, 0))
    area = calc_image_area_sqrt(img)
    assert area == approx(200)


@pytest.mark.parametrize(
    "image,expected_mode",
    [
        [Image.new("RGB", (164, 164), (255, 255, 255)), "RGB"],
        [Image.new("RGB", (164, 164)), "RGB"],
        [Image.new("L", (164, 164)), "L"],
        [Image.new("RGB", (164, 164), (255, 160, 255)), "RGB"],
    ],
    ids=["white", "black", "grayscale", "rgb"],
)
def test_get_image_mode(image, expected_mode):
    mode = get_image_mode(image)
    assert mode == expected_mode


class TestBrightnessHelper:
    @pytest.fixture
    def image_property(self):
        return BrightnessProperty(IssueType.LIGHT.value)

    def test_init(self, image_property):
        assert isinstance(image_property, BrightnessProperty)
        assert hasattr(image_property, "issue_type")

    def test_calculate(self, image_property, monkeypatch):
        image = Image.new("RGB", (2, 3))

        def mock_perc_brightness(image, percentiles):
            return np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7])

        def mock_avg_brightness(image):
            return 0.1

        monkeypatch.setattr(
            cleanvision.issue_managers.image_property,
            "calc_percentile_brightness",
            mock_perc_brightness,
        )
        monkeypatch.setattr(
            cleanvision.issue_managers.image_property,
            "calc_avg_brightness",
            mock_avg_brightness,
        )

        raw_values = image_property.calculate(image)
        assert raw_values["brightness_perc_15"] == 0.4
        assert raw_values["brightness"] == 0.1

    @pytest.mark.parametrize(
        "issue_type, expected_output",
        [("light", [0.5, 0.7, 0.1, 0.9, 0.8]), ("dark", [0.5, 0.3, 0.9, 0.1, 0.2])],
    )
    def test_get_scores(self, image_property, issue_type, expected_output):
        raw_values = [0.5, 0.3, 0.9, 0.1, 0.2]
        raw_scores = pd.DataFrame(
            {"brightness_perc_5": raw_values, "brightness_perc_99": raw_values}
        )
        expected_scores = pd.DataFrame({get_score_colname(issue_type): expected_output})

        scores = image_property.get_scores(raw_scores, issue_type)
        pd.testing.assert_frame_equal(scores, expected_scores)

    @pytest.mark.parametrize(
        "scores,threshold,expected_mark",
        [
            [
                pd.DataFrame(
                    data={get_score_colname("fake_issue"): [0.1, 0.2, 0.3, 0.4]}
                ),
                0.3,
                pd.DataFrame(
                    data={
                        get_is_issue_colname("fake_issue"): [True, True, False, False]
                    }
                ),
            ],
        ],
    )
    def test_mark_issue(self, image_property, scores, threshold, expected_mark):
        mark = image_property.mark_issue(scores, "fake_issue", threshold)
        assert all(mark == expected_mark)


class TestSizeProperty:
    @pytest.mark.parametrize("counts", [(140, 30, 30), (100, 60, 40)])
    def test_mixed_resolutions(self, counts):
        prop = SizeProperty()
        rows = []
        for shape, count in zip([(384, 512), (512, 512), (512, 288)], counts):
            rows.extend([prop.calculate(Image.new("RGB", shape))] * count)
        scores = prop.get_scores(pd.DataFrame(rows), "odd_size")
        assert prop.threshold == 0.5
        assert scores["odd_size_score"].between(0.5, 1.0).all()
        assert not prop.mark_issue(scores, "odd_size")["is_odd_size_issue"].any()

    @pytest.mark.parametrize(
        "sizes", [[256], [224, 256], [224, 256, 288], [256] * 100, [0] * 10]
    )
    def test_small_and_uniform_datasets(self, sizes):
        prop = SizeProperty()
        scores = prop.get_scores(pd.DataFrame({"size": sizes}), "odd_size")
        assert scores["odd_size_score"].between(0.5, 1.0).all()
        if len(set(sizes)) == 1:
            assert (scores["odd_size_score"] == 1.0).all()
        assert not prop.mark_issue(scores, "odd_size")["is_odd_size_issue"].any()

    @pytest.mark.parametrize("outlier", [16, 2048])
    def test_single_outlier(self, outlier):
        prop = SizeProperty()
        raw = pd.DataFrame({"size": [256] * 99 + [outlier]}, index=range(100, 200))
        scores = prop.get_scores(raw, "odd_size")
        assert scores.index.equals(raw.index)
        np.testing.assert_array_equal(scores["odd_size_score"], [1.0] * 99 + [0.0])
        issues = prop.mark_issue(scores, "odd_size")
        assert issues["is_odd_size_issue"].tolist() == [False] * 99 + [True]

    def test_zero_center(self):
        prop = SizeProperty()
        raw = pd.DataFrame({"size": [0] * 9 + [1]})
        scores = prop.get_scores(raw, "odd_size")
        assert scores["odd_size_score"].tolist() == [1.0] * 9 + [0.0]

    @pytest.mark.parametrize("offset, expected", [(96, 0.5), (160, 0.375)])
    def test_spread_beyond_tied_quartiles(self, offset, expected):
        # Repeated variations can widen the tolerance, up to half the center.
        sizes = [256 - offset] * 10 + [256] * 80 + [256 + offset] * 10
        scores = SizeProperty().get_scores(pd.DataFrame({"size": sizes}), "odd_size")
        assert scores["odd_size_score"].iloc[[0, -1]].tolist() == [expected, expected]

    @pytest.mark.parametrize(
        "iqr_factor, expected, count",
        [
            (0.0, [0, 0, 0, 0], 4),
            (1.5, [0.125, 0.5625, 0.125, 0], 3),
            (3.0, [0.5, 0.75, 0.5, 0.375], 1),
            (6.5, [0.75, 0.875, 0.75, 0.6875], 0),
        ],
    )
    def test_zero_iqr_threshold(self, iqr_factor, expected, count):
        prop = SizeProperty()
        # Exact fence values from real square images must not round outside.
        rows = [prop.calculate(Image.new("L", (256, 256)))] * 96
        rows.extend(
            prop.calculate(Image.new("L", (n, n))) for n in [192, 224, 320, 336]
        )
        raw = pd.DataFrame(rows)
        scores = prop.get_scores(raw, "odd_size", iqr_factor=iqr_factor)
        assert prop.threshold == 0.5
        np.testing.assert_allclose(scores["odd_size_score"].tail(4), expected)
        flags = prop.mark_issue(scores, "odd_size")
        assert flags["is_odd_size_issue"].sum() == count
        assert not prop.mark_issue(scores, "odd_size", threshold=0.0).any().any()

    @pytest.mark.parametrize(
        "factor, width", [(1.0, 150 * 3 / 7), (3.0, 150), (6.5, 300)]
    )
    def test_small_positive_iqr(self, factor, width):
        # Q1 = 290 and Q3 = 310. The relative width dominates at every factor.
        raw = pd.DataFrame({"size": [267, 268, 290, 290, 300, 310, 310, 332, 333]})
        scores = SizeProperty().get_scores(raw, "odd_size", iqr_factor=factor)
        np.testing.assert_allclose(
            scores["odd_size_score"], 1 - abs(raw["size"] - 300) / width
        )

    @pytest.mark.parametrize("modal_count", [74, 75, 76])
    def test_one_sided_quartile_transition(self, modal_count):
        # At 75% NumPy interpolates Q3. At 76% Q3 coincides with Q1.
        prop = SizeProperty()
        sizes = [256] * modal_count + [296] * (100 - modal_count)
        scores = prop.get_scores(pd.DataFrame({"size": sizes}), "odd_size")
        assert not prop.mark_issue(scores, "odd_size")["is_odd_size_issue"].any()

    def test_nearly_tied_quartiles(self):
        prop = SizeProperty()
        for eps in [0.0, 1e-9, 1.0]:
            sizes = [256 - eps] * 48 + [256 + eps] * 48 + [16, 224, 288, 2048]
            scores = prop.get_scores(pd.DataFrame({"size": sizes}), "odd_size")
            np.testing.assert_allclose(
                scores["odd_size_score"].tail(4), [0, 0.75, 0.75, 0]
            )

    def test_nonzero_iqr_fences(self):
        prop = SizeProperty()
        raw = pd.DataFrame({"size": [99, 100, 200, 200, 250, 300, 300, 400, 401]})
        scores = prop.get_scores(raw, "odd_size", iqr_factor=1.0)
        # Q1 = 200 and Q3 = 300. Only values strictly outside [100, 400] are issues.
        np.testing.assert_allclose(
            scores["odd_size_score"], 1 - abs(raw["size"] - 250) / 300
        )
        issues = prop.mark_issue(scores, "odd_size")
        assert issues["is_odd_size_issue"].tolist() == [True] + [False] * 7 + [True]

    @pytest.mark.parametrize("sizes", [[256, 256], [100, 200]])
    @pytest.mark.parametrize("factor", [-1.0, -0.1, np.nan, np.inf, -np.inf])
    def test_invalid_iqr_width(self, sizes, factor):
        with pytest.raises(ValueError, match="iqr_factor"):
            SizeProperty().get_scores(
                pd.DataFrame({"size": sizes}), "odd_size", iqr_factor=factor
            )
