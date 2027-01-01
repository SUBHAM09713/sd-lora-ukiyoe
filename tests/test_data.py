from PIL import Image

from sdlora.data import STYLE, center_square, clean_caption, split_of


def test_center_square():
    im = center_square(Image.new("RGB", (900, 600), "red"), 512)
    assert im.size == (512, 512)


def test_split_is_stable_and_mostly_train():
    keys = [f"{i:012x}" for i in range(2000)]
    held = sum(split_of(k) == "heldout" for k in keys)
    assert 150 < held < 330                      # about 12%
    assert split_of("abc") == split_of("abc")


def test_clean_caption_removes_medium_words():
    assert clean_caption("The image shows a woodblock print of a bridge in the rain.") == "a bridge in the rain"
    assert clean_caption("A painting of a woman") == "a painting of a woman"   # only lowercases the first letter
    assert "ukiyo-e" in STYLE
