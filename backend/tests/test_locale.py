import re

from flask import Flask

from app.utils.locale import _translations, get_language_instruction, get_locale, t


def test_spanish_catalog_covers_english_keys_and_placeholders():
    def compare(english, spanish):
        assert english.keys() == spanish.keys()
        for key, value in english.items():
            translation = spanish[key]
            if isinstance(value, dict):
                compare(value, translation)
            elif isinstance(value, list):
                assert len(value) == len(translation)
                assert all(isinstance(item, str) for item in translation)
            else:
                placeholders = r"\{[\w-]+\}"
                assert sorted(re.findall(placeholders, value)) == sorted(re.findall(placeholders, translation))

    compare(_translations["en"], _translations["es"])


def test_castilian_spanish_and_english_fallback():
    app = Flask(__name__)
    with app.test_request_context(headers={"Accept-Language": "es-ES, en;q=0.8"}):
        assert get_locale() == "es"
        assert "castellano" in get_language_instruction()
        assert t("home.pasteRealitySeed") != _translations["en"]["home"]["pasteRealitySeed"]
    for locale in ("zh-CN", "*", ""):
        with app.test_request_context(headers={"Accept-Language": locale}):
            assert get_locale() == "en"
