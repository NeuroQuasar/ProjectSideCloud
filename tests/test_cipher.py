from cipher import Caesar
import pytest


def test_encrypts_and_decrypts_mixed_case():
    cipher = Caesar(13)

    assert cipher.encrypt("Secret message.") == "Frperg zrffntr."
    assert cipher.decrypt("Frperg zrffntr.") == "Secret message."


def test_preserves_numbers_punctuation_and_spaces():
    cipher = Caesar(5)

    assert cipher.encrypt("Hello 123!") == "Mjqqt 123!"


def test_rejects_non_integer_keys():
    with pytest.raises(TypeError):
        Caesar("five")

    cipher = Caesar()
    with pytest.raises(TypeError):
        cipher.encrypt("Hello", 2.5)
