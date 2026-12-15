import pytest

from calcsuite.cipher import Caesar, Vigenere, brute_force, crack, rot13, run_command


def test_encrypts_and_decrypts_mixed_case():
    cipher = Caesar(13)

    assert cipher.encrypt("Secret message.") == "Frperg zrffntr."
    assert cipher.decrypt("Frperg zrffntr.") == "Secret message."


def test_preserves_numbers_punctuation_and_spaces():
    assert Caesar(5).encrypt("Hello 123!") == "Mjqqt 123!"


def test_non_ascii_letters_are_left_alone():
    assert Caesar(1).encrypt("café") == "dbgé"


def test_wraps_around_and_accepts_large_or_negative_keys():
    assert Caesar(3).encrypt("xyz XYZ") == "abc ABC"
    assert Caesar(29).encrypt("abc") == Caesar(3).encrypt("abc")
    assert Caesar(-1).encrypt("abc") == "zab"


def test_per_call_key_does_not_change_the_stored_key():
    # Regression test: a key passed to encrypt() used to overwrite self.key.
    cipher = Caesar(3)
    assert cipher.encrypt("abc", 1) == "bcd"
    assert cipher.key == 3
    assert cipher.encrypt("abc") == "def"


def test_rejects_non_integer_keys():
    with pytest.raises(TypeError):
        Caesar("five")
    with pytest.raises(TypeError):
        Caesar(True)
    with pytest.raises(TypeError):
        Caesar().encrypt("Hello", 2.5)


def test_rot13_is_its_own_inverse():
    assert rot13(rot13("Hello, World")) == "Hello, World"


def test_crack_finds_the_key():
    secret = Caesar(7).encrypt("The quick brown fox jumps over the lazy dog")
    key, plain = crack(secret)
    assert key == 7
    assert plain == "The quick brown fox jumps over the lazy dog"


def test_brute_force_lists_every_key():
    results = brute_force("abc")
    assert len(results) == 26
    assert results[1] == (1, "zab")


def test_vigenere_round_trip():
    v = Vigenere("LEMON")
    assert v.encrypt("ATTACK AT DAWN") == "LXFOPV EF RNHR"
    assert v.decrypt("LXFOPV EF RNHR") == "ATTACK AT DAWN"
    with pytest.raises(ValueError):
        Vigenere("abc1")


def test_command_line():
    assert run_command(["encrypt", "3", "Attack", "at", "dawn"]) == "Dwwdfn dw gdzq"
    assert run_command(["decrypt", "3", "Dwwdfn dw gdzq"]) == "Attack at dawn"
