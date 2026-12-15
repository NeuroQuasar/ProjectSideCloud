class Caesar:
    """Encrypt and decrypt text with a Caesar shift."""

    LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

    def __init__(self, key=0):
        if not isinstance(key, int):
            raise TypeError("Caesar key must be an integer")
        self.key = key

    def _crypt(self, message, direction):
        translated = []
        key = self.key * direction

        for symbol in message:
            if symbol.isalpha() and symbol.isascii():
                alphabet = self.LETTERS if symbol.isupper() else self.LETTERS.lower()
                index = alphabet.index(symbol)
                translated.append(alphabet[(index + key) % len(alphabet)])
            else:
                translated.append(symbol)

        return "".join(translated)

    def encrypt(self, message, key=None):
        if key is not None:
            if not isinstance(key, int):
                raise TypeError("Caesar key must be an integer")
            self.key = key
        return self._crypt(message, 1)

    def decrypt(self, message, key=None):
        if key is not None:
            if not isinstance(key, int):
                raise TypeError("Caesar key must be an integer")
            self.key = key
        return self._crypt(message, -1)


if __name__ == "__main__":
    cipher = Caesar()
    print(cipher.encrypt("Secret message.", 13))
    print(cipher.decrypt("FRPERG ZRFFNTR.", 13))
