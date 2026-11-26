"""Character tables shipped with MapReader's MapText runner.

``voc_size`` counts the blank / unknown class, which is not in the table.
"""

import pickle


_VOCAB = {
    96: list(" !\"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\\]^_`abcdefghijklmnopqrstuvwxyz{|}~"),
    37: list("abcdefghijklmnopqrstuvwxyz0123456789"),
}


def _voc148():
    # Keep the exact byte values MapTextRunner uses, including the non-ascii entries.
    chars = list(" !\"#$%&'()+,-./0123456789:;<=>?ABCDEFGHIJKLMNOPQRSTUVWXYZ_`abcdefghijklmnopqrstuvwxyz")
    extra = [
        "\x8d", "\xa0", "¡", "£", "¨", "©", "®", "¯", "°", "¹",
        "Á", "Â", "Ã", "Ä", "Å", "É", "Ê", "Ì", "Í", "Î", "Ó", "ß",
        "à", "á", "â", "ä", "è", "é", "ê", "ë", "í", "ï", "ñ", "ó",
        "ô", "õ", "ö", "ú", "û", "ü", "ÿ", "ā", "ė", "ī", "ő", "Œ",
        "ŵ", "ƙ", "ˆ", "ˈ", "̓", "Ї", "ї", "ḙ", "Ṃ", "ἀ", "‘", "’",
        "“", "”", "‰", "›",
    ]
    return chars + extra


_VOCAB[148] = _voc148()


def character_table(voc_size: int, dictionary_path: str = "") -> list:
    """Return the label list for ``voc_size``, or load a pickled custom table."""
    if voc_size in _VOCAB:
        labels = _VOCAB[voc_size]
    elif dictionary_path:
        with open(dictionary_path, "rb") as handle:
            labels = pickle.load(handle)
    else:
        raise ValueError(
            f"No character table for voc_size={voc_size}. Set MODEL.TRANSFORMER.CUSTOM_DICT."
        )
    if int(voc_size - 1) != len(labels):
        raise ValueError(
            f"voc_size {int(voc_size - 1)} does not match the dictionary length {len(labels)}."
        )
    return labels


def ctc_decode(rec, labels, voc_size: int) -> str:
    """Collapse repeated class ids the way MapTextRunner does."""
    last = "###"
    text = ""
    for class_id in rec:
        class_id = int(class_id)
        if class_id < voc_size - 1:
            if last != class_id:
                if voc_size in (37, 96, 148):
                    text += labels[class_id]
                else:
                    text += str(chr(labels[class_id]))
                last = class_id
        else:
            last = "###"
    if voc_size == 37:
        text = text.upper()
    return text
