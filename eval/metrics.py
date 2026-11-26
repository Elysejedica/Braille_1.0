def levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def cer(ref, hyp):
    """Character Error Rate = distance d'édition / longueur de la référence."""
    ref, hyp = ref.replace("\n", " "), hyp.replace("\n", " ")
    return levenshtein(ref, hyp) / max(1, len(ref))


def word_accuracy(ref, hyp):
    r, h = ref.split(), hyp.split()
    return sum(a == b for a, b in zip(r, h)) / max(1, len(r))
