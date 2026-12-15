import random
import string

LOWER = string.ascii_lowercase
UPPER = string.ascii_uppercase
MAX_LEN = 24
DOMAINS = ["gmail.com", "mail.com", "uni.edu", "work.org", "inbox.net"]
SEPARATORS = [", ", " & ", "/", " - ", ": ", ". "]


def word(lo=2, hi=7):
    return "".join(random.choice(LOWER) for _ in range(random.randint(lo, hi)))


def capitalized(lo=2, hi=7):
    w = word(lo, hi)
    return w[0].upper() + w[1:]


def digits(n):
    return "".join(random.choice(string.digits) for _ in range(n))


def plain():
    return " ".join(word() for _ in range(random.randint(1, 3)))


def title_case():
    return " ".join(capitalized() for _ in range(random.randint(1, 3)))


def mixed_case():
    return "".join(random.choice(LOWER + UPPER) for _ in range(random.randint(3, 12)))


def number_like():
    kind = random.randint(0, 5)
    if kind == 0:
        return f"{digits(5)} {digits(5)}"
    if kind == 1:
        return f"+91 {digits(5)} {digits(5)}"
    if kind == 2:
        return f"{random.randint(2015, 2027)}-{random.randint(2015, 2027)}"
    if kind == 3:
        return f"{digits(2)}/{digits(2)}/{random.randint(2020, 2027)}"
    if kind == 4:
        return f"{random.randint(5, 9)}.{digits(2)}/10"
    return f"{random.randint(1, 28)} {capitalized(3, 8)} {random.randint(2020, 2027)}"


def email():
    user = word(3, 8)
    if random.random() < 0.5:
        user += random.choice([".", "-", ""]) + word(2, 5)
    user += digits(random.randint(0, 2))
    return user + "@" + random.choice(DOMAINS)


def bullet():
    return "- " + plain()


def label():
    return title_case() + random.choice([":", ":", ",", "."])


def skills():
    parts = [random.choice([capitalized(), word(), "C++"]) for _ in range(random.randint(2, 3))]
    text = parts[0]
    for part in parts[1:]:
        text += random.choice(SEPARATORS) + part
    return text


def paren():
    inner = random.choice([word(), capitalized(), str(random.randint(2015, 2027))])
    return random.choice([capitalized() + " ", ""]) + "(" + inner + ")"


def apostrophe():
    return word(2, 5) + "'" + random.choice(["s", "t", "re"])


def paren_mid():
    left = random.choice([word(2, 6), capitalized(2, 6)])
    inner = random.choice([word(), capitalized(), digits(random.randint(1, 4)),
                           str(random.randint(2015, 2027))])
    right = random.choice(["", " " + word(), " " + capitalized()])
    return left + " (" + inner + ")" + right


def paren_list():
    items = [random.choice([word(2, 5), capitalized(2, 5)]) for _ in range(random.randint(2, 3))]
    return random.choice([capitalized() + " ", ""]) + "(" + ", ".join(items) + ")"

def caps_words():
    return " ".join(word(3, 9).upper() for _ in range(random.randint(1, 2)))


def number_commas():
    return random.choice(["", word(3, 6) + " "]) + f"{random.randint(1, 99)},{digits(3)}"


def long_line():
    words = [random.choice([word(2, 8), capitalized(2, 8)]) for _ in range(random.randint(4, 8))]
    return random.choice(["", "- "]) + " ".join(words)

PAREN_FUNCS = {paren, paren_mid, paren_list}
BOOST = 1  # make_lines_v2 can raise this to produce more parenthesis lines

GENERATORS = [(plain, 3), (title_case, 3), (mixed_case, 2), (number_like, 3), (email, 1),
              (bullet, 2), (label, 2), (skills, 1), (paren, 1), (apostrophe, 1),
              (paren_mid, 1), (paren_list, 1),
              (caps_words, 2), (number_commas, 1), (long_line, 5)]


def realistic_text(max_len=MAX_LEN):
    funcs = [f for f, _ in GENERATORS]
    weights = [w * (BOOST if f in PAREN_FUNCS else 1) for f, w in GENERATORS]
    while True:
        text = random.choices(funcs, weights)[0]()
        if 1 <= len(text) <= max_len:
            return text