"""내용과 상관없는 말투를 정리하는 규칙 세 가지."""

import re

SUBJECTS = (
    "제안사", "계약상대자", "사업수행사", "사업자", "수급인", "용역업체", "수행사",
    "발주기관", "발주처", "발주자", "수요기관", "주관기관", "위원회", "공사", "공단",
)
ENDINGS = ("하여야 한다", "해야 한다", "하여야", "하여", "하고", "하는", "한다", "해야", "합니다", "하며", "하도록")
JOSA = (
    "에서의", "으로써", "으로서", "에게서", "이라도", "으로", "에서", "에게",
    "까지", "부터", "보다", "라도", "이나", "와의", "과의", "은", "는", "이",
    "가", "을", "를", "의", "에", "도", "만", "나", "와", "과", "로",
)

LETTER = "0-9A-Za-z가-힣"
# '건설공사'의 '공사'처럼 다른 단어에 붙은 것은 바꾸지 않는다.
SUBJECT = re.compile(
    rf"(?<![{LETTER}])(?:{'|'.join(sorted(SUBJECTS, key=len, reverse=True))})"
    rf"(?:{'|'.join(JOSA)})?(?:는|은)?(?![{LETTER}])"
)
WORD = re.compile(rf"^([^{LETTER}]*)(.*?)([^{LETTER}]*)$")


def unify_subject(text):
    """'제안사는', '사업자가'처럼 누가 하는지를 가리키는 말을 하나로 바꾼다."""
    return SUBJECT.sub("<주체>", text)


def cut_suffix(text, suffixes):
    """단어 끝을 떼어낸다. 남는 글자가 두 글자보다 짧으면 그대로 둔다."""
    pattern = re.compile(rf"(?:{'|'.join(suffixes)})$")

    def cut(match):
        head, word, tail = WORD.match(match.group()).groups()
        found = pattern.search(word)
        if found and found.start() >= 2:
            word = word[: found.start()]
        return head + word + tail

    return re.sub(r"\S+", cut, text)


def remove_endings(text):
    return cut_suffix(text, ENDINGS)


def remove_josa(text):
    return cut_suffix(text, JOSA)


def apply_all(text):
    return remove_josa(remove_endings(unify_subject(text)))
