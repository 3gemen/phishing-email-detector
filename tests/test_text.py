from phishing_detector.text import clean_text, words_and_pairs


def test_makes_text_lowercase_and_removes_extra_spaces():
    assert clean_text("  Hello\n\n  WORLD ") == "hello world"


def test_replaces_links_addresses_and_numbers():
    text = "Visit http://bad.example/login?id=7 or mail help@bad.example, ref 48,213.50"
    assert clean_text(text) == "visit urltoken or mail emailtoken , ref numtoken"


def test_replaces_www_links():
    assert clean_text("go to www.bad.example now") == "go to urltoken now"


def test_removes_html_but_keeps_the_words():
    html = "<style>p{color:red}</style><p>Dear&nbsp;user,</p><b>act now</b>"
    assert clean_text(html) == "dear user, act now"


def test_keeps_a_link_written_in_angle_brackets():
    assert clean_text("click <http://bad.example>") == "click < urltoken >"


def test_empty_text_stays_empty():
    assert clean_text("") == ""


def test_words_and_pairs():
    assert words_and_pairs("click here, now!") == ["click", "here", "now", "click here", "here now"]


def test_only_the_first_1000_words_count():
    assert len(words_and_pairs("word " * 5000)) == 1000 + 999
