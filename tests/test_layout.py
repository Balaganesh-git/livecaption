from livecaption.overlay.layout import Run, last_lines, wrap


def measure(text):
    return float(len(text))  # 1 unit per character


def line_text(line):
    return "".join(r.text for r in line)


def test_wraps_at_word_boundaries_without_leading_spaces():
    lines = wrap([Run("the quick brown fox jumps over the lazy dog")], 15, measure)
    assert [line_text(line) for line in lines] == ["the quick brown", "fox jumps over", "the lazy dog"]
    assert all(measure(line_text(line)) <= 15 for line in lines)


def test_keeps_committed_and_tentative_styles_on_shared_line():
    lines = wrap([Run("hello there"), Run(" general kenobi", tentative=True)], 40, measure)
    assert lines == [[Run("hello there"), Run(" general kenobi", tentative=True)]]


def test_last_lines_rolls_up_like_youtube():
    # Full wrap: "one two" / "three four" / "five six" / "seven" / "eight"
    lines = last_lines([Run("one two three four five six seven eight")], 10, measure, max_lines=2)
    assert [line_text(line) for line in lines] == ["seven", "eight"]


def test_hard_breaks_unsegmented_text():
    lines = wrap([Run("今天天气很好我们去海边吧")], 5, measure)
    assert [line_text(line) for line in lines] == ["今天天气很", "好我们去海", "边吧"]
