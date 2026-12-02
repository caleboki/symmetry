from symworlds.agent.session_log import journal, session_path


def test_torn_tail(tmp_path):
    path = session_path(tmp_path, "mock", "pilot", "world", "baseline", 1)
    with journal(path) as (_, write):
        write("one", {})
    with path.open("ab") as file:
        file.write(b'{"kind"')
    with journal(path) as (events, write):
        assert len(events) == 1
        write("two", {})
    with journal(path) as (events, _):
        assert [e["kind"] for e in events] == ["one", "two"]
