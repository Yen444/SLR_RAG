"""Notebook of thoughts (data/notes.json)."""

from slr_rag import notes


def test_add_edit_delete(settings):
    assert notes.load_notes(settings) == []
    assert notes.add_note(settings, "   ") is None
    a = notes.add_note(settings, "  merge tags A and B? ", paper_id="abc")
    b = notes.add_note(settings, "general thought")
    saved = notes.load_notes(settings)
    assert [(n["id"], n["text"], n["paper_id"]) for n in saved] == [(a, "merge tags A and B?", "abc"),
                                                                     (b, "general thought", None)]
    assert saved[0]["created"]

    notes.update_note(settings, a, "merged")
    assert notes.load_notes(settings)[0]["text"] == "merged"
    notes.update_note(settings, a, "  ")  # blank = delete
    assert [n["id"] for n in notes.load_notes(settings)] == [b]


def test_ids_are_never_reused(settings):
    a = notes.add_note(settings, "one")
    notes.delete_note(settings, a)
    assert notes.add_note(settings, "two") == a + 1
