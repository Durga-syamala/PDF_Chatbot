import pytest

from pdfi.services import DocumentService, user_settings
from tests.fakes import FakeEmbedder, ScriptedLLM


def test_user_dirs_are_separate(settings):
    a, b = user_settings("user-a", settings), user_settings("user-b", settings)
    assert a.documents_dir != b.documents_dir
    assert a.data_dir == settings.data_dir / "users" / "user-a"


@pytest.mark.parametrize("bad", ["", "..", "../x", "a/b", "a\\b"])
def test_path_like_user_ids_rejected(settings, bad):
    with pytest.raises(ValueError):
        user_settings(bad, settings)


def test_user_cannot_see_another_users_documents(settings, sample_pdf):
    sa = DocumentService(user_settings("user-a", settings), embedder=FakeEmbedder(), llm=ScriptedLLM(""))
    sb = DocumentService(user_settings("user-b", settings), embedder=FakeEmbedder(), llm=ScriptedLLM(""))
    sha = sa.ingest("t.pdf", sample_pdf.read_bytes()).info.sha256
    assert [d.sha256 for d in sa.list_documents()] == [sha]
    assert sb.list_documents() == []


def test_delete_user_data_removes_only_that_user(settings, monkeypatch):
    import pdfi.services.user_scope as us
    monkeypatch.setattr(us, "get_settings", lambda: settings)
    for u in ("user-a", "user-b"):
        (us.user_settings(u).data_dir / "documents").mkdir(parents=True)
    us.delete_user_data("user-a")
    assert not us.user_settings("user-a").data_dir.exists()
    assert us.user_settings("user-b").data_dir.exists()
