"""Model client: which failures are the model's (scored) and which are the provider's (unscored)."""
import types

import httpx
import openai
import pytest

from rlab.models import ContextLimit, OpenAIChat, ProviderError


def client_returning(result):
    model = OpenAIChat("m", "http://127.0.0.1:9/v1", max_retries=0)

    def create(**kwargs):
        if isinstance(result, Exception):
            raise result
        return result
    model._client = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=create)))
    return model


def bad_request(text):
    req = httpx.Request("POST", "http://127.0.0.1:9/v1/chat/completions")
    return openai.BadRequestError(text, response=httpx.Response(400, request=req), body=None)


def response(finish, content="hi", calls=()):
    msg = types.SimpleNamespace(content=content, tool_calls=[types.SimpleNamespace(
        id="c1", function=types.SimpleNamespace(name=n, arguments=a)) for n, a in calls])
    return types.SimpleNamespace(choices=[types.SimpleNamespace(finish_reason=finish, message=msg)], model="m",
                                 usage=None)


def test_context_overflow_is_the_models_not_the_providers():
    err = bad_request("This model's maximum context length is 65536 tokens. However, you requested 70000 tokens.")
    with pytest.raises(ContextLimit):
        client_returning(err).complete([], [])
    with pytest.raises(ProviderError):
        client_returning(bad_request("Invalid 'messages[3].role'")).complete([], [])


def test_truncated_reply_is_returned_without_its_partial_tool_calls():
    reply = client_returning(response("length", "partial", [("write_file", '{"content": "x')])).complete([], [])
    assert reply.finish_reason == "length" and reply.tool_calls == [] and reply.content == "partial"


def test_a_filtered_reply_is_the_models_outcome_and_unknown_endings_are_the_providers():
    """The model's own output trips a content filter, so the reply is scored like a truncated one; leaving it
    unscored would give the model a way to abstain from a bad episode (review 2, minor findings)."""
    reply = client_returning(response("content_filter", "", [("submit", "{}")])).complete([], [])
    assert reply.finish_reason == "content_filter" and reply.tool_calls == []
    with pytest.raises(ProviderError):
        client_returning(response("something_else")).complete([], [])


def test_unencodable_text_from_the_model_is_cleaned():
    reply = client_returning(response("stop", "bad \ud800 text")).complete([], [])
    reply.content.encode("utf-8")
