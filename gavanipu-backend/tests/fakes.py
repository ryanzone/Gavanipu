class FakeClient:
    """Stands in for LLMClient: returns queued replies and records calls."""

    def __init__(self, replies: list):
        self.replies = list(replies)
        self.calls = []

    def structured(self, model, system, user, schema):
        self.calls.append({"model": model, "system": system, "user": user, "schema": schema})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, dict):
            return schema.model_validate(reply)
        return reply
