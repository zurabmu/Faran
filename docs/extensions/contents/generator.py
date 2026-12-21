from collections.abc import Iterator, Sequence

from docs.extensions.contents.reader import ContentsEntry, TocToken


class ContentsGenerator:
    def tokens(
        self, entries: Sequence[ContentsEntry], *, original: Sequence[TocToken]
    ) -> list[TocToken]:
        by_id = {token["id"]: token for token in all_tokens_in(original)}
        return tokens_of(entries, by_id=by_id)


def tokens_of(
    entries: Sequence[ContentsEntry], *, by_id: dict[str, TocToken]
) -> list[TocToken]:
    return [token_of(entry, by_id=by_id) for entry in entries]


def token_of(entry: ContentsEntry, *, by_id: dict[str, TocToken]) -> TocToken:
    token = by_id[entry.id].copy()
    token["children"] = tokens_of(entry.children, by_id=by_id)
    return token


def all_tokens_in(tokens: Sequence[TocToken]) -> Iterator[TocToken]:
    for token in tokens:
        yield token
        yield from all_tokens_in(token["children"])
