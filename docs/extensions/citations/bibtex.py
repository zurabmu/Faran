from collections.abc import Mapping
from typing import Final, NamedTuple, TypedDict

from pybtex.database import Entry, Person
from pybtex.richtext import Text

CSL_TYPES: Final = {
    "article": "article-journal",
    "inproceedings": "paper-conference",
    "incollection": "chapter",
    "book": "book",
    "techreport": "report",
    "phdthesis": "thesis",
    "misc": "article",
}
CSL_VARIABLES: Final = {
    "title": "title",
    "journal": "container-title",
    "booktitle": "container-title",
    "publisher": "publisher",
    "institution": "publisher",
    "address": "publisher-place",
    "volume": "volume",
    "number": "issue",
    "pages": "page",
    "edition": "edition",
    "doi": "DOI",
    "url": "URL",
}


class CslName(TypedDict):
    given: str
    family: str


CslDate = TypedDict("CslDate", {"date-parts": list[list[int]]})

type CslValue = str | list[CslName] | CslDate
type CslItem = Mapping[str, CslValue]


class ReferenceLink(NamedTuple):
    text: str
    href: str


class bibtex:
    @staticmethod
    def csl_item(key: str, entry: Entry) -> CslItem:
        return csl_item_of(key, entry)

    @staticmethod
    def links(entry: Entry) -> tuple[ReferenceLink, ...]:
        return links_of(entry)


def csl_item_of(key: str, entry: Entry) -> CslItem:
    return {
        "id": key,
        "type": CSL_TYPES[type_of(entry)],
        "author": [csl_name(person) for person in persons_of(entry, role="author")],
        "issued": {"date-parts": [[int(field(entry, "year"))]]},
        **csl_variables(entry),
    }


def csl_variables(entry: Entry) -> dict[str, str]:
    variables = {
        name: plain_text(value)
        for bibtex_name, name in CSL_VARIABLES.items()
        if (value := field(entry, bibtex_name))
    }
    if entry.type == "techreport":
        variables["genre"] = "Tech. Rep."
    if is_arxiv(entry):
        variables["number"] = arxiv_id(entry)
        del variables["URL"]
    return variables


def csl_name(person: Person) -> CslName:
    return CslName(
        given=plain_text(" ".join(person.bibtex_first_names)),
        family=plain_text(" ".join(family_names_of(person))),
    )


def plain_text(latex: str) -> str:
    return Text.from_latex(latex).render_as("text")


def is_arxiv(entry: Entry) -> bool:
    return field(entry, "archiveprefix").lower() == "arxiv"


def arxiv_id(entry: Entry) -> str:
    return f"arXiv:{fields_of(entry)['eprint']}"


def links_of(entry: Entry) -> tuple[ReferenceLink, ...]:
    if doi := field(entry, "doi"):
        return (ReferenceLink(text=doi, href=f"https://doi.org/{doi}"),)
    if is_arxiv(entry):
        return (ReferenceLink(text=arxiv_id(entry), href=field(entry, "url")),)
    if url := field(entry, "url"):
        return (ReferenceLink(text=url, href=url),)
    return ()


def field(entry: Entry, name: str) -> str:
    return fields_of(entry).get(name, "").strip()


def type_of(entry: Entry) -> str:
    assert entry.type is not None, (
        f"Expected the BibTeX entry {entry.key} to have a type."
    )
    return entry.type


def fields_of(entry: Entry) -> Mapping[str, str]:
    assert entry.fields is not None, (
        f"Expected the BibTeX entry {entry.key} to have fields."
    )
    return entry.fields


def persons_of(entry: Entry, *, role: str) -> list[Person]:
    assert entry.persons is not None, (
        f"Expected the BibTeX entry {entry.key} to have persons."
    )
    return entry.persons.get(role, [])


def family_names_of(person: Person) -> list[str]:
    assert person.prelast_names is not None and person.last_names is not None, (
        f"Expected the BibTeX person {person} to have prelast and last names."
    )
    return person.prelast_names + person.last_names
