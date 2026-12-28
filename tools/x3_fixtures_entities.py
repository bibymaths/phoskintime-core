"""Writes the validator's invented fixtures for XML entities of a document's internal DTD subset, expanded as
libSBML's expat does (`crates/pkt-sbml/tests/fixtures/validate`): 1, 3 and 5 levels of nested entities (pass), the
10^7 amplification past expat's limit in an attribute value and in content (id 0), and external entities, which are
never fetched. Every document is made up here.

    python3 tools/x3_fixtures_entities.py [out-dir]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "crates/pkt-sbml/tests/fixtures/validate"
XHTML = "http://www.w3.org/1999/xhtml"
NS = "http://www.sbml.org/sbml/level3/version2/core"
UNITS = 'substanceUnits="mole" timeUnits="second" volumeUnits="litre" extentUnits="mole"'
P = '<parameter id="k" value="1" units="mole" constant="true"/>'


def doc(dtd, name="m", content="", extra=""):
    return ('<?xml version="1.0" encoding="UTF-8"?>\n'
            "<!-- Invented test document for the core's validator (XML entities). -->\n"
            f'<!DOCTYPE sbml [{dtd}]>\n'
            f'<sbml xmlns="{NS}" level="3" version="2">\n'
            f'  <model id="m" name="{name}" {UNITS}>{content}\n'
            f'    <listOfParameters>{P}{extra}</listOfParameters>\n'
            '  </model>\n'
            '</sbml>\n')


def nested(levels):
    """Entities a0 (ten characters) to a<levels-1>, each ten references to the one before: 10^levels characters."""
    out = ['<!ENTITY a0 "aaaaaaaaaa">']
    for i in range(1, levels):
        out.append(f'<!ENTITY a{i} "{f"&a{i - 1};" * 10}">')
    return "".join(out)


def notes(x):
    return f'\n    <notes><p xmlns="{XHTML}">{x}</p></notes>'


EXTERNAL = '<!ENTITY e SYSTEM "not-there.xml">'
UNPARSED = '<!NOTATION n SYSTEM "n"><!ENTITY e SYSTEM "not-there" NDATA n>'
F = {f"pass-entity-{n}": doc(nested(n), name=f"&a{n - 1};") for n in (1, 3, 5)}
F.update({
    "0-fail-entity-attribute": doc(nested(7), name="&a6;"),
    "0-fail-entity-content": doc(nested(7), content=notes("&a6;")),
    # skipped in content (the file is never read), refused in an attribute value
    "pass-entity-external-content": doc(EXTERNAL, extra="&e;"),
    "1011-fail-entity-external-attribute": doc(EXTERNAL, name="&e;"),
    "1005-fail-entity-unparsed": doc(UNPARSED, extra="&e;"),
    "1011-fail-entity-recursive": doc('<!ENTITY a "&b;"><!ENTITY b "&a;">', extra="&a;"),
})
for stem, text in F.items():
    (OUT / f"{stem}.xml").write_text(text)
print(len(F), "fixtures")
