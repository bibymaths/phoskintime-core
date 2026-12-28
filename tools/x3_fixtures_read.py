"""Writes the validator's invented fixtures for the checks libSBML makes while reading (XML well-formedness, the
schema, the MathML reader, annotations, notes): one broken SBML document per rule
(`crates/pkt-sbml/tests/fixtures/validate/NNNNN-fail-read.xml`), each made from one valid invented document by one
edit. Every document is made up here; nothing is taken from a model, a test suite or a specification.

    python3 tools/x3_fixtures_read.py [out-dir]
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "crates/pkt-sbml/tests/fixtures/validate"
MML = "http://www.w3.org/1998/Math/MathML"
XHTML = "http://www.w3.org/1999/xhtml"
TIME = '<csymbol encoding="text" definitionURL="http://www.sbml.org/sbml/symbols/time"> time </csymbol>'


def math(x):
    return f'<math xmlns="{MML}">{x}</math>'


def cn(v, u):
    return f'<cn sbml:units="{u}"> {v} </cn>'


DECL = '<?xml version="1.0" encoding="UTF-8"?>\n'
VALID = (DECL + "<!-- Invented test document for the core's validator (read-time checks). -->\n"
         '<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" xmlns:sbml="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2">\n'
         '  <model metaid="M" id="m" substanceUnits="mole" timeUnits="second" volumeUnits="litre" extentUnits="mole">\n'
         f'    <notes><p xmlns="{XHTML}">An invented model.</p></notes>\n'
         '    <listOfFunctionDefinitions>\n'
         f'      <functionDefinition id="f">{math("<lambda><bvar><ci> x </ci></bvar><ci> x </ci></lambda>")}</functionDefinition>\n'
         '    </listOfFunctionDefinitions>\n'
         '    <listOfUnitDefinitions>\n'
         '      <unitDefinition id="per_second"><listOfUnits><unit kind="second" exponent="-1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>\n'
         '    </listOfUnitDefinitions>\n'
         '    <listOfCompartments>\n'
         '      <compartment id="c" spatialDimensions="3" size="1" units="litre" constant="true"/>\n'
         '    </listOfCompartments>\n'
         '    <listOfSpecies>\n'
         '      <species id="s" compartment="c" initialAmount="1" substanceUnits="mole" hasOnlySubstanceUnits="true" boundaryCondition="false" constant="false"/>\n'
         '    </listOfSpecies>\n'
         '    <listOfParameters>\n'
         '      <parameter id="k" value="1" units="per_second" constant="true"/>\n'
         '      <parameter id="p" value="1" units="mole" constant="false"/>\n'
         '      <parameter id="q" value="1" units="mole" constant="true"/>\n'
         '      <parameter id="z" value="1" units="mole" constant="false"/>\n'
         '    </listOfParameters>\n'
         '    <listOfInitialAssignments>\n'
         f'      <initialAssignment symbol="q">{math(cn(2, "mole"))}</initialAssignment>\n'
         '    </listOfInitialAssignments>\n'
         '    <listOfRules>\n'
         f'      <assignmentRule variable="p">{math("<apply><ci> f </ci><ci> q </ci></apply>")}</assignmentRule>\n'
         '    </listOfRules>\n'
         '    <listOfConstraints>\n'
         f'      <constraint>{math("<apply><geq/><ci> p </ci><ci> q </ci></apply>")}<message><p xmlns="{XHTML}">p at least q</p></message></constraint>\n'
         '    </listOfConstraints>\n'
         '    <listOfReactions>\n'
         '      <reaction id="r" reversible="false">\n'
         '        <listOfReactants><speciesReference species="s" stoichiometry="1" constant="true"/></listOfReactants>\n'
         '        <listOfModifiers><modifierSpeciesReference species="s"/></listOfModifiers>\n'
         f'        <kineticLaw>{math("<apply><times/><ci> kl </ci><ci> s </ci></apply>")}'
         '<listOfLocalParameters><localParameter id="kl" value="1" units="per_second"/></listOfLocalParameters></kineticLaw>\n'
         '      </reaction>\n'
         '    </listOfReactions>\n'
         '    <listOfEvents>\n'
         '      <event id="e" useValuesFromTriggerTime="true">\n'
         f'        <trigger initialValue="false" persistent="true">{math(f"<apply><gt/>{TIME}{cn(1, 'second')}</apply>")}</trigger>\n'
         f'        <priority>{math(cn(1, "dimensionless"))}</priority>\n'
         f'        <delay>{math(cn(1, "second"))}</delay>\n'
         f'        <listOfEventAssignments><eventAssignment variable="z">{math("<ci> q </ci>")}</eventAssignment></listOfEventAssignments>\n'
         '      </event>\n'
         '    </listOfEvents>\n'
         '  </model>\n'
         '</sbml>\n')


def edit(old, new, text=VALID):
    assert text.count(old) >= 1, old
    return text.replace(old, new, 1)


def attr_on(start, extra='foo="1"'):
    """An attribute added to the element starting with `start` (its exact text up to a space or '>')."""
    return edit(start, f"{start} {extra}")


P_K0 = '<parameter id="k" value="1" units="per_second" constant="true"/>'
# a package namespace libSBML does not know
NOPE = "http://www.sbml.org/sbml/level3/version1/nope/version1"
F = {
    "pass-read": VALID,
    # XML (expat's first error, or the reader's XML declaration checks)
    "1002": edit(DECL, '<?xml version="1.0"?>\n'),
    "1003": edit(DECL, '<?xml version="1.1" encoding="UTF-8"?>\n'),
    "1004": VALID + "<sbml/>\n",
    "1005": edit('<parameter id="k"', '<parameter name="a&#1;" id="k"'),
    "1006": edit('<p xmlns="http://www.w3.org/1999/xhtml">An invented model.</p>',
                 '<!DOCTYPE p><p xmlns="http://www.w3.org/1999/xhtml">An invented model.</p>'),
    "1007": VALID[:VALID.index('<parameter id="k"') + 15],
    "1009": edit("</listOfParameters>", "</listOfParameter>"),
    "1010": edit('<parameter id="k"', '<parameter id="k" id="k2"'),
    "1011": edit('<parameter id="k"', '<parameter name="&nope;" id="k"'),
    "1013": attr_on("<model", 'nope:x="1"'),
    "1014": attr_on("<model", 'xmlns:xml="http://example.org/not-xml"'),
    "1023": edit('<p xmlns="http://www.w3.org/1999/xhtml">An invented model.</p>',
                 '<?xml version="1.0"?><p xmlns="http://www.w3.org/1999/xhtml">An invented model.</p>'),
    "10101": edit(DECL, '<?xml version="1.0" encoding="ISO-8859-1"?>\n'),
    # attributes the schema requires or types
    "1016": edit('<parameter id="k" value="1"', '<parameter id="k" value="one"'),
    "10308": attr_on('<parameter id="k"', 'sboTerm="SBO:12"'),
    "10309": edit('metaid="M"', 'metaid="1M"'),
    "10310": edit('<parameter id="k"', '<parameter id="1k"'),
    "10311": edit('<parameter id="k" value="1" units="per_second"', '<parameter id="k" value="1" units="per second"'),
    "10102": edit('<listOfLocalParameters><localParameter id="kl" value="1" units="per_second"/></listOfLocalParameters>',
                  '<listOfLocalParameters><localParameter id="kl" value="1" units="per_second"/></listOfLocalParameters>'
                  '<listOfParameters><parameter id="kp" value="1" constant="true"/></listOfParameters>'),
    "10103": edit(P_K0, '<parameter metaid="K" id="k" value="1" units="per_second" constant="true"><annotation><x xmlns="http://example.org/a"/>'
                  f'</annotation><notes><p xmlns="{XHTML}">after the annotation</p></notes></parameter>'),
    # MathML as libSBML reads it
    "10201": edit(math("<ci> q </ci>"), '<math xmlns="http://www.w3.org/1998/Math/MathML"><ci> q </ci><ci> q </ci></math>'),
    "10202": edit(math("<ci> q </ci>"), math("<apply><mean/><ci> q </ci></apply>")),
    "10203": edit(math("<ci> q </ci>"), math('<ci encoding="text"> q </ci>')),
    "10204": edit(cn(2, "mole"), '<cn sbml:units="mole" definitionURL="http://example.org/x"> 2 </cn>'),
    "10205": edit(math("<ci> q </ci>"), math('<csymbol encoding="text" definitionURL="http://example.org/x"> q </csymbol>')),
    "10206": edit(math("<ci> q </ci>"), math('<ci type="real"> q </ci>')),
    "10207": edit(cn(2, "mole"), '<cn sbml:units="mole" type="complex"> 2 </cn>'),
    "10220": edit(math("<ci> q </ci>"), math('<ci sbml:units="mole"> q </ci>')),
    # an empty <apply/> is a node of unknown type: its units cannot be checked (not: no math, 99509)
    "99505": edit(math("<ci> q </ci>"), math("<apply/>")),
    "99219": edit(math("<ci> q </ci>"), math("<apply><cn> 1 </cn></apply>")),
    "99220": edit(cn(2, "mole"), '<cn sbml:units="mole"> two </cn>'),
    "99221": edit(cn(2, "mole"), '<cn sbml:units="mole" type="integer"> x </cn>'),
    "99222": edit(cn(2, "mole"), '<cn sbml:units="mole" type="e-notation"> x <sep/> 2 </cn>'),
    "99223": edit(cn(2, "mole"), '<cn sbml:units="mole" type="rational"> x <sep/> 2 </cn>'),
    "99224": edit(math("<ci> q </ci>"), math("<bvar><ci> q </ci></bvar>")),
    # annotations and notes
    "10401": edit(P_K0, '<parameter id="k" value="1" units="per_second" constant="true"><annotation xmlns:a="http://example.org/a">'
                  '<a:x/></annotation></parameter>'),
    "10402": edit('<parameter id="k" value="1" units="per_second" constant="true"/>',
                  '<parameter id="k" value="1" units="per_second" constant="true"><annotation><x xmlns="http://example.org/a"/>'
                  '<y xmlns="http://example.org/a"/></annotation></parameter>'),
    "10404": edit('<parameter id="k" value="1" units="per_second" constant="true"/>',
                  '<parameter id="k" value="1" units="per_second" constant="true"><annotation><x xmlns="http://example.org/a"/>'
                  '</annotation><annotation><y xmlns="http://example.org/b"/></annotation></parameter>'),
    "99406": edit('<parameter id="k" value="1" units="per_second" constant="true"/>',
                  '<parameter id="k" value="1" units="per_second" constant="true"><annotation>text</annotation></parameter>'),
    "10801": edit('<p xmlns="http://www.w3.org/1999/xhtml">An invented model.</p>', '<p>An invented model.</p>'),
    "10805": edit("</notes>", f'</notes><notes><p xmlns="{XHTML}">Again.</p></notes>'),
    # the <sbml> element
    "20101": edit('<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" xmlns:sbml',
                  '<sbml xmlns="http://www.sbml.org/sbml/level3/version9/core" xmlns:sbml'),
    "20102": edit('level="3" version="2">', 'level="2" version="2">'),
    "20103": VALID.replace("level3/version2/core", "level3/version1/core"),
    "20108": edit('level="3" version="2">', 'level="3" version="2" foo="1">'),
    "99101": edit('level="3" version="2">', 'level="3" version="7">'),
    "99107": edit('level="3" version="2">', f'xmlns:nope="{NOPE}" nope:required="true" level="3" version="2">'),
    "99108": edit('level="3" version="2">', f'xmlns:nope="{NOPE}" nope:required="false" level="3" version="2">'),
    # the model and its lists
    "20201": edit("</sbml>", '<model id="m2"/>\n</sbml>'),
    "20205": edit("    </listOfParameters>\n", '    </listOfParameters>\n    <listOfParameters><parameter id="y" value="1" constant="true"/></listOfParameters>\n'),
    "20222": attr_on("<model"),
    "20414": edit("</listOfUnits></unitDefinition>", '</listOfUnits><listOfUnits><unit kind="mole" exponent="1" scale="0" multiplier="1"/></listOfUnits></unitDefinition>'),
    "20415": edit('<listOfUnits>', '<listOfUnits><nope/>'),
    "20419": attr_on('<unitDefinition id="per_second"'),
    "20420": attr_on('<listOfUnits'),
    "20421": attr_on('<unit kind="second"'),
    "20307": attr_on('<functionDefinition id="f"'),
    "20517": attr_on('<compartment id="c"'),
    "20623": attr_on('<species id="s"'),
    "20706": attr_on('<parameter id="k"'),
    "20805": attr_on('<initialAssignment symbol="q"'),
    "20908": attr_on('<assignmentRule variable="p"'),
    "20909": edit("    </listOfRules>", f'      <rateRule variable="z" foo="1">{math(cn(0, "dimensionless"))}</rateRule>\n    </listOfRules>'),
    "20910": edit("    </listOfRules>", f'      <algebraicRule foo="1">{math(cn(0, "dimensionless"))}</algebraicRule>\n    </listOfRules>'),
    "21008": edit("</message></constraint>", f'</message><message><p xmlns="{XHTML}">again</p></message></constraint>'),
    "21009": attr_on("<constraint"),
    "21104": edit('<listOfReactants>', '<listOfReactants><nope/>'),
    "21105": edit('<listOfModifiers>', '<listOfModifiers><nope/>'),
    "21106": edit("</listOfReactants>", '</listOfReactants><listOfReactants><speciesReference species="s" stoichiometry="1" constant="true"/></listOfReactants>'),
    "21110": attr_on('<reaction id="r"'),
    "21116": attr_on('<speciesReference species="s"'),
    "21117": attr_on('<modifierSpeciesReference species="s"'),
    "21127": edit("</listOfLocalParameters>", '</listOfLocalParameters><listOfLocalParameters><localParameter id="k2" value="1"/></listOfLocalParameters>'),
    "21128": edit('<listOfLocalParameters>', '<listOfLocalParameters><nope/>'),
    "21129": attr_on('<listOfLocalParameters'),
    "21132": attr_on('<kineticLaw'),
    "21150": attr_on('<listOfReactants'),
    "21151": attr_on('<listOfModifiers'),
    "21172": attr_on('<localParameter id="kl"'),
    "21214": attr_on('<eventAssignment variable="z"'),
    "21221": edit("</delay>", f'</delay><delay>{math(cn(2, "second"))}</delay>'),
    "21222": edit("</listOfEventAssignments>", '</listOfEventAssignments><listOfEventAssignments/>'),
    "21223": edit('<listOfEventAssignments>', '<listOfEventAssignments><nope/>'),
    "21224": attr_on('<listOfEventAssignments'),
    "21225": attr_on('<event id="e"'),
    "21226": attr_on('<trigger'),
    "21227": attr_on('<delay'),
    "21230": edit("</priority>", f'</priority><priority>{math(cn(2, "dimensionless"))}</priority>'),
    "21232": attr_on('<priority'),
}
for rule, tag in (("20206", "listOfFunctionDefinitions"), ("20207", "listOfUnitDefinitions"), ("20208", "listOfCompartments"),
                  ("20209", "listOfSpecies"), ("20210", "listOfParameters"), ("20211", "listOfInitialAssignments"),
                  ("20212", "listOfRules"), ("20213", "listOfConstraints"), ("20214", "listOfReactions"),
                  ("20215", "listOfEvents")):
    F[rule] = edit(f"<{tag}>", f"<{tag}><nope/>")
for rule, tag in (("20223", "listOfFunctionDefinitions"), ("20224", "listOfUnitDefinitions"), ("20225", "listOfCompartments"),
                  ("20226", "listOfSpecies"), ("20227", "listOfParameters"), ("20228", "listOfInitialAssignments"),
                  ("20229", "listOfRules"), ("20230", "listOfConstraints"), ("20231", "listOfReactions"),
                  ("20232", "listOfEvents")):
    F[rule] = attr_on(f"<{tag}")

RDF = ('<annotation><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#" '
       'xmlns:dcterms="http://purl.org/dc/terms/" xmlns:vCard="http://www.w3.org/2001/vcard-rdf/3.0#" '
       'xmlns:bqbiol="http://biomodels.net/biology-qualifiers/">'
       '<rdf:Description {about}>{body}</rdf:Description></rdf:RDF></annotation>')
CREATOR = ('<dc:creator xmlns:dc="http://purl.org/dc/elements/1.1/"><rdf:Bag><rdf:li rdf:parseType="Resource">'
           '<vCard:N rdf:parseType="Resource"><vCard:Family>Doe</vCard:Family><vCard:Given>Jo</vCard:Given></vCard:N>'
           '</rdf:li></rdf:Bag></dc:creator>')
CREATED = '<dcterms:created rdf:parseType="Resource"><dcterms:W3CDTF>2020-01-01T00:00:00Z</dcterms:W3CDTF></dcterms:created>'
TERM = '<bqbiol:is><rdf:Bag><rdf:li rdf:resource="http://example.org/thing"/></rdf:Bag></bqbiol:is>'
P_RDF = '<parameter metaid="K" id="k" value="1" units="per_second" constant="true">{a}</parameter>'
P_K = '<parameter id="k" value="1" units="per_second" constant="true"/>'
F["99401"] = edit(P_K, P_RDF.format(a=RDF.format(about="", body=TERM)))
F["99402"] = edit(P_K, P_RDF.format(a=RDF.format(about='rdf:about=""', body=TERM)))
F["99403"] = edit(P_K, P_RDF.format(a=RDF.format(about='rdf:about="#other"', body=TERM)))
# a model history without a creator (Level 3 needs one)
F["99404"] = edit("</notes>", "</notes>" + RDF.format(about='rdf:about="#M"', body=CREATED))

# (no 21152 fixture: the gate lists it as never logged from a document)

VALID_L2V4 = (DECL + "<!-- Invented test document for the core's validator (read-time checks). -->\n"
              '<sbml xmlns="http://www.sbml.org/sbml/level2/version4" level="2" version="4">\n  <model id="m">\n'
              '    <listOfCompartments><compartment id="c" size="1"/></listOfCompartments>\n'
              '    <listOfParameters><parameter id="k" value="1" units="second"/><parameter id="p" value="1" units="second" constant="false"/></listOfParameters>\n'
              f'    <listOfRules><assignmentRule variable="p">{math("<ci> k </ci>")}</assignmentRule></listOfRules>\n'
              '  </model>\n</sbml>\n')
F["pass-read-l2v4"] = VALID_L2V4
F["1015"] = edit('<compartment id="c"', '<compartment', VALID_L2V4)
F["99225"] = edit("<ci> k </ci>", '<cn units="second"> 2 </cn>', VALID_L2V4)

# Level 3 Version 1: the math and the trigger the reader requires (Version 2 makes them optional)
L3V1 = (VALID.replace("level3/version2/core", "level3/version1/core").replace('level="3" version="2"', 'level="3" version="1"')
        .replace('reversible="false">', 'reversible="false" fast="false">'))
F["pass-read-l3v1"] = L3V1
for rule, old in (("20306", math("<lambda><bvar><ci> x </ci></bvar><ci> x </ci></lambda>")),
                  ("20804", math(cn(2, "mole"))),
                  ("20907", math("<apply><ci> f </ci><ci> q </ci></apply>")),
                  ("21007", math("<apply><geq/><ci> p </ci><ci> q </ci></apply>")),
                  ("21130", math("<apply><times/><ci> kl </ci><ci> s </ci></apply>")),
                  ("21209", math(f"<apply><gt/>{TIME}{cn(1, 'second')}</apply>")),
                  ("21210", math(cn(1, "second")) + "</delay>"),
                  ("21213", math("<ci> q </ci>") + "</eventAssignment>"),
                  ("21231", math(cn(1, "dimensionless")) + "</priority>")):
    F[f"{rule}-l3v1"] = edit(old, old[old.index("</math>") + 7:], L3V1)
F["20614-l3v1"] = edit(' compartment="c"', "", L3V1)
F["21201-l3v1"] = L3V1[:L3V1.index("        <trigger")] + L3V1[L3V1.index("        <priority"):]

n = 0
for r, text in F.items():
    stem = r if r.startswith("pass-") else f"{r.split('-')[0]}-fail-read-{r.split('-')[1]}" if "-" in r else f"{r}-fail-read"
    (OUT / f"{stem}.xml").write_text(text)
    n += 1
print(n, "fixtures")
