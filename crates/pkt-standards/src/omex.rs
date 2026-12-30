//! COMBINE archives (OMEX): a zip with `manifest.xml`, which lists every file with its format URI, and OMEX
//! metadata (`metadata.rdf`).
//!
//! A format is one of the COMBINE specification URIs `http(s)://identifiers.org/combine.specifications/<name>`
//! (with `.level-L.version-V`-style suffixes) or a media type URI
//! `http(s)://purl.org/NET/mediatypes/<type>/<subtype>`; anything else is refused by name.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Read as _, Write as _};

use serde::{Deserialize, Serialize};

use crate::xml::{self, Writer};
use crate::{invalid, unsupported, Error};

/// The manifest's namespace.
pub const MANIFEST_NS: &str = "http://identifiers.org/combine.specifications/omex-manifest";
/// The specification URIs' prefix (without the scheme).
const SPEC: &str = "identifiers.org/combine.specifications/";
const MEDIA: &str = "purl.org/NET/mediatypes/";
/// The COMBINE specifications a format may name.
const SPECIFICATIONS: [&str; 15] = [
    "omex", "omex-manifest", "omex-metadata", "sbml", "sed-ml", "cellml", "sbgn", "sbol", "sbol-visual", "neuroml",
    "biopax", "sbgn.pd", "sbgn.er", "sbgn.af", "numl",
];
/// Largest uncompressed size read from an archive.
const MAX_TOTAL: u64 = 1 << 31;
const MAX_ENTRIES: usize = 100_000;

/// The format of a file is a COMBINE specification or media type URI.
pub fn check_format(format: &str) -> Result<(), Error> {
    let rest = format.strip_prefix("http://").or_else(|| format.strip_prefix("https://")).unwrap_or("");
    let ok = if let Some(name) = rest.strip_prefix(SPEC) {
        SPECIFICATIONS.iter().any(|s| {
            name.strip_prefix(s).is_some_and(|tail| {
                tail.is_empty()
                    || tail.strip_prefix('.').is_some_and(|t| {
                        t.split('.').all(|p| {
                            !p.is_empty() && p.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
                        })
                    })
            })
        })
    } else if let Some(media) = rest.strip_prefix(MEDIA) {
        let mut parts = media.split('/');
        matches!((parts.next(), parts.next(), parts.next()), (Some(a), Some(b), None) if !a.is_empty() && !b.is_empty())
            && media.bytes().all(|b| b.is_ascii_graphic())
    } else {
        false
    };
    if ok {
        Ok(())
    } else {
        Err(unsupported(format!("format '{format}' (not a COMBINE specification or media type URI)"), "manifest.xml"))
    }
}

/// Whether `format` names the specification `name` (`sbml`, `sed-ml`, ...), at any level and version.
pub fn is_format(format: &str, name: &str) -> bool {
    let rest = format.strip_prefix("http://").or_else(|| format.strip_prefix("https://")).unwrap_or("");
    rest.strip_prefix(SPEC).and_then(|r| r.strip_prefix(name)).is_some_and(|t| t.is_empty() || t.starts_with('.'))
}

/// A location as it is used here: relative, `/`-separated, without `./`; `.` is the archive itself.
pub fn normalize(location: &str) -> Result<String, Error> {
    let mut parts: Vec<&str> = Vec::new();
    if location.starts_with('/') || location.contains('\\') || location.contains(':') {
        return Err(unsupported(format!("location '{location}' (not a relative path)"), "archive"));
    }
    for p in location.split('/') {
        match p {
            "" | "." => {}
            ".." => return Err(unsupported(format!("location '{location}' (leaves the archive)"), "archive")),
            p => parts.push(p),
        }
    }
    Ok(if parts.is_empty() { ".".into() } else { parts.join("/") })
}

/// One `<content>` of the manifest.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Content {
    pub location: String,
    pub format: String,
    #[serde(default)]
    pub master: bool,
}

/// A creator of the OMEX metadata.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Creator {
    #[serde(default)]
    pub given: Option<String>,
    #[serde(default)]
    pub family: Option<String>,
    #[serde(default)]
    pub email: Option<String>,
    #[serde(default)]
    pub organization: Option<String>,
}

/// The OMEX metadata of one `rdf:Description`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Metadata {
    /// What it is about (`.` or `""`: the archive).
    #[serde(default)]
    pub about: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub creators: Vec<Creator>,
    #[serde(default)]
    pub created: Option<String>,
    #[serde(default)]
    pub modified: Vec<String>,
}

/// An archive: the manifest's contents and the files by location.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Archive {
    pub contents: Vec<Content>,
    pub files: BTreeMap<String, Vec<u8>>,
}

fn zip_error(e: impl std::fmt::Display) -> Error {
    invalid(format!("cannot read the archive: {e}"))
}

impl Archive {
    /// Add (or replace) the file at `location`.
    pub fn add(&mut self, location: &str, format: &str, master: bool, data: Vec<u8>) -> Result<(), Error> {
        let location = normalize(location)?;
        check_format(format)?;
        if location == "." || location == "manifest.xml" {
            return Err(invalid(format!("'{location}' cannot be added as a file")));
        }
        self.contents.retain(|c| c.location != location);
        self.contents.push(Content { location: location.clone(), format: format.into(), master });
        self.files.insert(location, data);
        Ok(())
    }

    /// Read a zipped archive. Every format is checked; a listed file that is missing is an error. Files the manifest
    /// does not list are kept (see [`Archive::unlisted`]).
    pub fn read(bytes: &[u8]) -> Result<Archive, Error> {
        let mut zip = zip::ZipArchive::new(Cursor::new(bytes)).map_err(zip_error)?;
        if zip.len() > MAX_ENTRIES {
            return Err(unsupported(format!("more than {MAX_ENTRIES} files"), "archive"));
        }
        let mut files = BTreeMap::new();
        let mut total = 0_u64;
        for i in 0..zip.len() {
            let file = zip.by_index(i).map_err(zip_error)?;
            if file.is_dir() {
                continue;
            }
            let name = normalize(file.name())?;
            let mut data = Vec::new();
            file.take(MAX_TOTAL - total + 1).read_to_end(&mut data).map_err(zip_error)?;
            total += data.len() as u64;
            if total > MAX_TOTAL {
                return Err(unsupported(format!("more than {MAX_TOTAL} bytes uncompressed"), "archive"));
            }
            if files.insert(name.clone(), data).is_some() {
                return Err(invalid(format!("the archive holds '{name}' twice")));
            }
        }
        let manifest = files.remove("manifest.xml").ok_or_else(|| invalid("the archive has no manifest.xml"))?;
        let manifest = String::from_utf8(manifest).map_err(|_| invalid("manifest.xml is not UTF-8"))?;
        let contents = parse_manifest(&manifest)?;
        let mut seen = BTreeSet::new();
        for c in &contents {
            if !seen.insert(c.location.clone()) {
                return Err(invalid(format!("manifest.xml lists '{}' twice", c.location)));
            }
            if c.location != "." && c.location != "manifest.xml" && !files.contains_key(&c.location) {
                return Err(invalid(format!("manifest.xml lists '{}', which the archive does not hold", c.location)));
            }
        }
        Ok(Archive { contents, files })
    }

    /// The files the manifest does not list.
    pub fn unlisted(&self) -> Vec<&str> {
        let listed: BTreeSet<&str> = self.contents.iter().map(|c| c.location.as_str()).collect();
        self.files.keys().map(String::as_str).filter(|f| !listed.contains(f)).collect()
    }

    /// The zipped archive (manifest first, files in location order; fixed time stamps, so equal archives give equal
    /// bytes).
    pub fn write(&self) -> Result<Vec<u8>, Error> {
        for c in &self.contents {
            check_format(&c.format)?;
            if c.location != "." && c.location != "manifest.xml" && !self.files.contains_key(&c.location) {
                return Err(invalid(format!("the manifest lists '{}', which has no data", c.location)));
            }
        }
        let mut zip = zip::ZipWriter::new(Cursor::new(Vec::new()));
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated)
            .last_modified_time(zip::DateTime::default());
        let manifest = write_manifest(&self.contents);
        let all = std::iter::once(("manifest.xml", manifest.as_bytes()))
            .chain(self.files.iter().map(|(n, d)| (n.as_str(), d.as_slice())));
        for (name, data) in all {
            zip.start_file(normalize(name)?, options).map_err(zip_error)?;
            zip.write_all(data).map_err(zip_error)?;
        }
        Ok(zip.finish().map_err(zip_error)?.into_inner())
    }

    /// The metadata of the files of format `omex-metadata`.
    pub fn metadata(&self) -> Result<Vec<Metadata>, Error> {
        let mut out = Vec::new();
        for c in self.contents.iter().filter(|c| is_format(&c.format, "omex-metadata")) {
            if let Some(data) = self.files.get(&c.location) {
                let text = std::str::from_utf8(data).map_err(|_| invalid(format!("{} is not UTF-8", c.location)))?;
                out.extend(parse_metadata(text)?);
            }
        }
        Ok(out)
    }
}

/// The contents of a `manifest.xml`.
pub fn parse_manifest(text: &str) -> Result<Vec<Content>, Error> {
    let doc = xml::parse(text)?;
    let root = doc.root_element();
    // (the SED-ML specification's example archives leave the namespace out; another namespace is refused)
    if root.tag_name().name() != "omexManifest" || root.tag_name().namespace().is_some_and(|ns| ns != MANIFEST_NS) {
        return Err(invalid("manifest.xml is not an omexManifest"));
    }
    let mut out = Vec::new();
    for n in root.children().filter(|n| n.is_element()) {
        if n.tag_name().name() != "content" {
            return Err(unsupported(format!("element <{}>", n.tag_name().name()), "manifest.xml"));
        }
        if let Some(a) = n.attributes().find(|a| !["location", "format", "master"].contains(&a.name())) {
            return Err(unsupported(format!("attribute '{}' on <content>", a.name()), "manifest.xml"));
        }
        let need = |k| n.attribute(k).ok_or_else(|| invalid(format!("manifest.xml: <content> without {k}")));
        let format = need("format")?.to_string();
        check_format(&format)?;
        let master = match n.attribute("master") {
            None | Some("false" | "False" | "0") => false,
            Some("true" | "True" | "1") => true,
            Some(o) => return Err(invalid(format!("manifest.xml: master '{o}' is not a boolean"))),
        };
        out.push(Content { location: normalize(need("location")?)?, format, master });
    }
    Ok(out)
}

/// The `manifest.xml` of `contents`.
pub fn write_manifest(contents: &[Content]) -> String {
    let mut w = Writer::new();
    w.open("omexManifest", &[("xmlns", MANIFEST_NS.into())]);
    for c in contents {
        let mut a = vec![("location", c.location.clone()), ("format", c.format.clone())];
        if c.master {
            a.push(("master", "true".into()));
        }
        w.empty("content", &a);
    }
    w.close();
    w.finish()
}

/// No attributes.
const NONE: &[(&str, String)] = &[];
const RDF: &str = "http://www.w3.org/1999/02/22-rdf-syntax-ns#";
const DC: &str = "http://purl.org/dc/terms/";
const DC11: &str = "http://purl.org/dc/elements/1.1/";
const VCARD: &str = "http://www.w3.org/2006/vcard/ns#";
const FOAF: &str = "http://xmlns.com/foaf/0.1/";

fn text_of(n: roxmltree::Node) -> Option<String> {
    let t: String = n.descendants().filter(|c| c.is_text()).filter_map(|c| c.text()).collect();
    let t = t.trim();
    (!t.is_empty()).then(|| t.to_string())
}

fn find(n: roxmltree::Node, ns: &[&str], name: &[&str]) -> Option<String> {
    n.descendants()
        .find(|c| c.is_element() && name.contains(&c.tag_name().name()) && c.tag_name().namespace().is_some_and(|x| ns.contains(&x)))
        .and_then(text_of)
}

fn creator(n: roxmltree::Node) -> Creator {
    Creator {
        given: find(n, &[VCARD, FOAF], &["given-name", "givenName", "Given"]),
        family: find(n, &[VCARD, FOAF], &["family-name", "familyName", "Family"]),
        email: find(n, &[VCARD, FOAF], &["email", "hasEmail", "mbox"]),
        organization: find(n, &[VCARD, FOAF], &["organization-name", "organisation-name", "org", "ORG", "Orgname"]),
    }
}

/// The description, creators and dates of every `rdf:Description` directly under `rdf:RDF`. Other properties are
/// not part of this view (the file itself is kept in the archive as it is).
pub fn parse_metadata(text: &str) -> Result<Vec<Metadata>, Error> {
    let doc = xml::parse(text)?;
    let root = doc.root_element();
    if root.tag_name().name() != "RDF" || root.tag_name().namespace() != Some(RDF) {
        return Err(invalid("the metadata is not an rdf:RDF document"));
    }
    let mut out = Vec::new();
    for d in root.children().filter(|n| n.is_element()) {
        let mut m = Metadata {
            about: d.attribute((RDF, "about")).unwrap_or("").to_string(),
            ..Default::default()
        };
        for p in d.children().filter(|n| n.is_element()) {
            let ns = p.tag_name().namespace().unwrap_or("");
            match (ns, p.tag_name().name()) {
                (DC | DC11, "description") => m.description = text_of(p),
                (DC | DC11, "creator") => {
                    let bag: Vec<_> = p.descendants().filter(|c| c.tag_name().name() == "li").collect();
                    if bag.is_empty() {
                        m.creators.push(creator(p));
                    } else {
                        m.creators.extend(bag.into_iter().map(creator));
                    }
                }
                (DC | DC11, "created") => m.created = text_of(p),
                (DC | DC11, "modified") => m.modified.extend(text_of(p)),
                _ => {}
            }
        }
        out.push(m);
    }
    Ok(out)
}

/// A `metadata.rdf` of the descriptions given.
pub fn write_metadata(list: &[Metadata]) -> String {
    let mut w = Writer::new();
    w.open("rdf:RDF", &[("xmlns:rdf", RDF.into()), ("xmlns:dcterms", DC.into()), ("xmlns:vCard", VCARD.into())]);
    for m in list {
        let about = if m.about.is_empty() { "." } else { &m.about };
        w.open("rdf:Description", &[("rdf:about", about.to_string())]);
        if let Some(d) = &m.description {
            w.leaf("dcterms:description", NONE, d);
        }
        if !m.creators.is_empty() {
            w.open("dcterms:creator", NONE);
            w.open("rdf:Bag", NONE);
            for c in &m.creators {
                w.open("rdf:li", &[("rdf:parseType", "Resource".into())]);
                if c.given.is_some() || c.family.is_some() {
                    w.open("vCard:hasName", &[("rdf:parseType", "Resource".into())]);
                    if let Some(f) = &c.family {
                        w.leaf("vCard:family-name", NONE, f);
                    }
                    if let Some(g) = &c.given {
                        w.leaf("vCard:given-name", NONE, g);
                    }
                    w.close();
                }
                if let Some(e) = &c.email {
                    w.leaf("vCard:email", NONE, e);
                }
                if let Some(o) = &c.organization {
                    w.leaf("vCard:organization-name", NONE, o);
                }
                w.close();
            }
            w.close();
            w.close();
        }
        for (tag, date) in m.created.iter().map(|d| ("dcterms:created", d)).chain(m.modified.iter().map(|d| ("dcterms:modified", d))) {
            w.open(tag, &[("rdf:parseType", "Resource".into())]);
            w.leaf("dcterms:W3CDTF", NONE, date);
            w.close();
        }
        w.close();
    }
    w.close();
    w.finish()
}
