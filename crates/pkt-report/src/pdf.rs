//! PDF through the Typst library: a [`typst::World`] of one source file, the files below its root and the bundled
//! fonts. No system fonts (unless given), no packages, no network.

use std::collections::HashMap;
use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use typst::diag::{FileError, FileResult};
use typst::foundations::{Bytes, Datetime, Duration};
use typst::syntax::{FileId, RootedPath, Source, VirtualPath, VirtualRoot};
use typst::text::{Font, FontBook};
use typst::utils::LazyHash;
use typst::{Library, LibraryExt, World};
use typst_layout::PagedDocument;

/// The bundled fonts (`fonts/`, licences beside them): Libertinus Serif (the text font), New Computer Modern Math,
/// DejaVu Sans Mono (`raw`). They are the files of typst-assets 0.15.1, which also carries a GPL font
/// (NewCM10-Regular): that is why its `fonts` feature is not used.
const FONTS: [&[u8]; 11] = [
    include_bytes!("../fonts/LibertinusSerif-Regular.otf"),
    include_bytes!("../fonts/LibertinusSerif-Bold.otf"),
    include_bytes!("../fonts/LibertinusSerif-Italic.otf"),
    include_bytes!("../fonts/LibertinusSerif-BoldItalic.otf"),
    include_bytes!("../fonts/NewCMMath-Book.otf"), // the default weight of equations (450)
    include_bytes!("../fonts/NewCMMath-Regular.otf"),
    include_bytes!("../fonts/NewCMMath-Bold.otf"),
    include_bytes!("../fonts/DejaVuSansMono.ttf"),
    include_bytes!("../fonts/DejaVuSansMono-Bold.ttf"),
    include_bytes!("../fonts/DejaVuSansMono-Oblique.ttf"),
    include_bytes!("../fonts/DejaVuSansMono-BoldOblique.ttf"),
];

/// What [`compile_pdf`] may be told.
#[derive(Clone, Debug, Default)]
pub struct PdfOptions {
    /// The directory the paths in the source are resolved in and may not leave; default: the source's.
    pub root: Option<PathBuf>,
    /// Further fonts, after the bundled ones: font files, or directories of them.
    pub font_paths: Vec<PathBuf>,
}

/// Why a PDF was not written.
#[derive(Debug)]
pub struct PdfError(pub String);

impl fmt::Display for PdfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for PdfError {}

struct Files {
    library: LazyHash<Library>,
    book: LazyHash<FontBook>,
    fonts: Vec<Font>,
    root: PathBuf,
    main: FileId,
    cache: Mutex<HashMap<FileId, FileResult<Bytes>>>,
}

fn bundled() -> &'static [Font] {
    static BUNDLED: OnceLock<Vec<Font>> = OnceLock::new();
    BUNDLED.get_or_init(|| FONTS.iter().flat_map(|data| Font::iter(Bytes::new(*data))).collect())
}

fn add_fonts(path: &Path, out: &mut Vec<Font>) -> Result<(), PdfError> {
    let failed = |e: std::io::Error| PdfError(format!("font path '{}': {e}", path.display()));
    if path.is_dir() {
        let mut entries: Vec<PathBuf> =
            std::fs::read_dir(path).map_err(failed)?.map(|e| e.map(|e| e.path())).collect::<Result<_, _>>().map_err(failed)?;
        entries.sort();
        for entry in entries {
            let font = entry.extension().and_then(|e| e.to_str()).is_some_and(|e| {
                ["ttf", "otf", "ttc", "otc"].iter().any(|x| e.eq_ignore_ascii_case(x))
            });
            if entry.is_dir() || font {
                add_fonts(&entry, out)?;
            }
        }
    } else {
        let data = std::fs::read(path).map_err(failed)?;
        let before = out.len();
        out.extend(Font::iter(Bytes::new(data)));
        if out.len() == before {
            return Err(PdfError(format!("font path '{}': not a font", path.display())));
        }
    }
    Ok(())
}

impl Files {
    fn read(&self, id: FileId) -> FileResult<Bytes> {
        let rooted = id.get();
        if !matches!(rooted.root(), VirtualRoot::Project) {
            return Err(FileError::Other(Some("packages are not supported".into())));
        }
        let path = rooted.vpath().realize(&self.root).map_err(FileError::Realize)?;
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        cache
            .entry(id)
            .or_insert_with(|| std::fs::read(&path).map(Bytes::new).map_err(|e| FileError::from_io(e, &path)))
            .clone()
    }
}

impl World for Files {
    fn library(&self) -> &LazyHash<Library> {
        &self.library
    }

    fn book(&self) -> &LazyHash<FontBook> {
        &self.book
    }

    fn main(&self) -> FileId {
        self.main
    }

    fn source(&self, id: FileId) -> FileResult<Source> {
        let data = self.read(id)?;
        let text = std::str::from_utf8(&data).map_err(|_| FileError::InvalidUtf8)?;
        Ok(Source::new(id, text.trim_start_matches('\u{feff}').to_string()))
    }

    fn file(&self, id: FileId) -> FileResult<Bytes> {
        self.read(id)
    }

    fn font(&self, index: usize) -> Option<Font> {
        self.fonts.get(index).cloned()
    }

    /// The date in UTC (the offset asked for added); the local time zone is not read.
    fn today(&self, offset: Option<Duration>) -> Option<Datetime> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).ok()?.as_secs() as i64;
        let seconds = now + offset.map_or(0, |d| d.seconds() as i64);
        let (year, month, day) = civil_from_days(seconds.div_euclid(86_400));
        Datetime::from_ymd(year, month, day)
    }
}

/// Year, month and day of the day `days` after 1970-01-01 (proleptic Gregorian calendar).
fn civil_from_days(days: i64) -> (i32, u8, u8) {
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let day_of_era = z.rem_euclid(146_097);
    let year_of_era = (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let mp = (5 * day_of_year + 2) / 153;
    let day = (day_of_year - (153 * mp + 2) / 5 + 1) as u8;
    let month = if mp < 10 { mp + 3 } else { mp - 9 } as u8;
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    (year as i32, month, day)
}

fn message(errors: &[typst::diag::SourceDiagnostic]) -> String {
    let mut lines = Vec::new();
    for e in errors {
        lines.push(e.message.to_string());
        lines.extend(e.hints.iter().map(|h| format!("hint: {}", h.v)));
    }
    lines.join("; ")
}

/// Compile the Typst file `source` and write the PDF to `output`.
pub fn compile_pdf(source: &Path, output: &Path, options: &PdfOptions) -> Result<(), PdfError> {
    let io = |what: &Path, e: &dyn fmt::Display| PdfError(format!("'{}': {e}", what.display()));
    let file = std::path::absolute(source).map_err(|e| io(source, &e))?;
    let root = match &options.root {
        Some(root) => std::path::absolute(root).map_err(|e| io(root, &e))?,
        None => file.parent().unwrap_or(Path::new("/")).to_path_buf(),
    };
    let vpath = VirtualPath::virtualize(&root, &file)
        .map_err(|e| PdfError(format!("the source is not inside the root: {e:?}")))?;
    let main = RootedPath::new(VirtualRoot::Project, vpath).intern();

    let mut fonts = bundled().to_vec();
    for path in &options.font_paths {
        add_fonts(path, &mut fonts)?;
    }
    let world = Files {
        library: LazyHash::new(Library::default()),
        book: LazyHash::new(FontBook::from_fonts(&fonts)),
        fonts,
        root,
        main,
        cache: Mutex::new(HashMap::new()),
    };

    let result = typst::compile::<PagedDocument>(&world)
        .output
        .and_then(|document| typst_pdf::pdf(&document, &typst_pdf::PdfOptions::default()));
    // the compiler memoises across compilations; nothing of this one is needed again
    comemo::evict(0);
    let pdf = result.map_err(|errors| PdfError(message(&errors)))?;
    std::fs::write(output, pdf).map_err(|e| io(output, &e))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn calendar() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        assert_eq!(civil_from_days(-1), (1969, 12, 31));
        assert_eq!(civil_from_days(11_016), (2000, 2, 29));
        assert_eq!(civil_from_days(20_815), (2026, 12, 28));
    }

    #[test]
    fn every_bundled_font_loads() {
        assert_eq!(bundled().len(), FONTS.len());
    }
}
