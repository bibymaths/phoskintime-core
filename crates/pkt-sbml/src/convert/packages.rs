//! Converters of packages: stripPackage, distrib to annotations, fbc v1 <-> v2, COBRA <-> fbc, layout L2 <-> L3.

use super::doc::Sbml;
use super::{refuse, Properties, Refusal, Refused};

fn todo(name: &str) -> Refused {
    refuse(Refusal::Unsupported, format!("{name} is not implemented yet"))
}

pub fn strip_package(_s: &mut Sbml, _p: &Properties) -> Result<bool, Refused> {
    Err(todo("stripPackage"))
}
pub fn distrib_to_annotations(_s: &mut Sbml, _p: &Properties) -> Result<bool, Refused> {
    Err(todo("convert distrib to annotations"))
}
pub fn fbc_v1_to_v2(_s: &mut Sbml, _p: &Properties) -> Result<bool, Refused> {
    Err(todo("convert fbc v1 to fbc v2"))
}
pub fn fbc_v2_to_v1(_s: &mut Sbml, _p: &Properties) -> Result<bool, Refused> {
    Err(todo("convert fbc v2 to fbc v1"))
}
pub fn cobra_to_fbc(_s: &mut Sbml, _p: &Properties) -> Result<bool, Refused> {
    Err(todo("convert cobra"))
}
pub fn fbc_to_cobra(_s: &mut Sbml, _p: &Properties) -> Result<bool, Refused> {
    Err(todo("convert fbc to cobra"))
}
pub fn layout(_s: &mut Sbml, _p: &Properties) -> Result<bool, Refused> {
    Err(todo("convert layout"))
}
