//! Unit converters: units (to SI) and inferUnits.

use super::doc::Sbml;
use super::{refuse, Properties, Refusal, Refused};

pub fn units(_s: &mut Sbml, _text: &str, _p: &Properties) -> Result<bool, Refused> {
    Err(refuse(Refusal::Unsupported, "units is not implemented yet"))
}
pub fn infer_units(_s: &mut Sbml, _text: &str) -> Result<bool, Refused> {
    Err(refuse(Refusal::Unsupported, "inferUnits is not implemented yet"))
}
